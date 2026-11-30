"""Independent automated regression screen; CPU only, never run in timed GPU path."""
import os,sys,json,time,hashlib,subprocess,wave
from pathlib import Path
os.environ['OMP_NUM_THREADS']='2'
ROOT=Path('/workspace/avatar/research/aura/experiments/rtx1-quality-001')
os.environ['TORCH_HOME']=str(ROOT/'weights')
import cv2,numpy as np,torch
from PIL import Image,ImageDraw
from facenet_pytorch import MTCNN,InceptionResnetV1
from facenet_pytorch.models.utils.detect_face import extract_face
from scipy import signal
from scipy.io import wavfile
import python_speech_features
sys.path.insert(0,str(ROOT/'syncnet'))
from SyncNetModel import S
torch.set_num_threads(2)
OUT=Path('/workspace/avatar/research/aura/runs/rtx1-5b-quality-20261124-01')
CANDIDATES=sys.argv[1].split(',') if len(sys.argv)>1 else ['lighttae_v2']
W,H=1280,704
POLICY={'identity_cosine_mean_delta_min':-0.02,'sync_distance_delta_max':0.25,'sync_confidence_delta_min':-0.25,'sync_offset_delta_max_frames_25fps':1,'baseline_sync_confidence_min':1.0,'raw_psnr_db_min':35.0,'mouth_psnr_db_min':35.0,'temporal_delta_ratio_max':1.10,'face_detection_fraction_min':0.95,'shift_control_error_max_frames':2,'human_audio_visual_review_performed':False,'resolution':[W,H],'note':'Same thresholds as rtx1-quality-001; native 1280x704; baseline mouth boxes from the native render.'}
def box(detector,image):
 boxes,probs=detector.detect(Image.fromarray(image))
 if boxes is None:return None
 ix=int(np.argmax((boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])))
 if probs[ix]<0.9:return None
 return np.asarray(boxes[ix],dtype=np.float64)
def idcrop(image,b):
 return (extract_face(Image.fromarray(image),b,image_size=160,margin=0)-127.5)/128
def synccrop(image,b):
 bs=max(b[3]-b[1],b[2]-b[0])/2;pad=int(bs*1.8)
 frame=np.pad(image,((pad,pad),(pad,pad),(0,0)),constant_values=110)
 x=(b[0]+b[2])/2+pad;y=(b[1]+b[3])/2+pad
 face=frame[int(y-bs):int(y+bs*1.8),int(x-bs*1.4):int(x+bs*1.4)]
 return cv2.resize(face,(224,224))
def psnr(a,b):
 mse=np.mean((a.astype(np.float64)-b.astype(np.float64))**2)
 return float(10*np.log10(255**2/max(mse,1e-12)))
def read25(path):
 raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(path),'-an','-vf','fps=25','-f','rawvideo','-pix_fmt','bgr24','-threads','1','pipe:1'])
 return np.frombuffer(raw,dtype=np.uint8).reshape(-1,H,W,3)
def readpcm(path):
 raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(path),'-vn','-ac','1','-ar','16000','-f','s16le','-threads','1','pipe:1'])
 return np.frombuffer(raw,dtype='<i2')
@torch.no_grad()
def features(model,frames,pcm):
 mfcc=python_speech_features.mfcc(pcm,16000).T
 count=min(len(frames),len(pcm)//640)-5
 vf=[];af=[]
 for start in range(0,count,12):
  ids=range(start,min(count,start+12))
  v=np.stack([frames[i:i+5].transpose(3,0,1,2) for i in ids]).astype(np.float32)
  a=np.stack([mfcc[:,i*4:i*4+20][None] for i in ids]).astype(np.float32)
  vf.append(model.forward_lip(torch.from_numpy(v)));af.append(model.forward_aud(torch.from_numpy(a)))
 return torch.cat(vf),torch.cat(af)
def syncscore(v,a):
 shift=15;ap=torch.nn.functional.pad(a,(0,0,shift,shift))
 d=torch.stack([torch.nn.functional.pairwise_distance(v[i:i+1].repeat(31,1),ap[i:i+31]) for i in range(len(v))])
 means=d.mean(0);val,idx=means.min(0)
 return {'distance':float(val),'confidence':float(means.median()-val),'offset_frames_25fps':int(shift-idx),'zero_offset_distance':float(means[shift])}
@torch.no_grad()
def judge(CAND,detector,identity,sync):
 OUT.mkdir(exist_ok=True)
 (OUT/'quality-policy.json').write_text(json.dumps(POLICY,indent=2))
 cases=['existing','fashion','grandmother','producer'];results=[];embeds={};sheets=[]
 for case in cases:
  base=OUT/case/'native';cand=OUT/case/CAND
  while not (cand/'summary.json').exists():time.sleep(5)
  print('JUDGING',CAND,case,flush=True)
  a=np.load(base/'raw-samples.npz')['frames'];b=np.load(cand/'raw-samples.npz')['frames']
  ref=np.array(Image.open(base/'reference.png'));rb=box(detector,ref)
  if rb is None:raise RuntimeError('Reference face undetected: '+case)
  re=identity(idcrop(ref,rb)[None])
  boxes=[];detected=[];candidate_detected=[];ids_a=[];ids_b=[];mouth_a=[];mouth_b=[]
  for i,(fa,fb) in enumerate(zip(a,b)):
   ba=box(detector,fa);bb=box(detector,fb)
   detected.append(ba is not None);candidate_detected.append(bb is not None)
   ba=rb if ba is None else ba
   boxes.append(ba)
   # Independent face detections for each backend; shared baseline box for mouth fidelity.
   ids_a.append(idcrop(fa,ba));ids_b.append(idcrop(fb,bb if bb is not None else ba))
   x1,y1,x2,y2=ba
   lo=max(0,int(y1+(y2-y1)*0.55));hi=min(H,int(y2));left=max(0,int(x1));right=min(W,int(x2))
   mouth_a.append(cv2.resize(fa[lo:hi,left:right],(96,48)));mouth_b.append(cv2.resize(fb[lo:hi,left:right],(96,48)))
  ea=torch.cat([identity(torch.stack(ids_a[i:i+16])) for i in range(0,len(a),16)])
  eb=torch.cat([identity(torch.stack(ids_b[i:i+16])) for i in range(0,len(b),16)])
  ca=(ea*re).sum(1);cb=(eb*re).sum(1)
  identity_result={'baseline_mean':float(ca.mean()),'candidate_mean':float(cb.mean()),'mean_delta':float((cb-ca).mean()),'baseline_detection_fraction':float(np.mean(detected)),'candidate_detection_fraction':float(np.mean(candidate_detected))}
  synced={};stored={}
  for backend,folder in [('native',base),(CAND,cand)]:
   frames=read25(folder/'output.mp4');pcm=readpcm(folder/'output.mp4')
   # Shared baseline track, interpolated from four detections/second.
   pts=np.minimum(np.arange(len(frames))*4/25,len(boxes)-1)
   coords=np.stack([np.interp(pts,np.arange(len(boxes)),np.array(boxes)[:,j]) for j in range(4)],axis=1)
   coords=signal.medfilt(coords,kernel_size=(13,1))
   crops=np.stack([synccrop(frame,coord) for frame,coord in zip(frames,coords)])
   v,au=features(sync,crops,pcm);stored[backend]=(v,au)
   synced[backend]=syncscore(v,au)
   print('SYNC',case,backend,synced[backend],flush=True)
  v,au=stored['native']
  shifted=syncscore(v[:-10],au[10:])  # artificial audio lead of 400ms
  shift_error=abs(abs(shifted['offset_frames_25fps']-synced['native']['offset_frames_25fps'])-10)
  embeds[case]=(v,au)
  temporal_a=np.diff(a.astype(np.float32),axis=0);temporal_b=np.diff(b.astype(np.float32),axis=0)
  ta=float(np.abs(temporal_a).mean());tb=float(np.abs(temporal_b).mean())
  fidelity={'raw_psnr_db':psnr(a,b),'mouth_psnr_db':psnr(np.stack(mouth_a),np.stack(mouth_b)),'baseline_temporal_l1_uint8':ta,'candidate_temporal_l1_uint8':tb,'temporal_delta_ratio':tb/max(ta,1e-9),'sample_frames':len(a)}
  checks={'identity':identity_result['mean_delta']>=POLICY['identity_cosine_mean_delta_min'],'detection':min(identity_result['baseline_detection_fraction'],identity_result['candidate_detection_fraction'])>=.95,'sync_distance':synced[CAND]['distance']-synced['native']['distance']<=.25,'sync_confidence':synced[CAND]['confidence']-synced['native']['confidence']>=-.25,'sync_offset':abs(synced[CAND]['offset_frames_25fps']-synced['native']['offset_frames_25fps'])<=1,'sync_informative':synced['native']['confidence']>=1,'shift_control':shift_error<=2,'raw_fidelity':fidelity['raw_psnr_db']>=35,'mouth_fidelity':fidelity['mouth_psnr_db']>=35,'temporal':fidelity['temporal_delta_ratio']<=1.1}
  row={'case':case,'identity':identity_result,'syncnet':synced,'shift_control':{'score':shifted,'error_frames':shift_error},'fidelity':fidelity,'checks':checks,'automated_case_passed':all(checks.values())}
  results.append(row)
  sheet=Image.new('RGB',(672,3*224+36))
  draw=ImageDraw.Draw(sheet);draw.text((5,5),case+' | native SDPA left | '+CAND+' right',fill='white')
  for j,idx in enumerate([8,32,56]):
   sheet.paste(Image.fromarray(a[idx]).resize((336,224)),(0,36+j*224))
   sheet.paste(Image.fromarray(b[idx]).resize((336,224)),(336,36+j*224))
  sheet.save(OUT/(case+'-'+CAND+'-comparison.jpg'));sheets.append(sheet)
  (OUT/('quality-'+CAND+'.json')).write_text(json.dumps({'policy':POLICY,'cases':results,'automated_gate_passed':len(results)==4 and all(r['automated_case_passed'] for r in results),'human_audio_visual_review_passed':False,'promotion_eligible':False},indent=2))
  print('CASE_DONE',json.dumps(row),flush=True)
 for i,case in enumerate(cases):
  v,_=embeds[case];_,other=embeds[cases[(i+1)%len(cases)]]
  n=min(len(v),len(other));wrong=syncscore(v[:n],other[:n])
  results[i]['wrong_audio_control']=wrong
  results[i]['checks']['wrong_audio_control']=wrong['distance']>results[i]['syncnet']['native']['distance']+0.5
  results[i]['automated_case_passed']=all(results[i]['checks'].values())
 result={'policy':POLICY,'cases':results,'automated_gate_passed':all(r['automated_case_passed'] for r in results),'human_audio_visual_review_passed':False,'promotion_eligible':False,'limitations':'Four paired 16-second cases, one resolution and seed per case. MTCNN shared baseline track with SyncNet crop geometry, native 25fps video. FaceNet similarity and sparse temporal/pixel diagnostics are proxies; no human audiovisual pass.'}
 (OUT/('quality-'+CAND+'.json')).write_text(json.dumps(result,indent=2))
 (OUT/'judge-provenance.json').write_text(json.dumps({'syncnet_revision':subprocess.check_output(['git','-C',str(ROOT/'syncnet'),'rev-parse','HEAD'],text=True).strip(),'syncnet_weight_sha256':hashlib.sha256((ROOT/'weights/syncnet_v2.model').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'packages':{'facenet_pytorch':'2.6.0','opencv_headless':'4.12.0.88','python_speech_features':'0.6'},'torch':torch.__version__,'device':'cpu','model_weight_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'weights').rglob('*.pt')}},indent=2))
 return result
@torch.no_grad()
def main():
 detector=MTCNN(device='cpu',keep_all=True)
 identity=InceptionResnetV1(pretrained='vggface2').eval()
 sync=S().eval();sync.load_state_dict(torch.load(ROOT/'weights/syncnet_v2.model',map_location='cpu',weights_only=True))
 summary={}
 for cand in CANDIDATES:
  r=judge(cand,detector,identity,sync)
  summary[cand]={'automated_gate_passed':r['automated_gate_passed'],'cases':{c['case']:{'mouth_psnr_db':c['fidelity']['mouth_psnr_db'],'raw_psnr_db':c['fidelity']['raw_psnr_db'],'sync_conf_delta':c['syncnet'][cand]['confidence']-c['syncnet']['native']['confidence'],'identity_delta':c['identity']['mean_delta'],'passed':c['automated_case_passed'],'failed_checks':[k for k,v in c['checks'].items() if not v]} for c in r['cases']}}
  (OUT/'quality-summary.json').write_text(json.dumps(summary,indent=2))
  print('CANDIDATE_DONE',cand,json.dumps(summary[cand]),flush=True)
 print('JUDGING_COMPLETE',flush=True)
if __name__=='__main__':
 import fcntl
 with (OUT/'.judge.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if (OUT/'quality-summary.json').exists() and (OUT/'judge-provenance.json').exists():
   print('QUALITY_JUDGING_ALREADY_COMPLETE',flush=True)
  else:main()

