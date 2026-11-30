"""Remote controlled VAE execution optimization with compiled 1.3B DiT."""
import gc,hashlib,json,math,os,shutil,subprocess,time,wave
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
from torch._dynamo.utils import counters
from aura.pipeline import Aura,DEFAULT_PROMPT
from aura.streaming_audio import LiveAudioFeatures,SAMPLE_RATE
from web.media import LiveMuxer
from stable_vae_cache import StableCacheDecoder
from rope_variants import install

ROOT=Path.cwd();MAIN=Path('/workspace/avatar/research/aura')
OUT=MAIN/'runs/rtx1-sage-20261123-01'
MEASURED=20
SAMPLE_CHUNKS={0,1,2,3,7,15,21}

def stats(values):
 a=np.asarray(values,dtype=float)
 return {'mean':float(a.mean()),'p50':float(np.percentile(a,50)),'p95':float(np.percentile(a,95)),'p99':float(np.percentile(a,99)),'sum':float(a.sum())}

def counter_snapshot():return {name:{str(k):int(v) for k,v in values.items()} for name,values in counters.items() if values}

def graphs():return int(counters['stats']['unique_graphs'])

@torch.no_grad()
def run_variant(aura,name,speech,settings):
 folder=OUT/name;folder.mkdir()
 started=time.perf_counter()
 session=aura.start_stream(str(ROOT/'demo/portrait.jpg'),DEFAULT_PROMPT)
 audio=LiveAudioFeatures(aura)
 frames=aura.cfg.frames_per_block*aura.cfg.vae_stride[0]
 count=round(frames/aura.fps*SAMPLE_RATE)
 width=session.lat_w*aura.cfg.vae_stride[2];height=session.lat_h*aura.cfg.vae_stride[1]
 streamed={'bytes':0}
 def emit(data):
  if isinstance(data,bytes):streamed['bytes']+=len(data)
 muxer=LiveMuxer(folder/'output.mp4',width,height,aura.fps,emit)
 setup=time.perf_counter()-started
 rows=[];samples={};offset=0;steady_start=None
 torch.cuda.reset_peak_memory_stats()
 try:
  # Every variant warms all cache phases and requires stable graphs/timings.
  for index in range(60):
   pcm=speech[np.arange(offset,offset+count)%len(speech)].copy();offset+=count
   before=graphs()
   started=time.perf_counter()
   features=audio.extract(pcm,frames)
   video=session.render(features)
   muxer.push(video,pcm,frames)
   elapsed=time.perf_counter()-started
   row={'index':index,'seconds':elapsed,'graphs_before':before,'graphs_after':graphs(),'finite':bool(torch.isfinite(video).all())}
   if not row['finite']:raise RuntimeError('Non-finite output')
   rows.append(row)
   if index in SAMPLE_CHUNKS:
    samples[f'chunk_{index}']=video[:,[0,video.shape[1]//2,video.shape[1]-1],::4,::4].cpu().numpy().copy()
   print(name,'chunk',index+1,'seconds',round(elapsed,5),'graphs',graphs(),flush=True)
   if steady_start is None:
    if len(rows)>=6:
     recent=rows[-3:];times=[r['seconds'] for r in recent]
     graph_stable=all(r['graphs_before']==r['graphs_after'] for r in recent)
     time_stable=max(times)/min(times)<1.2
     if graph_stable and time_stable:steady_start=len(rows)
     elif len(rows)>=30:raise RuntimeError('Compilation did not stabilize within 30 warm-up chunks')
    if steady_start is not None:print(name,'WARMUP_COMPLETE',steady_start,flush=True)
   (folder/'chunks.json').write_text(json.dumps(rows,indent=2))
   if steady_start is not None and len(rows)-steady_start>=MEASURED:break
  if steady_start is None:raise RuntimeError('No stable measurement window')
  measured=rows[steady_start:]
  if len(measured)!=MEASURED:raise RuntimeError('Incomplete steady measurement')
  latency=stats([r['seconds'] for r in measured])
  stable_graphs=all(r['graphs_before']==r['graphs_after'] for r in measured)
  result={'variant':name,'model':'aura-1.3b','resolution':[width,height],'frames_per_chunk':frames,'playback_fps':aura.fps,'steps':list(aura.cfg.denoising_steps),'compile_mode':'max-autotune-no-cudagraphs','compile_dynamic':False,'compile_scope':'transformer blocks plus VAE decoder' if settings['vae_compiled'] else 'transformer blocks','vae_settings':settings,'transformer_storage':'BF16 except time/audio FP32','vae_dtype':str(aura.cfg.vae_dtype),'warmup_chunks':steady_start,'warmup_seconds':sum(r['seconds'] for r in rows[:steady_start]),'portrait_setup_seconds':setup,'measured_chunks':MEASURED,'measured_frames':MEASURED*frames,'latency_seconds':latency,'generation_fps':MEASURED*frames/latency['sum'],'real_time_factor':latency['sum']/MEASURED,'no_new_graphs_during_measurement':stable_graphs,'counters':counter_snapshot(),'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2,'timing_boundary':'Audio features, generation (including DiT/VAE/CPU transfer) and encoder queue submission. Excludes setup, sample copying, quality checks, final encoder drain and playback. Same combined pipeline boundary as remote baseline; not a paced sustained-real-time test.'}
  (folder/'summary.json').write_text(json.dumps(result,indent=2))
  np.savez_compressed(folder/'sampled-frames.npz',**samples)
  print('RESULT',json.dumps(result),flush=True)
  return result
 finally:
  drain=time.perf_counter();muxer.close()
  (folder/'encoder-drain.json').write_text(json.dumps({'seconds':time.perf_counter()-drain,'streamed_bytes':streamed['bytes']}))
  audio.close();session.close()
  del audio,session,muxer
  gc.collect();torch.cuda.empty_cache()


from dataclasses import replace
from aura import model as dit_module
from sage_backend import install as install_attention,int8_fp8,int8_fp16

@torch.no_grad()
def profile_current(aura,speech):
 folder=OUT/'current-fast-profile';folder.mkdir()
 session=aura.start_stream(str(ROOT/'demo/portrait.jpg'),DEFAULT_PROMPT);audio=LiveAudioFeatures(aura)
 width=session.lat_w*8;height=session.lat_h*8
 mux=LiveMuxer(folder/'output.mp4',width,height,16,lambda data:None)
 originals={};times={};rows=[]
 def wrap(obj,name,label):
  original=getattr(obj,name);originals[(obj,name)]=original
  def call(*args,**kwargs):
   torch.cuda.synchronize();start=time.perf_counter();out=original(*args,**kwargs);torch.cuda.synchronize()
   times[label]=times.get(label,0)+time.perf_counter()-start
   return out
  setattr(obj,name,call)
 wrap(aura.model,'forward','dit');wrap(aura,'decode','vae');wrap(aura.model,'encode_audio','audio_tokens');wrap(audio,'extract','audio_features');wrap(mux,'push','pixel_conversion_transfer_encoder_queue')
 try:
  for index in range(12):
   pcm=speech[np.arange(index*24000,(index+1)*24000)%len(speech)].copy();times={};start=time.perf_counter()
   features=audio.extract(pcm,16);video=session.render(features);mux.push(video,pcm,16)
   times['total']=time.perf_counter()-start;rows.append(times.copy());print('PROFILE',index,times,flush=True)
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
   video=session.render(features);mux.push(video,pcm,16)
  prof.export_chrome_trace(str(folder/'trace.json'))
  (folder/'kernels.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=35))
  (folder/'stages.json').write_text(json.dumps(rows,indent=2))
  (folder/'summary.json').write_text(json.dumps({key:stats([row[key] for row in rows[6:]]) for key in rows[-1]},indent=2))
 finally:
  for (obj,name),original in originals.items():setattr(obj,name,original)
  mux.close();audio.close();session.close();gc.collect();torch.cuda.empty_cache()

@torch.no_grad()
def microbench():
 records=[];torch.manual_seed(42)
 for qlen,klen in [(5880,5880),(5880,10584),(5880,15288),(7680,19968)]:
  q=torch.randn(1,qlen,12,128,device='cuda',dtype=torch.bfloat16)
  k=torch.randn(1,klen,12,128,device='cuda',dtype=torch.bfloat16);v=torch.randn_like(k)
  reference=dit_module.attention(q,k,v)
  for name,fn in [('native',dit_module.attention),('sage_fp16_self',int8_fp16),('sage_fp8_self',int8_fp8)]:
   try:
    for _ in range(5):result=fn(q,k,v)
    times=[]
    for _ in range(40):
     start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
     start.record();result=fn(q,k,v);end.record();end.synchronize();times.append(start.elapsed_time(end))
    delta=result.float()-reference.float()
    record={'q':qlen,'k':klen,'backend':name,'latency_ms':stats(times),'relative_l2':float(delta.norm()/reference.float().norm()),'max_abs_error':float(delta.abs().max()),'cosine':float(torch.nn.functional.cosine_similarity(result.float().flatten(),reference.float().flatten(),dim=0))}
   except Exception as error:
    record={'q':qlen,'k':klen,'backend':name,'error':repr(error)}
   records.append(record);print('MICRO',record,flush=True)
 (OUT/'kernel-microbench.json').write_text(json.dumps(records,indent=2))
 return records

@torch.no_grad()
def main():
 import traceback,subprocess
 OUT.mkdir(exist_ok=False)
 metadata={'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'capability':torch.cuda.get_device_capability(),'sage_revision':subprocess.check_output(['git','-C',str(MAIN/'research_kernels/SageAttention-20261123-01'),'rev-parse','HEAD'],text=True).strip(),'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'aura/model.py',ROOT/'aura/pipeline.py',ROOT/'sage_backend.py',Path(__file__)]},'note':'Isolated environment; installed main demo remains unchanged. Instrumented profile is diagnostic, not throughput.'}
 (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2))
 with wave.open(str(ROOT/'demo/speech.wav'),'rb') as f:speech=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('<f4')/32768
 print('LOADING_BASELINE',flush=True)
 aura=Aura('aura-1.3b',compile=False,offload_text_encoder=True,bf16_transformer=True)
 aura.cfg=replace(aura.cfg,buckets={1.5:(448,672)});aura.prepare_static=True;aura.gpu_pixels=True
 install('fp32_inline')
 for i,block in enumerate(aura.model.blocks):aura.model.blocks[i]=torch.compile(block,dynamic=False,fullgraph=True,mode='max-autotune-no-cudagraphs')
 torch.nn.utils.convert_conv3d_weight_memory_format(aura.vae.model.decoder,torch.channels_last_3d)
 torch.nn.utils.convert_conv3d_weight_memory_format(aura.vae.model.conv2,torch.channels_last_3d)
 aura.vae.model.decoder=StableCacheDecoder(aura.vae.model.decoder,True,True)
 profile_current(aura,speech)
 for attempt in range(180):
  if (ROOT/'BUILD_OK').exists():break
  if attempt%6==0:print('WAITING_FOR_ISOLATED_KERNEL_BUILD',attempt,flush=True)
  time.sleep(5)
 else:raise RuntimeError('Kernel build not ready after 15 minutes; profile is saved')
 micro=microbench()
 results=[];failures=[]
 for name in ['native','sage_fp16_self','sage_fp8_self']:
  if name!='native' and any(row.get('error') for row in micro if row['backend']==name):continue
  torch._dynamo.reset();install_attention(name)
  settings={'vae_compiled':True,'attention':name,'scope':'DiT self-attention only; text/audio/VAE use original SDPA','steps_unchanged':True,'resolution_unchanged':True,'prepare_static':True,'gpu_pixels':True,'blocks_dynamic':False,'blocks_mode':'max-autotune-no-cudagraphs'}
  try:
   result=run_variant(aura,name,speech,settings);results.append(result)
  except Exception as error:
   failure={'variant':name,'error':repr(error),'traceback':traceback.format_exc()};failures.append(failure);print('VARIANT_FAILED',failure,flush=True)
  (OUT/'results.json').write_text(json.dumps({'runs':results,'failures':failures,'quality_gate':'Numerical diagnostics only; independent lip-sync and identity gate pending'},indent=2))
 comparisons=[]
 if results and results[0]['variant']=='native':
  with np.load(OUT/'native/sampled-frames.npz') as baseline:
   for result in results[1:]:
    items=[]
    with np.load(OUT/result['variant']/'sampled-frames.npz') as candidate:
     for key in baseline.files:
      diff=candidate[key].astype(np.float64)-baseline[key].astype(np.float64);mse=float((diff**2).mean())
      items.append({'sample':key,'mae':float(abs(diff).mean()),'max_error':float(abs(diff).max()),'psnr_db':10*math.log10(4/mse) if mse else None})
    comparisons.append({'variant':result['variant'],'samples':items})
 (OUT/'comparison.json').write_text(json.dumps(comparisons,indent=2))
 print('EXPERIMENT_COMPLETE',[(r['variant'],r['generation_fps']) for r in results],flush=True)
if __name__=='__main__':main()
