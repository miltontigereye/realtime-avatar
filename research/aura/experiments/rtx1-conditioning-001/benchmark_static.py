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
from fused_audio import install as fuse_audio

ROOT=Path.cwd();MAIN=Path('/workspace/avatar/research/aura')
OUT=MAIN/'runs/rtx1-static-20261123-01'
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
  result={'variant':name,'model':'aura-1.3b','resolution':[width,height],'frames_per_chunk':frames,'playback_fps':aura.fps,'steps':list(aura.cfg.denoising_steps),'compile_mode':'default','compile_dynamic':settings.get('static_blocks') is not True,'compile_scope':'transformer blocks plus VAE decoder' if settings['vae_compiled'] else 'transformer blocks','vae_settings':settings,'transformer_storage':'BF16 except time/audio FP32','vae_dtype':str(aura.cfg.vae_dtype),'warmup_chunks':steady_start,'warmup_seconds':sum(r['seconds'] for r in rows[:steady_start]),'portrait_setup_seconds':setup,'measured_chunks':MEASURED,'measured_frames':MEASURED*frames,'latency_seconds':latency,'generation_fps':MEASURED*frames/latency['sum'],'real_time_factor':latency['sum']/MEASURED,'no_new_graphs_during_measurement':stable_graphs,'counters':counter_snapshot(),'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2,'timing_boundary':'Audio features, generation (including DiT/VAE/CPU transfer) and encoder queue submission. Excludes setup, sample copying, quality checks, final encoder drain and playback. Same combined pipeline boundary as remote baseline; not a paced sustained-real-time test.'}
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


@torch.no_grad()
def main():
 OUT.mkdir(exist_ok=False)
 metadata={'started_utc':datetime.now(timezone.utc).isoformat(),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'aura/model.py',ROOT/'aura/pipeline.py',ROOT/'web/media.py',Path(__file__)]}}
 (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2))
 with wave.open(str(ROOT/'demo/speech.wav'),'rb') as f:speech=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('<f4')/32768
 print('LOADING',flush=True)
 aura=Aura('aura-1.3b',compile=False,offload_text_encoder=True,bf16_transformer=True)
 install('fp32_inline')
 for i,b in enumerate(aura.model.blocks):aura.model.blocks[i]=torch.compile(b,dynamic=True)
 torch.nn.utils.convert_conv3d_weight_memory_format(aura.vae.model.decoder,torch.channels_last_3d)
 torch.nn.utils.convert_conv3d_weight_memory_format(aura.vae.model.conv2,torch.channels_last_3d)
 aura.vae.model.decoder=StableCacheDecoder(aura.vae.model.decoder,True,True)
 results=[]
 for name,prepare,gpu,autotune in [('control',True,True,False),('static_fused_audio',True,True,False),('static_fused_audio_cudnn',True,True,False)]:
  if name=='static_fused_audio':
   torch._dynamo.reset()
   for i,b in enumerate(aura.model.blocks):aura.model.blocks[i]=torch.compile(b._orig_mod,dynamic=False,fullgraph=True)
   fuse_audio(aura.model)
  if name=='static_fused_audio_cudnn':
   torch._dynamo.reset()
   torch.backends.cuda.enable_flash_sdp(False)
   torch.backends.cuda.enable_mem_efficient_sdp(False)
   torch.backends.cuda.enable_math_sdp(False)
   torch.backends.cuda.enable_cudnn_sdp(True)
  aura.prepare_static=prepare;aura.gpu_pixels=gpu
  torch.backends.cudnn.benchmark=autotune
  if autotune:torch.backends.cudnn.benchmark_limit=10
  settings={'vae_compiled':True,'rope':'fp32_inline','prepare_static':prepare,'gpu_pixels':gpu,'cudnn_benchmark':autotune,'cudnn_benchmark_limit':torch.backends.cudnn.benchmark_limit,'static_blocks':name!='control','fused_audio':name!='control','cudnn_attention_only':name=='static_fused_audio_cudnn'}
  print('VARIANT',name,settings,flush=True)
  result=run_variant(aura,name,speech,settings);results.append(result)
  (OUT/'results.json').write_text(json.dumps({'runs':results,'target_fps':16,'sustained_realtime_demonstrated':False},indent=2))
 comparisons=[]
 with np.load(OUT/'control/sampled-frames.npz') as baseline:
  for result in results[1:]:
   items=[]
   with np.load(OUT/result['variant']/'sampled-frames.npz') as candidate:
    for key in baseline.files:
     diff=candidate[key].astype(np.float64)-baseline[key].astype(np.float64)
     mse=float((diff**2).mean())
     items.append({'sample':key,'mae':float(abs(diff).mean()),'max_error':float(abs(diff).max()),'psnr_db':10*math.log10(4/mse) if mse else None})
   comparisons.append({'variant':result['variant'],'samples':items})
 (OUT/'comparison.json').write_text(json.dumps(comparisons,indent=2))
 print('COMPLETE',[(r['variant'],r['generation_fps']) for r in results],flush=True)
main()
