"""Paced three-minute renderer/encoder check, with explicit resolution selection."""
import hashlib,json,time,wave
from dataclasses import replace
from pathlib import Path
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
OUT=MAIN/'runs/rtx1-realtime-20261123-01'
MEASURED=180

def stats(values):
 a=np.array(values,dtype=float)
 return {'mean':float(a.mean()),'p50':float(np.percentile(a,50)),'p95':float(np.percentile(a,95)),'p99':float(np.percentile(a,99)),'max':float(a.max())}

@torch.no_grad()
def main():
 prior=json.loads((MAIN/'runs/rtx1-static-20261123-01/results.json').read_text())['runs']
 viable=[r for r in prior if r['latency_seconds']['p99']<1 and r['no_new_graphs_during_measurement']]
 chosen=max(viable or prior,key=lambda r:r['generation_fps'])
 reduced=not bool(viable)
 OUT.mkdir(exist_ok=False)
 print('SELECTED',chosen['variant'],'reduced_resolution',reduced,flush=True)
 meta={'prior_variant':chosen['variant'],'reduced_resolution':reduced,'target_fps':16,'measured_chunks':MEASURED,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'input':'demo/portrait.jpg and cyclic demo/speech.wav','source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ['aura/model.py','aura/pipeline.py','web/media.py','fused_audio.py','stable_vae_cache.py','benchmark_sustained.py','demo/portrait.jpg','demo/speech.wav']}}
 (OUT/'metadata.json').write_text(json.dumps(meta,indent=2))
 aura=Aura('aura-1.3b',compile=False,offload_text_encoder=True,bf16_transformer=True)
 if reduced:aura.cfg=replace(aura.cfg,buckets={1.5:(448,672)})
 install('fp32_inline');aura.prepare_static=True;aura.gpu_pixels=True
 static=chosen['vae_settings'].get('static_blocks',False)
 for i,b in enumerate(aura.model.blocks):aura.model.blocks[i]=torch.compile(b,dynamic=not static,fullgraph=static)
 if chosen['vae_settings'].get('fused_audio'):fuse_audio(aura.model)
 if chosen['vae_settings'].get('cudnn_attention_only'):
  torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(False);torch.backends.cuda.enable_cudnn_sdp(True)
 torch.nn.utils.convert_conv3d_weight_memory_format(aura.vae.model.decoder,torch.channels_last_3d)
 torch.nn.utils.convert_conv3d_weight_memory_format(aura.vae.model.conv2,torch.channels_last_3d)
 aura.vae.model.decoder=StableCacheDecoder(aura.vae.model.decoder,True,True)
 with wave.open(str(ROOT/'demo/speech.wav'),'rb') as f:speech=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('<f4')/32768
 session=aura.start_stream(str(ROOT/'demo/portrait.jpg'),DEFAULT_PROMPT);audio=LiveAudioFeatures(aura)
 width=session.lat_w*8;height=session.lat_h*8
 emitted={'bytes':0}
 def emit(data):
  if isinstance(data,bytes):emitted['bytes']+=len(data)
 mux=LiveMuxer(OUT/'output.mp4',width,height,16,emit)
 rows=[];warmup=[];epoch=None;offset=0
 try:
  for index in range(240):
   pcm=speech[np.arange(offset,offset+24000)%len(speech)].copy();offset+=24000
   if epoch is not None:
    deadline=epoch+len(rows)
    time.sleep(max(0,deadline-time.perf_counter()))
    lag=max(0,time.perf_counter()-deadline)
   else:lag=None
   before=int(counters['stats']['unique_graphs']);start=time.perf_counter()
   features=audio.extract(pcm,16);video=session.render(features);mux.push(video,pcm,16)
   elapsed=time.perf_counter()-start;after=int(counters['stats']['unique_graphs'])
   row={'index':index,'seconds':elapsed,'input_start_lag_s':lag,'new_graphs':after-before,'gpu_allocated_mib':torch.cuda.memory_allocated()/1024**2,'cache_block':session.kv_cache.block_idx,'audio_history_frames':audio.semantic.shape[1],'video_queue':mux.video_queue.qsize(),'audio_queue':mux.audio_queue.qsize()}
   if not bool(torch.isfinite(video).all()):raise RuntimeError('Non-finite output')
   if epoch is None:
    warmup.append(row)
    if len(warmup)>=6 and all(r['new_graphs']==0 for r in warmup[-3:]):epoch=time.perf_counter()
    if len(warmup)>=30:raise RuntimeError('Warmup did not stabilize')
   else:rows.append(row)
   (OUT/'chunks.json').write_text(json.dumps({'warmup':warmup,'measured':rows},indent=2))
   if index%10==0 or elapsed>1:print('CHUNK',index,round(elapsed,4),'lag',lag,'measured',len(rows),flush=True)
   if len(rows)>=MEASURED:break
  total=sum(r['seconds'] for r in rows);lat=stats([r['seconds'] for r in rows])
  result={'resolution':[width,height],'model':'aura-1.3b','steps':[1000,745,498,255],'reduced_resolution':reduced,'selected_settings':chosen['vae_settings'],'warmup_chunks':len(warmup),'measured_chunks':len(rows),'measured_frames':len(rows)*16,'generation_fps':len(rows)*16/total,'chunk_seconds':lat,'input_start_lag_s':stats([r['input_start_lag_s'] for r in rows]),'max_queue_depth':{'video':max(r['video_queue'] for r in rows),'audio':max(r['audio_queue'] for r in rows)},'memory_allocated_mib':{'first':rows[0]['gpu_allocated_mib'],'last':rows[-1]['gpu_allocated_mib'],'max':max(r['gpu_allocated_mib'] for r in rows)},'no_new_graphs':all(r['new_graphs']==0 for r in rows),'input_samples_dropped':0,'paced_render_gate_passed':lat['p99']<1 and all(r['new_graphs']==0 for r in rows) and max(r['input_start_lag_s'] for r in rows)<0.1,'timing_boundary':'Paced one-second PCM chunks; render time includes audio features, DiT, VAE, GPU pixel conversion, DtoH transfer and encoder queue submission. Includes neither initial setup/compilation nor browser/network display. Audio is repeated sample speech, not a live microphone. No independent lip-sync/identity quality gate established.'}
  start=time.perf_counter();mux.close();mux=None;result['final_encoder_drain_s']=time.perf_counter()-start
  (OUT/'results.json').write_text(json.dumps(result,indent=2));print('RESULT',json.dumps(result),flush=True)
 finally:
  if mux is not None:mux.close(cancel=True)
  audio.close();session.close()
main()
