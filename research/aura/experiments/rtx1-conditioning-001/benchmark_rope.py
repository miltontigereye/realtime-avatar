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
OUT=MAIN/'runs/rtx1-rope-20261123-01'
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
    samples[f'chunk_{index}']=video[:,[0,video.shape[1]//2,video.shape[1]-1],::4,::4].numpy().copy()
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
  result={'variant':name,'model':'aura-1.3b','resolution':[width,height],'frames_per_chunk':frames,'playback_fps':aura.fps,'steps':list(aura.cfg.denoising_steps),'compile_mode':'default','compile_dynamic':True,'compile_scope':'transformer blocks plus VAE decoder' if settings['vae_compiled'] else 'transformer blocks','vae_settings':settings,'transformer_storage':'BF16 except time/audio FP32','vae_dtype':str(aura.cfg.vae_dtype),'warmup_chunks':steady_start,'warmup_seconds':sum(r['seconds'] for r in rows[:steady_start]),'portrait_setup_seconds':setup,'measured_chunks':MEASURED,'measured_frames':MEASURED*frames,'latency_seconds':latency,'generation_fps':MEASURED*frames/latency['sum'],'real_time_factor':latency['sum']/MEASURED,'no_new_graphs_during_measurement':stable_graphs,'counters':counter_snapshot(),'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,'peak_reserved_mib':torch.cuda.max_memory_reserved()/1024**2,'timing_boundary':'Audio features, generation (including DiT/VAE/CPU transfer) and encoder queue submission. Excludes setup, sample copying, quality checks, final encoder drain and playback. Same combined pipeline boundary as remote baseline; not a paced sustained-real-time test.'}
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
 import traceback
 import unittest
 suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_*precision.py')
 checked=unittest.TextTestRunner(verbosity=2).run(suite)
 if not checked.wasSuccessful():raise RuntimeError('Compiler guard equivalence tests failed')
 print('GUARD_TESTS_PASSED',flush=True)
 OUT.mkdir(parents=True,exist_ok=False)
 (OUT/'benchmark_rope.py').write_bytes(Path(__file__).read_bytes())
 metadata={'started_utc':datetime.now(timezone.utc).isoformat(),'baseline':'rtx-pro-6000-blackwell-001','previous_compiled_run':'rtx1-compile-20261123-01','previous_failed_dynamic_vae_run':'rtx1-vae-20261123-01','previous_failed_static_vae_run':'rtx1-vae-20261123-02','compiler_compat_string_guard':True,'previous_stride_recompile_failure':'rtx1-vae-20261123-03','previous_vae_run':'rtx1-vae-20261123-04','experiment':'RoPE arithmetic/representation; VAE fixed compiled channels-last','canonical_cache_layout':True,'torch':torch.__version__,'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'gpu':torch.cuda.get_device_name(0),'capability':torch.cuda.get_device_capability(0),'environment':{key:os.environ.get(key) for key in ['OMP_NUM_THREADS','HF_HOME','PYTORCH_CUDA_ALLOC_CONF','TORCHINDUCTOR_CACHE_DIR','TORCHINDUCTOR_COMPILE_THREADS','TORCH_LOGS']},'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['rope_variants.py','stable_vae_cache.py','aura/pipeline.py','aura/model.py','aura/wan/vae2_1.py','aura/kv_cache.py','web/media.py','demo/portrait.jpg','demo/speech.wav']},'cudnn_benchmark':torch.backends.cudnn.benchmark,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,'gpu_processes':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True)}
 (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2))
 with wave.open(str(ROOT/'demo/speech.wav'),'rb') as audio:
  assert audio.getframerate()==SAMPLE_RATE and audio.getsampwidth()==2 and audio.getnchannels()==1
  speech=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2').astype('<f4')/32768
 print('LOADING_1.3B',flush=True)
 started=time.perf_counter();aura=Aura('aura-1.3b',compile=False,offload_text_encoder=True,bf16_transformer=True)
 metadata['model_load_seconds']=time.perf_counter()-started
 for index,block in enumerate(aura.model.blocks):aura.model.blocks[index]=torch.compile(block,dynamic=True)
 decoder=aura.vae.model.decoder
 metadata['decoder_conv3d_modules']=sum(isinstance(module,torch.nn.Conv3d) for module in decoder.modules())
 metadata['vae_parameter_dtypes_before']=sorted({str(parameter.dtype) for parameter in aura.vae.model.parameters()})
 (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2))
 variants=[('fp64_control',True,True),('fp32_inline',True,True),('fp32_prepacked',True,True)]
 results=[];failures=[]
 for name,compile_vae,channels_last in variants:
  print('START_VARIANT',name,flush=True)
  torch._dynamo.reset()  # Clear prior variant guards; retain default recompile limits.
  install(name)
  memory_format=torch.channels_last_3d if channels_last else torch.contiguous_format
  torch.nn.utils.convert_conv3d_weight_memory_format(decoder,memory_format)
  torch.nn.utils.convert_conv3d_weight_memory_format(aura.vae.model.conv2,memory_format)
  # Keep a single original decoder and compile a wrapper for this layout. Mutated
  # causal feature-cache state must be captured; fullgraph rejects silent breaks.
  aura.vae.model.decoder=StableCacheDecoder(decoder,compile_vae,channels_last)
  settings={'rope_variant':name,'frequency_angles_generated_in_fp64':True,'vae_compiled':compile_vae,'vae_compile_dynamic':False if compile_vae else None,'vae_compile_fullgraph':True if compile_vae else None,'conv3d_weight_memory_format':'channels_last_3d' if channels_last else 'contiguous','precision_unchanged':True,'decode_group_unchanged':4,'canonical_feature_cache_layout':True}
  try:
   result=run_variant(aura,name,speech,settings);results.append(result)
  except Exception as error:
   failure={'variant':name,'exception':repr(error),'traceback':traceback.format_exc()};failures.append(failure)
   (OUT/(name+'-failure.json')).write_text(json.dumps(failure,indent=2))
   print('VARIANT_FAILED',name,repr(error),flush=True)
   aura.vae.model.clear_cache();gc.collect();torch.cuda.empty_cache()
  (OUT/'partial-results.json').write_text(json.dumps({'runs':results,'failures':failures},indent=2))
 if not results or results[0]['variant']!='fp64_control':raise RuntimeError('Control variant did not complete')
 comparisons=[]
 with np.load(OUT/'fp64_control/sampled-frames.npz') as baseline:
  for result in results[1:]:
   sampled=[]
   with np.load(OUT/result['variant']/'sampled-frames.npz') as candidate:
    for key in baseline.files:
     if key not in candidate:continue
     difference=candidate[key].astype(np.float64)-baseline[key].astype(np.float64)
     mse=float(np.square(difference).mean())
     sampled.append({'sample':key,'mean_abs_error':float(np.abs(difference).mean()),'max_abs_error':float(np.abs(difference).max()),'psnr_db':10*math.log10(4/mse) if mse else None})
   comparisons.append({'variant':result['variant'],'samples':sampled})
 comparison={'control':'fp64_control','comparisons':comparisons,'caveat':'Three spatially subsampled raw frames from seven matching chunks, same audio and seed. PSNR and errors are numerical diagnostics, not a perceptual, lip-sync or long-stream acceptance gate.'}
 (OUT/'comparison.json').write_text(json.dumps(comparison,indent=2))
 best=max(results,key=lambda result:result['generation_fps'])
 report={'runs':results,'failures':failures,'fastest_variant':best['variant'],'speedup_vs_control':best['generation_fps']/results[0]['generation_fps'],'target_fps':16,'target_met_short_window':best['generation_fps']>=16 and best['no_new_graphs_during_measurement'],'sustained_realtime_demonstrated':False}
 (OUT/'results.json').write_text(json.dumps(report,indent=2))
 print('ROPE_EXPERIMENT_COMPLETE',json.dumps({'fastest':best['variant'],'fps':best['generation_fps'],'speedup':report['speedup_vs_control'],'failures':len(failures)}),flush=True)
main()
