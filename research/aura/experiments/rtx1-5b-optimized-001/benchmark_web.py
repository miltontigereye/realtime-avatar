"""Measure the deployed web pipeline without changing its inference settings."""
import argparse
import asyncio
import hashlib
import json
import platform
import subprocess
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import numpy as np

ROOT = Path.cwd()
BASE = 'http://127.0.0.1:8004'
WARMUP = 2
MEASURED = 20
TOTAL = WARMUP + MEASURED

def command(args):
    return subprocess.check_output(args, text=True).strip()

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

async def run_model(client, model, output, samples):
    async with client.get(BASE+'/api/config') as response:
        config = await response.json()
    if config['busy']:
        raise RuntimeError('The web demo is serving another session; benchmark cannot start')
    form = aiohttp.FormData()
    form.add_field('model', model)
    form.add_field('compile', 'false')
    form.add_field('image', (ROOT/'demo/portrait.jpg').read_bytes(), filename='portrait.jpg', content_type='image/jpeg')
    started = time.perf_counter()
    async with client.post(BASE+'/api/sessions', data=form) as response:
        response.raise_for_status()
        session = await response.json()
    print('START', model, session['id'], flush=True)
    events = []
    chunks = []
    sent = 0
    received_bytes = 0
    ready = None
    offset = 0
    frames = None
    peak_memory = 0
    stop_monitor = asyncio.Event()
    async def monitor():
        nonlocal peak_memory
        with (output/f'{model}-gpu.csv').open('w') as log:
            log.write('elapsed_s,memory_used_mib,gpu_utilization_pct\n')
            while not stop_monitor.is_set():
                proc = await asyncio.create_subprocess_exec('nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits',stdout=asyncio.subprocess.PIPE)
                stdout,_ = await proc.communicate()
                line=stdout.decode().strip()
                if line:
                    peak_memory=max(peak_memory,int(line.split(',')[0]))
                    log.write(f'{time.perf_counter()-started:.3f},{line}\n');log.flush()
                try:
                    await asyncio.wait_for(stop_monitor.wait(), timeout=1)
                except asyncio.TimeoutError:
                    pass
    monitoring=asyncio.create_task(monitor())
    try:
        async with client.ws_connect(BASE+session['websocket'], heartbeat=30, origin=BASE) as ws:
            async def send_block():
                nonlocal sent, offset
                count=round(ready['chunk_seconds']*ready['sample_rate'])
                block=samples[np.arange(offset,offset+count)%len(samples)].astype('<f4')
                offset += count
                for index in range(0,count,1920):
                    await ws.send_bytes(block[index:index+1920].tobytes())
                sent += 1
                if sent == TOTAL:
                    await ws.send_json({'type':'finish'})
            async for message in ws:
                elapsed=time.perf_counter()-started
                if message.type == aiohttp.WSMsgType.BINARY:
                    received_bytes += len(message.data)
                elif message.type == aiohttp.WSMsgType.TEXT:
                    event=json.loads(message.data)
                    events.append({'elapsed_s':elapsed,**event})
                    if event['type']=='status':
                        print(model, event['message'], flush=True)
                    elif event['type']=='ready':
                        ready=event
                        ready_at=time.perf_counter()
                        frames=round(ready['fps']*ready['chunk_seconds'])
                        # Keep two blocks available so timing does not wait on network input.
                        await send_block();await send_block()
                    elif event['type']=='chunk':
                        chunks.append(event)
                        print(model,'chunk',event['chunk'],'seconds',event['render_seconds'],flush=True)
                        if sent<TOTAL:
                            await send_block()
                    elif event['type']=='error':
                        raise RuntimeError(event['message'])
                    elif event['type']=='done':
                        done_at=time.perf_counter()
                        break
            else:
                raise RuntimeError('WebSocket closed without completing generation')
        async with client.get(BASE+event['download']) as response:
            response.raise_for_status()
            (output/f'{model}.mp4').write_bytes(await response.read())
        timings=np.array([e['render_seconds'] for e in chunks[WARMUP:]],dtype=float)
        if len(timings)!=MEASURED:
            raise RuntimeError(f'Expected {MEASURED} measured chunks, got {len(timings)}')
        probe=json.loads(command(['ffprobe','-v','error','-show_entries','format=duration,size:stream=codec_name,width,height,r_frame_rate','-of','json',str(output/f'{model}.mp4')]))
        result={
            'model':model,'session_id':session['id'],'resolution':[ready['width'],ready['height']],
            'playback_fps':ready['fps'],'compile':ready['runtime']['profile'],'compile_dynamic':False,'runtime':ready['runtime'],'denoising_steps':[1000,745,498,255],
            'transformer_storage':'BF16 except time and audio modules FP32','autocast':'BF16',
            'vae_dtype':'BF16' if model=='aura-1.3b' else 'FP32',
            'text_encoder_device':'CPU','transformer_offload_for_decode':False,
            'vae_decode_group':4 if model=='aura-1.3b' else 2,
            'frames_per_chunk':frames,'nominal_chunk_duration_s':ready['chunk_seconds'],
            'warmup_chunks':WARMUP,'warmup_chunk_seconds':[e['render_seconds'] for e in chunks[:WARMUP]],
            'measured_chunks':MEASURED,'measured_frames':MEASURED*frames,
            'measured_render_seconds':float(timings.sum()),
            'generation_fps':float(MEASURED*frames/timings.sum()),
            'real_time_factor':float(timings.sum()/(MEASURED*ready['chunk_seconds'])),
            'chunk_latency_seconds':{'mean':float(timings.mean()),**{f'p{q}':float(np.percentile(timings,q)) for q in [50,95,99]}},
            'request_to_ready_seconds':ready_at-started,
            'ready_to_done_wall_seconds':done_at-ready_at,
            'all_chunks_wall_fps':TOTAL*frames/(done_at-ready_at),
            'peak_sampled_gpu_memory_mib':peak_memory,'streamed_bytes':received_bytes,
            'input':'Repeated demo/speech.wav, no dropped samples, fixed demo/portrait.jpg',
            'timing_boundary':'Server chunk timing: audio features, diffusion, synchronized VAE decode, CPU transfer and pixel conversion, encoder queue submission. Excludes model/portrait setup, audio wait, final encoder drain and browser/network playback. Timings reported by server rounded to 0.01 s.',
            'ffprobe':probe,
        }
        (output/f'{model}.json').write_text(json.dumps(result,indent=2))
        print('RESULT',json.dumps(result),flush=True)
        return result
    finally:
        stop_monitor.set();await monitoring
        (output/f'{model}-events.json').write_text(json.dumps(events,indent=2))
        # Release a failed or unfinished benchmark reservation without affecting other sessions.
        async with client.delete(BASE+f"/api/sessions/{session['id']}") as response:
            await response.read()

async def main():
    global BASE, MEASURED, TOTAL
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--base', default=BASE)
    parser.add_argument('--chunks', type=int, default=MEASURED)
    args=parser.parse_args()
    BASE=args.base
    MEASURED=args.chunks
    TOTAL=WARMUP+MEASURED
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    (output/'benchmark.py').write_bytes(Path(__file__).read_bytes())
    metadata={
        'started_utc':datetime.now(timezone.utc).isoformat(),'python':sys.version,'platform':platform.platform(),
        'gpu':command(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader']),
        'gpu_processes_before':command(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader']),
        'source_sha256':{p:digest(ROOT/p) for p in ['web/server.py','web/media.py','aura/pipeline.py','aura/configs.py','aura/streaming_audio.py','demo/portrait.jpg','demo/speech.wav']},
    }
    metadata['fast_source_sha256']={p:digest(ROOT/p) for p in ['serve_optimized.py','taehv_decoder.py','rope_variants.py','web/static/index.html','web/static/app.js']}
    (output/'metadata.json').write_text(json.dumps(metadata,indent=2))
    (output/'packages.txt').write_text(command(['uv','pip','freeze','--python','/workspace/avatar/research/aura/.venv/bin/python']))
    with wave.open(str(ROOT/'demo/speech.wav'),'rb') as audio:
        assert audio.getframerate()==24000 and audio.getsampwidth()==2 and audio.getnchannels()==1
        samples=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2').astype('<f4')/32768
    results=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as client:
        for model in ['aura-5b']:
            results.append(await run_model(client,model,output,samples))
    (output/'results.json').write_text(json.dumps(results,indent=2))
    assert results[0]["resolution"]==[1280,704], results[0]["resolution"]
    passed = results[0]['generation_fps'] >= 25 and results[0]['chunk_latency_seconds']['p99'] <= .64
    print('WEB_INTEGRATION_PASSED; REALTIME_GATE', passed, output, flush=True)
asyncio.run(main())
