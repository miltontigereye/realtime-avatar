"""End-to-end check of the avatar web API (session -> WebSocket PCM stream -> chunks -> MP4 download).

Usage: web_check.py --base http://127.0.0.1:8001 --out <dir> [--seconds 30] [--model avatar-quality]
Streams the demo speech (looped) as float32 PCM, records per-chunk render_seconds from the server's
chunk events, downloads the video and probes it. Writes <out>/web-check.json.
"""
import argparse
import asyncio
import json
import subprocess
import time
import wave
from pathlib import Path

import aiohttp
import numpy as np

AURA = Path('/workspace/avatar/research/aura')


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--model', default='avatar-quality')
    ap.add_argument('--warmup-chunks', type=int, default=2)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with wave.open(str(AURA / 'demo/speech.wav')) as w:
        assert w.getframerate() == 24000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype('<f4') / 32768
    need = int(args.seconds * 24000)
    pcm = np.tile(pcm, need // len(pcm) + 1)[:need].astype('<f4')
    events, started = [], time.perf_counter()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as client:
        async with client.get(args.base + '/api/config') as r:
            config = await r.json()
        if config.get('busy'):
            raise SystemExit('server busy')
        form = aiohttp.FormData()
        form.add_field('model', args.model)
        form.add_field('compile', 'false')
        form.add_field('image', (AURA / 'demo/portrait.jpg').read_bytes(), filename='portrait.jpg', content_type='image/jpeg')
        async with client.post(args.base + '/api/sessions', data=form) as r:
            r.raise_for_status()
            session = await r.json()
        async with client.ws_connect(args.base + session['websocket'], max_msg_size=0) as ws:
            step = 4800  # 0.2 s packets at real-time pace, like a live microphone (the server's audio queue is bounded)

            async def feed():
                t0 = time.perf_counter()
                for k, i in enumerate(range(0, len(pcm), step)):
                    await ws.send_bytes(pcm[i:i + step].tobytes())
                    await asyncio.sleep(max(0.0, t0 + (k + 1) * step / 24000 - time.perf_counter()))
                await ws.send_str(json.dumps({'type': 'finish'}))

            feeder = None  # start streaming only after the server's "ready" event, like the browser client
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    ev = json.loads(msg.data)
                    ev['t'] = time.perf_counter() - started
                    if ev.get('type') == 'ready' and feeder is None:
                        feeder = asyncio.create_task(feed())
                    if ev.get('type') != 'buffer':
                        events.append(ev)
                    if ev.get('type') in ('done', 'error'):
                        break
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
            if feeder is not None:
                feeder.cancel()
        done = next((e for e in events if e['type'] == 'done'), None)
        video = None
        if done and done.get('download'):
            async with client.get(args.base + done['download']) as r:
                r.raise_for_status()
                video = args.out / 'output.mp4'
                video.write_bytes(await r.read())
    chunks = [e for e in events if e['type'] == 'chunk']
    secs = np.array([c['render_seconds'] for c in chunks[args.warmup_chunks:]]) if len(chunks) > args.warmup_chunks else np.array([])
    probe = None
    if video:
        probe = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-show_entries',
                                           'stream=codec_name,width,height,r_frame_rate,nb_read_frames:format=duration',
                                           '-of', 'json', str(video)], capture_output=True, text=True).stdout)
    result = {'base': args.base, 'model': args.model, 'config': config, 'session': session['id'],
              'chunks': len(chunks), 'measured_chunks': int(secs.size),
              'render_seconds': {'p50': float(np.percentile(secs, 50)), 'p95': float(np.percentile(secs, 95)),
                                 'max': float(secs.max()), 'over_0.64': int((secs > 0.64).sum())} if secs.size else None,
              'first_chunk_event_seconds': chunks[0]['t'] if chunks else None,
              'errors': [e for e in events if e['type'] == 'error'], 'done': done, 'video_probe': probe,
              'wall_seconds': time.perf_counter() - started,
              'note': 'render_seconds is the server-side per-chunk time (features + render + mux enqueue).'}
    (args.out / 'web-check.json').write_text(json.dumps(result, indent=2))
    (args.out / 'events.json').write_text(json.dumps(events, indent=2))
    print(json.dumps({k: result[k] for k in ('chunks', 'measured_chunks', 'render_seconds', 'errors', 'first_chunk_event_seconds', 'wall_seconds')}, indent=1))
    print('VIDEO', json.dumps(probe))


if __name__ == '__main__':
    asyncio.run(main())
