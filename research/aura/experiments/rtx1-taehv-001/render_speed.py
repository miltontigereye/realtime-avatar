"""Native 768x512 TAEHV decoder screen: paired quality renders (4 cases x 16 s) per variant, then a matched
unpaced throughput screen. Rendering is deterministic and the decoder does not feed back into the DiT, so
wan_native vs taehv_native isolates the decoder. CPU judging runs afterwards (judge.py)."""
import sys, json, time, gc, wave, hashlib, threading, urllib.request
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SAGE = EXP / 'rtx1-sage-001'; QUAL = EXP / 'rtx1-quality-001'
sys.path.insert(0, str(SAGE)); sys.path.insert(0, str(EXP / 'rtx1-selective-sage-001'))
from aura.pipeline import Aura, DEFAULT_PROMPT
from aura.streaming_audio import LiveAudioFeatures
from web.media import LiveMuxer
from stable_vae_cache import StableCacheDecoder
from rope_variants import install as install_rope
import benchmark_sage as bench
import selective_backend as sel
import taehv_decoder
from torch._dynamo.utils import counters
OUT = Path('/workspace/avatar/research/aura/runs/rtx1-taehv-20261124-02')
W, H = 768, 512
CASES = [('existing', 'portrait.jpg', 'speech-24k.wav', 42), ('fashion', 'fashion_blogger-face.jpg', 'fashion_blogger-24k.wav', 7),
         ('grandmother', 'kitchen_grandmother-face.jpg', 'kitchen_grandmother-24k.wav', 123), ('producer', 'music_producer-face.jpg', 'music_producer-24k.wav', 2026)]
# variant -> (decoder, attention policy for steps [1000,745,498,255])
VARIANTS = {
    'native': ('wan', ('native',) * 4),        # judge baseline name
    'taehv_native': ('taehv', ('native',) * 4),
    'taehv_fp8': ('taehv', ('fp8',) * 4),
}
POLICIES = {k: v[1] for k, v in VARIANTS.items()}
def read_audio(path):
    with wave.open(str(path), 'rb') as f:
        assert f.getframerate() == 24000 and f.getnchannels() == 1 and f.getsampwidth() == 2
        return np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float32) / 32768
def health():
    result = {}
    for port in [8000, 8002]:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/config', timeout=3) as r:
                result[str(port)] = json.load(r)
        except Exception as e:
            result[str(port)] = {'unreachable': str(e), 'busy': False}
    if any(x.get('busy') for x in result.values()):
        raise RuntimeError('Another demo inference is active')
    return result
def monitor(stop):
    with (OUT / 'service-monitor.jsonl').open('a') as log:
        while not stop.is_set():
            try: row = {'time': time.time(), 'services': health()}
            except Exception as e: row = {'time': time.time(), 'error': str(e)}
            log.write(json.dumps(row) + '\n'); log.flush(); stop.wait(2)
def pixel(video, frames=16):
    if video.shape[1] < frames:
        video = torch.cat([video[:, :1].expand(-1, frames - video.shape[1], -1, -1), video], dim=1)
    return ((video.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).contiguous()
@torch.no_grad()
def render(aura, case, variant, seconds=16):
    name, image, audioname, seed = case; health()
    folder = OUT / name / variant; folder.mkdir(parents=True)
    speech = read_audio(QUAL / 'inputs' / audioname)
    session = aura.start_stream(str(QUAL / 'inputs' / image), DEFAULT_PROMPT, seed)
    audio = LiveAudioFeatures(aura); mux = LiveMuxer(folder / 'output.mp4', W, H, 16, lambda data: None)
    from PIL import Image
    Image.fromarray(pixel(aura.load_image(str(QUAL / 'inputs' / image))[0], 1)[0].cpu().numpy()).save(folder / 'reference.png')
    rows = []; samples = []
    try:
        for i in range(seconds):
            health(); pcm = speech[np.arange(i * 24000, (i + 1) * 24000) % len(speech)].copy()
            before = int(counters['stats']['unique_graphs']); t = time.perf_counter()
            video = session.render(audio.extract(pcm, 16)); mux.push(video, pcm, 16)
            elapsed = time.perf_counter() - t
            if not torch.isfinite(video).all(): raise RuntimeError('Nonfinite output')
            samples.append(pixel(video)[::4].cpu().numpy())
            rows.append({'index': i, 'seconds': elapsed, 'new_graphs': int(counters['stats']['unique_graphs']) - before})
            print('QUALITY', name, variant, i, round(elapsed, 4), flush=True)
        np.savez_compressed(folder / 'raw-samples.npz', frames=np.concatenate(samples))
        mux.close(); mux = None
        result = {'case': name, 'variant': variant, 'policy': POLICIES[variant], 'seed': seed, 'rendered_seconds': seconds, 'rows': rows,
                  'resolution': [W, H], 'steps': list(aura.cfg.denoising_steps), 'raw_sampling': 'Every fourth display frame including first-chunk padding; uint8 before compression'}
        (folder / 'summary.json').write_text(json.dumps(result, indent=2)); return result
    finally:
        if mux: mux.close(cancel=True)
        audio.close(); session.close(); gc.collect(); torch.cuda.empty_cache()
@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False)
    files = [HERE / 'render_speed.py', HERE / 'taehv_decoder.py', EXP / 'rtx1-selective-sage-001/selective_backend.py', SAGE / 'sage_backend.py', SAGE / 'benchmark_sage.py', SAGE / 'aura/model.py', SAGE / 'aura/pipeline.py']
    (OUT / 'metadata.json').write_text(json.dumps({'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(), 'cuda': torch.version.cuda, 'cases': CASES, 'variants': VARIANTS, 'taehv': 'madebyollin/taehv@011dfc2 taew2_1.safetensors sha256 04766eac...93f, FP16, streaming',
        'resolution': [W, H], 'steps': [1000, 745, 498, 255], 'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        'initial_health': health(), 'scope': 'Long DiT self-attention only; text/audio cross-attention and VAE attention stay on SDPA.'}, indent=2))
    stop = threading.Event(); thread = threading.Thread(target=monitor, args=(stop,), daemon=True); thread.start()
    try:
        print('LOADING', flush=True)
        aura = Aura('aura-1.3b', compile=False, offload_text_encoder=True, bf16_transformer=True)
        aura.cfg = replace(aura.cfg, buckets={H / W: (H, W)}); aura.prepare_static = True; aura.gpu_pixels = True
        context = aura.text_encoder([DEFAULT_PROMPT], aura.text_device)
        aura.text_encoder = lambda prompts, device: context
        install_rope('fp32_inline')
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 16)
        for i, block in enumerate(aura.model.blocks):
            aura.model.blocks[i] = torch.compile(block, dynamic=False, fullgraph=True, mode='max-autotune-no-cudagraphs')
        torch.nn.utils.convert_conv3d_weight_memory_format(aura.vae.model.decoder, torch.channels_last_3d)
        torch.nn.utils.convert_conv3d_weight_memory_format(aura.vae.model.conv2, torch.channels_last_3d)
        aura.vae.model.decoder = StableCacheDecoder(aura.vae.model.decoder, True, True)
        sel.install(aura)
        decoders = {'wan': aura.decode}
        taehv_decoder.install(aura); decoders['taehv'] = aura.decode
        def use(variant):
            dec, policy = VARIANTS[variant]
            aura.decode = decoders[dec]; sel.set_policy(policy)
        renders = []
        for variant in VARIANTS:
            use(variant)
            for case in CASES:
                renders.append(render(aura, case, variant))
                (OUT / 'renders.json').write_text(json.dumps(renders, indent=2))
        (OUT / 'QUALITY_RENDERS_DONE').write_text('Judge with judge.py; no promotion yet.\n')
        # Matched unpaced throughput screen (same harness as rtx1-sage-001), demo portrait/speech.
        bench.OUT = OUT / 'speed'; bench.OUT.mkdir(); bench.ROOT = SAGE
        with wave.open(str(SAGE / 'demo/speech.wav'), 'rb') as f:
            speech = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype('<f4') / 32768
        speed = []
        VARIANTS['wan_fp8'] = ('wan', ('fp8',) * 4); POLICIES['wan_fp8'] = VARIANTS['wan_fp8'][1]
        for variant in ['native', 'taehv_native', 'wan_fp8', 'taehv_fp8']:
            use(variant)
            settings = {'vae_compiled': True, 'decoder': VARIANTS[variant][0], 'attention_policy': POLICIES[variant], 'scope': 'DiT self-attention only', 'prepare_static': True, 'gpu_pixels': True, 'resolution_variant': 'native 768x512'}
            r = bench.run_variant(aura, variant, speech, settings); speed.append(r)
            (OUT / 'speed-results.json').write_text(json.dumps(speed, indent=2))
        print('SPEED', [(r['variant'], round(r['generation_fps'], 3), round(r['latency_seconds']['p99'], 4)) for r in speed], flush=True)
        print('ALL_DONE', flush=True)
    finally:
        stop.set(); thread.join(timeout=5)
if __name__ == '__main__':
    main()
