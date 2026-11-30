"""Fresh paired four-step SyncCache-inspired development screen; no deployment."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = HERE.parent
sys.path.insert(0, str(EXP / 'rtx1-stableavatar-001'))
import experiment as helpers
import numpy as np
import torch
from PIL import Image
from aura.pipeline import Aura, AuraVideoSession, DEFAULT_PROMPT
from aura.streaming_audio import LiveAudioFeatures
from web.media import LiveMuxer
from rope_variants import install as install_rope
import taehv_decoder
from policy import Controller, Policy, install


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, default=str))


def roi_weights(aura, reference: dict, omega: float) -> torch.Tensor:
    width, height = reference['size']
    assert (width, height) == tuple(aura.experimental_config['resolution'])
    stride_h = aura.cfg.vae_stride[1] * aura.cfg.patch_size[1]
    stride_w = aura.cfg.vae_stride[2] * aura.cfg.patch_size[2]
    grid_h, grid_w = height // stride_h, width // stride_w
    x1, y1, x2, y2 = reference['box_xyxy']
    mask = torch.zeros(4, grid_h, grid_w, 1, device=aura.device)
    lo_x, lo_y = max(0, int(x1 // stride_w)), max(0, int(y1 // stride_h))
    hi_x, hi_y = min(grid_w, int(np.ceil(x2 / stride_w))), min(grid_h, int(np.ceil(y2 / stride_h)))
    if hi_x <= lo_x or hi_y <= lo_y:
        raise ValueError('Empty face ROI')
    mask[:, lo_y:hi_y, lo_x:hi_x] = 1
    return (1 + omega * mask).reshape(1, -1, 1)


@torch.no_grad()
def render(aura, controller, case, variant, policy, weights, chunks, out):
    name, portrait, speechfile, seed = case
    folder = out / name / variant
    folder.mkdir(parents=True, exist_ok=False)
    controller.configure(policy, weights)
    session = AuraVideoSession(aura, str(helpers.INPUTS / portrait), DEFAULT_PROMPT, seed)
    audio = LiveAudioFeatures(aura)
    speech = helpers.read_audio(helpers.INPUTS / speechfile)
    width, height = aura.experimental_config['resolution']
    fps = aura.fps
    frames_per_chunk = aura.cfg.frames_per_block * aura.cfg.vae_stride[0]
    pcm_samples = round(24000 * frames_per_chunk / fps)
    next_sample = 0
    mux = LiveMuxer(folder / 'output.mp4', width, height, fps, lambda _: None)
    Image.fromarray(helpers.pixels(aura.load_image(str(helpers.INPUTS / portrait))[0], 1)[0].cpu().numpy()).save(folder / 'reference.png')
    rows, samples = [], []
    events = [torch.cuda.Event(enable_timing=True) for _ in range(7)]
    original_encode, original_decode = aura.model.encode_audio, aura.decode
    def encode(*args, **kwargs):
        events[2].record()
        value = original_encode(*args, **kwargs)
        events[3].record()
        return value
    def decode(*args, **kwargs):
        events[4].record()
        value = original_decode(*args, **kwargs)
        events[5].record()
        return value
    aura.model.encode_audio, aura.decode = encode, decode
    try:
        for i in range(chunks):
            pcm = helpers.pcm_at(speech, i * pcm_samples, pcm_samples)
            torch.cuda.synchronize()
            started = time.perf_counter()
            events[0].record()
            features = audio.extract(pcm, frames_per_chunk)
            events[1].record()
            video = session.render(features)
            queue_started = time.perf_counter()
            mux.push(video, pcm, frames_per_chunk)
            events[6].record()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            queue_wall = time.perf_counter() - queue_started
            if not torch.isfinite(video).all():
                raise RuntimeError('Nonfinite output')
            ids = []
            while round(next_sample * fps / 4) < (i + 1) * frames_per_chunk:
                ids.append(round(next_sample * fps / 4) - i * frames_per_chunk)
                next_sample += 1
            samples.append(helpers.pixels(video, frames_per_chunk)[ids].cpu().numpy())
            row = {'index': i, 'seconds': elapsed, 'output_frames': 16,
                   'skipped_visual_blocks': controller.skipped_blocks, 'audio_calls': controller.audio_calls,
                   'stage_ms': {'wav2vec2_gpu': events[0].elapsed_time(events[1]),
                       'audio_conditioning_gpu': events[2].elapsed_time(events[3]),
                       'dit_sampling_gpu_timeline': events[3].elapsed_time(events[4]),
                       'decoder_gpu': events[4].elapsed_time(events[5]),
                       'packing_transfer_queue_wall': 1000 * queue_wall},
                   'weighted_probe_error': controller.error, 'reuse': controller.skip if controller.step == 2 else controller.skipped_blocks > 0}
            assert row['audio_calls'] == 4 * len(aura.model.inject_id)
            rows.append(row)
            print('RENDER', name, variant, i, round(elapsed, 4), 'skipped', controller.skipped_blocks, 'probe', controller.error, flush=True)
        mux.close()
        mux = None
        np.savez_compressed(folder / 'raw-samples.npz', frames=np.concatenate(samples))
        times = np.array([r['seconds'] for r in rows[aura.experimental_config['warmup_chunks']:]])
        dump(folder / 'summary.json', {'case': name, 'variant': variant, 'seed': seed, 'policy': asdict(policy),
             'resolution': [width, height], 'steps': list(aura.cfg.denoising_steps), 'rendered_seconds': chunks * frames_per_chunk / fps, 'playback_fps': fps, 'chunk_seconds': frames_per_chunk / fps, 'warmup_chunks': aura.experimental_config['warmup_chunks'],
             'rows': rows, 'generation_fps': 16 * len(times) / float(times.sum()),
             'latency_seconds': {'mean': float(times.mean()), 'max': float(times.max()),
                                **{f'p{p}': float(np.percentile(times, p)) for p in [50, 95, 99]}},
             'deadline_misses': int((times > frames_per_chunk / fps).sum()), 'sample_fps': 4,
             'timing_boundary': 'Live Wav2Vec2 feature extraction, model, decode, GPU pixel transfer and encoder submission; excludes model/reference setup, warmup, drain, network/display',
             'additional_audio_lookahead_seconds': 0, 'max_allocated_bytes': torch.cuda.max_memory_allocated()})
    finally:
        aura.model.encode_audio, aura.decode = original_encode, original_decode
        if mux:
            mux.close(cancel=True)
        audio.close()
        session.close()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=HERE / 'config.json')
    parser.add_argument('--text-context', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / 'config.json', config)
    rois = json.loads((HERE / 'rois.json').read_text())
    dump(args.out / 'rois.json', rois)
    import aura.pipeline as pipeline_module
    original_t5 = pipeline_module.T5EncoderModel
    if args.text_context:
        cached_context = torch.load(args.text_context, map_location='cpu', weights_only=True)
        class CachedTextEncoder:
            def __init__(self, **kwargs):
                pass
            def __call__(self, prompts, device):
                if prompts != [DEFAULT_PROMPT]:
                    raise ValueError('Cached context only supports the fixed default prompt')
                return [x.to(device) for x in cached_context]
        pipeline_module.T5EncoderModel = CachedTextEncoder
    try:
        aura = Aura(config['model'], compile=False, offload_text_encoder=True, bf16_transformer=True)
    finally:
        pipeline_module.T5EncoderModel = original_t5
    assert list(aura.cfg.denoising_steps) == config['timesteps']
    width, height = config['resolution']
    aura.cfg = replace(aura.cfg, buckets={height / width: (height, width)})
    aura.experimental_config = config
    assert aura.fps == config['playback_fps']
    assert aura.cfg.frames_per_block * aura.cfg.vae_stride[0] == config['output_frames_per_chunk']
    assert config['chunks'] * config['output_frames_per_chunk'] / aura.fps == config['seconds']
    frames_per_chunk = config['output_frames_per_chunk']
    pcm_samples = round(24000 * frames_per_chunk / aura.fps)
    aura.prepare_static, aura.gpu_pixels = True, True
    context = aura.text_encoder([DEFAULT_PROMPT], aura.text_device)
    torch.save(context, args.out / 'text-context.pt')
    aura.text_encoder = lambda prompts, device: context
    decoder = ROOT / config['decoder']
    taehv_decoder.install(aura, weights=str(decoder), raw=True)
    install_rope('fp32_inline')
    torch._dynamo.config.cache_size_limit = 64
    for i, block in enumerate(aura.model.blocks):
        aura.model.blocks[i] = torch.compile(block, fullgraph=True, dynamic=False, mode='max-autotune-no-cudagraphs')
    from huggingface_hub import hf_hub_download
    checkpoint = Path(hf_hub_download(aura.cfg.repo, aura.cfg.checkpoint, local_files_only=True))
    sources = [Path(__file__), HERE / 'policy.py', args.config, HERE / 'rois.json', HERE / 'check_text_transfer.py', HERE / 'text-transfer.json', Path(helpers.__file__),
        Path(sys.modules['aura.model'].__file__), Path(sys.modules['aura.pipeline'].__file__),
        Path(sys.modules['aura.kv_cache'].__file__), Path(sys.modules['aura.streaming_audio'].__file__),
        Path(sys.modules['rope_variants'].__file__), Path(taehv_decoder.__file__), Path(sys.modules['web.media'].__file__)]
    dump(args.out / 'metadata.json', {'torch': torch.__version__, 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(), 'dtype': 'BF16 DiT, FP32 time/audio, FP16 LightTAE v2',
        'source_sha256': {str(p): helpers.sha(p) for p in sources},
        'checkpoint_sha256': helpers.sha(checkpoint), 'decoder_sha256': helpers.sha(decoder),
        'input_sha256': {str(helpers.INPUTS / p): helpers.sha(helpers.INPUTS / p) for c in config['cases'] for p in c[1:3]},
        'model_config': asdict(aura.cfg), 'lookahead_added_seconds': 0,
        'scope': config['scope'], 'paper': 'https://arxiv.org/html/2606.30849v1',
        'quality': 'Four existing development cases, one seed each; no human A/V or final-test claim'})
    if args.text_context:
        dump(args.out / 'text-context-provenance.json', {'source': str(args.text_context), 'sha256': helpers.sha(args.text_context),
            'scope': 'Exact saved default-prompt embedding; avoids repeated CPU T5 loading outside timing. Same tensor for control and candidates.'})
    case = config['cases'][0]
    speech = helpers.read_audio(helpers.INPUTS / case[2])
    audio = LiveAudioFeatures(aura)
    calibration_features = [audio.extract(helpers.pcm_at(speech, i * pcm_samples, pcm_samples), frames_per_chunk).clone()
                            for i in range(config['calibration_chunks'])]
    audio.close()
    # Native model before installation: compare all decoded pixels after wrapper
    # installation AND exact K/V refresh, through eviction and bounded RoPE.
    baseline = AuraVideoSession(aura, str(helpers.INPUTS / case[1]), DEFAULT_PROMPT, case[3])
    expected = [baseline.render(f).cpu() for f in calibration_features[:6]]
    baseline.close()
    controller = install(aura.model, aura.cfg.denoising_steps)
    controller.configure(Policy('verify', tuple(range(1, 30))))
    verification = AuraVideoSession(aura, str(helpers.INPUTS / case[1]), DEFAULT_PROMPT, case[3])
    differences = [float((verification.render(f).cpu() - e).abs().max()) for f, e in zip(calibration_features[:6], expected)]
    verification.close()
    dump(args.out / 'equivalence.json', {'decoded_max_abs_per_chunk': differences, 'final_slot_poison_check': True,
        'includes_eviction': True, 'bounded_rope_enabled': aura.cfg.rope_reindex, 'passed': max(differences) == 0})
    if max(differences):
        raise RuntimeError('Exact-control equivalence failed')
    print('EQUIVALENCE_PASS', differences, flush=True)
    # Warm all residual buffers and cached-path kernels outside recorded timing.
    controller.configure(Policy('fixed', tuple(range(1, 30))))
    warm = AuraVideoSession(aura, str(helpers.INPUTS / case[1]), DEFAULT_PROMPT, case[3])
    for features in calibration_features[:6]:
        warm.render(features)
    warm.close()
    weights = roi_weights(aura, rois[case[0]], config['omega'])
    controller.configure(Policy('probe'), weights)
    probe = AuraVideoSession(aura, str(helpers.INPUTS / case[1]), DEFAULT_PROMPT, case[3])
    errors = []
    for features in calibration_features:
        probe.render(features)
        errors.append(controller.error)
    probe.close()
    threshold = float(np.quantile(errors, config['calibration_quantile']))
    dump(args.out / 'calibration.json', {'weighted_errors': errors, 'quantile': config['calibration_quantile'],
        'threshold': threshold, 'case': case[0], 'scope': 'Development calibration only; fixed before paired quality screens'})
    print('CALIBRATION', errors, 'THRESHOLD', threshold, flush=True)
    for case in config['cases']:
        weights = roi_weights(aura, rois[case[0]], config['omega'])
        for variant, values in config['variants'].items():
            policy = Policy(values['mode'], tuple(values['layers']), threshold=threshold, omega=config['omega'])
            render(aura, controller, case, variant, policy, weights, config['chunks'], args.out)
    dump(args.out / 'cache-memory.json', {'residual_bytes': sum(b.residual.numel() * b.residual.element_size() for b in aura.model.blocks if b.residual is not None),
        'probe_bytes': controller.previous.numel() * controller.previous.element_size(),
        'max_cuda_allocated_bytes': torch.cuda.max_memory_allocated(), 'max_cuda_reserved_bytes': torch.cuda.max_memory_reserved(),
        'bounded': 'One tensor per selected layer plus one first-block probe; generation tags invalidate residuals every chunk and session'})
    (args.out / 'RENDERS_COMPLETE').write_text('Paired renders complete. Judge separately; no deployment.\n')


if __name__ == '__main__':
    main()
