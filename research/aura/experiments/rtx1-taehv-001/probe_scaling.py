"""Which latent convention does each tiny decoder expect? Encode 17 real frames with the Wan2.1 VAE,
decode with taew2_1 / lighttaew2_1(_v2) from normalized and from raw latents, PSNR vs input."""
import sys, glob, json, subprocess
import numpy as np, torch
sys.path.insert(0, '/workspace/avatar/research/aura/experiments/rtx1-sage-001')
from aura.wan.vae2_1 import Wan2_1_VAE
from taehv_decoder import TaehvDecode
L = '/workspace/avatar/research/aura/research_kernels/lightx2v-autoencoders/'
vae_path = glob.glob('/workspace/cache/huggingface/hub/models--Wan-AI--Wan2.1-T2V-1.3B/snapshots/*/Wan2.1_VAE.pth')[0]
vae = Wan2_1_VAE(vae_pth=vae_path, dtype=torch.float32, device='cuda')
mp4 = '/workspace/avatar/research/aura/runs/rtx1-taehv-20261124-02/existing/native/output.mp4'
raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', mp4, '-frames:v', '17', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'])
frames = np.frombuffer(raw, np.uint8).reshape(17, 512, 768, 3)
x = torch.from_numpy(frames).float().cuda().permute(3, 0, 1, 2) / 127.5 - 1  # C,T,H,W
with torch.no_grad():
    zn = vae.encode([x])[0]  # normalized latents [16,5,64,96]
    mean, inv_std = vae.scale
    zr = zn / inv_std.view(-1, 1, 1, 1) + mean.view(-1, 1, 1, 1)
    print('latent std normalized', float(zn.std()), 'raw', float(zr.std()))
    def psnr(v):
        a = ((v.clamp(-1, 1) + 1) * 127.5).round().permute(1, 2, 3, 0).cpu().numpy()
        n = min(len(a), 17); mse = ((a[:n] - frames[:n].astype(float)) ** 2).mean()
        return round(10 * np.log10(255 ** 2 / mse), 2), list(v.shape)
    out = {'wan_vae': psnr(vae.decode([zn])[0].float())}
    for name, path in [('taew2_1', None), ('lighttaew2_1', L + 'lighttaew2_1.safetensors'), ('lighttaew2_1_v2', L + 'lighttaew2_1_v2.safetensors')]:
        d = TaehvDecode() if path is None else TaehvDecode(weights=path)
        out[name + '/normalized'] = psnr(d(zn, True))
        out[name + '/raw'] = psnr(d(zr, True))
print(json.dumps(out, indent=1))
