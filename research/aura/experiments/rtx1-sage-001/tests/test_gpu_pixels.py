import unittest
import numpy as np
import torch
from web.media import LiveMuxer

@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class PixelPackingTests(unittest.TestCase):
 def test_gpu_and_cpu_bytes_match_including_first_chunk_padding(self):
  torch.manual_seed(42)
  for count in [13,16]:
   video=torch.randn(3,count,16,16).clamp(-1.25,1.25)
   outputs=[]
   for device in ['cpu','cuda']:
    mux=LiveMuxer.__new__(LiveMuxer)
    mux.audio_queue=object();mux.video_queue=object();saved=[]
    mux._put=lambda queue,data:saved.append(data)
    mux.push(video.to(device),np.arange(24000,dtype=np.float32)/24000,16)
    outputs.append(saved)
   self.assertEqual(outputs[0],outputs[1])
   self.assertEqual(len(outputs[1][1]),16*16*16*3)
if __name__=='__main__':unittest.main()
