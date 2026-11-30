import torch,time,json
from taehv_decoder import TaehvDecode
L="/workspace/avatar/research/aura/research_kernels/lightx2v-autoencoders/"
for name in ["lighttaew2_1","lighttaew2_1_v2"]:
  try:
    d=TaehvDecode(weights=L+name+".safetensors")
    n=sum(p.numel() for p in d.taehv.decoder.parameters())
    lat=torch.randn(16,4,64,96,device="cuda");out=d(lat,True)
    ts=[]
    for i in range(40):
      torch.cuda.synchronize();t=time.perf_counter();d(lat,False);torch.cuda.synchronize();ts.append(time.perf_counter()-t)
    ts=sorted(ts[5:]);print(json.dumps({"name":name,"decoder_params":n,"out":list(out.shape),"p50_ms":1000*ts[len(ts)//2],"max_ms":1000*ts[-1]}))
  except Exception as e:print(name,"ERROR",repr(e)[:400])
d=TaehvDecode();print("taew2_1 decoder params",sum(p.numel() for p in d.taehv.decoder.parameters()))
