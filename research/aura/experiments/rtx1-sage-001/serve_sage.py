"""Opt-in quantized attention demo. The validated server on 8000 stays unchanged."""
import os
import json
from pathlib import Path
from dataclasses import replace
from serve_fast import FastAura
from sage_backend import install
from web import server

class SageFastAura(FastAura):
 def __init__(self,*args,**kwargs):
  backend=os.environ.get('AURA_ATTENTION_BACKEND','sage_fp8_self')
  if backend not in ('sage_fp16_self','sage_fp8_self'):raise ValueError('Unknown experimental attention backend')
  super().__init__(*args,**kwargs)
  profile=os.environ.get('AURA_OUTPUT_PROFILE','fast')
  if profile not in ('fast','native'):raise ValueError('Unknown output profile')
  if profile=='native':
   evidence=Path('/workspace/avatar/research/aura/runs/rtx1-sage-native-paced-20261123-01/results.json')
   report=json.loads(evidence.read_text())
   if not report['paced_render_gate_passed'] or report['selected_settings']['attention']!=backend:
    raise RuntimeError('Native paced-render gate does not match this backend')
   self.cfg=replace(self.cfg,buckets={512/768:(512,768)})
   self.runtime_info.update({'resolution':[768,512],'evidence':str(evidence)})
  install(backend)
  self.runtime_info.update({'attention':backend,'experimental':True,'independent_quality_gate_passed':False,'attention_evidence':'/workspace/avatar/research/aura/runs/rtx1-sage-20261123-01/results.json'})

if __name__=='__main__':
 server.Aura=SageFastAura
 server.main()
