import json,os,unittest
from unittest.mock import patch
from dataclasses import replace
from aura.configs import CONFIGS
from serve_fast import FastAura
from serve_sage import SageFastAura

def fake_init(self,*args,**kwargs):
 self.cfg=replace(CONFIGS['aura-1.3b'],buckets={1.5:(448,672)})
 self.runtime_info={'resolution':[672,448]}

class ExperimentalProfilesTests(unittest.TestCase):
 def build(self,profile,backend,gate):
  with patch.object(FastAura,'__init__',new=fake_init),patch.dict(os.environ,{'AURA_OUTPUT_PROFILE':profile,'AURA_ATTENTION_BACKEND':backend}),patch('serve_sage.Path.read_text',return_value=json.dumps(gate)),patch('serve_sage.install') as install:
   result=SageFastAura();return result,install.call_args
 def test_fast_mode_keeps_validated_resolution_and_marks_quality_pending(self):
  model,call=self.build('fast','sage_fp16_self',{})
  self.assertEqual(model.runtime_info['resolution'],[672,448]);self.assertFalse(model.runtime_info['independent_quality_gate_passed']);self.assertEqual(call.args,('sage_fp16_self',))
 def test_native_mode_accepts_only_matching_paced_result(self):
  model,call=self.build('native','sage_fp8_self',{'paced_render_gate_passed':True,'selected_settings':{'attention':'sage_fp8_self'}})
  self.assertEqual(model.runtime_info['resolution'],[768,512]);self.assertEqual(list(model.cfg.buckets.values()),[(512,768)]);self.assertFalse(model.runtime_info['independent_quality_gate_passed'])
 def test_native_mode_rejects_failed_deadline_gate(self):
  with self.assertRaisesRegex(RuntimeError,'does not match'):
   self.build('native','sage_fp8_self',{'paced_render_gate_passed':False,'selected_settings':{'attention':'sage_fp8_self'}})
 def test_native_mode_rejects_unmeasured_backend(self):
  with self.assertRaisesRegex(RuntimeError,'does not match'):
   self.build('native','sage_fp16_self',{'paced_render_gate_passed':True,'selected_settings':{'attention':'sage_fp8_self'}})
if __name__=='__main__':unittest.main()
