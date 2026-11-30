import unittest
from unittest.mock import patch
from aura.pipeline import Aura
from serve_fast import FastAura

class DummySession:
 def __init__(self,fail=False):self.calls=0;self.closed=False;self.fail=fail
 def render(self,features):
  self.calls+=1
  if self.fail:raise RuntimeError('warmup failed')
 def close(self):self.closed=True

class DummyAudio:
 def __init__(self,*args):self.closed=False
 def extract(self,*args):return None
 def close(self):self.closed=True

class WarmupTests(unittest.TestCase):
 def make_model(self):
  model=FastAura.__new__(FastAura);model._warmed=False;model.runtime_info={}
  return model
 def test_dummy_state_is_closed_before_fresh_real_session(self):
  model=self.make_model();dummy,real,next_real=DummySession(),DummySession(),DummySession();audio=DummyAudio()
  with patch.object(Aura,'start_stream',side_effect=[dummy,real,next_real]) as start,patch('serve_fast.LiveAudioFeatures',return_value=audio):
   self.assertIs(model.start_stream('portrait.jpg'),real)
   self.assertTrue(dummy.closed);self.assertTrue(audio.closed)
   self.assertEqual(dummy.calls,6);self.assertEqual(real.calls,0)
   self.assertIs(model.start_stream('portrait.jpg'),next_real)
   self.assertEqual(start.call_count,3)
 def test_failed_warmup_closes_state_and_remains_unwarmed(self):
  model=self.make_model();dummy=DummySession(fail=True);audio=DummyAudio()
  with patch.object(Aura,'start_stream',return_value=dummy),patch('serve_fast.LiveAudioFeatures',return_value=audio):
   with self.assertRaisesRegex(RuntimeError,'warmup failed'):model.start_stream('portrait.jpg')
  self.assertFalse(model._warmed);self.assertTrue(dummy.closed);self.assertTrue(audio.closed)
if __name__=='__main__':unittest.main()
