"""Installed numerical computation, not only metadata import, without native code."""
from pathlib import Path
import subprocess
import sys
import json


def test_installed_model_computes_with_native_imports_blocked(tmp_path: Path):
    script=r'''
import importlib.abc
import json
import sys
class NoNative(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'ai_engine_rust' or fullname.startswith('ai_engine_rust.'):
            raise AssertionError('NumPy computation must not need a native module')
        return None
sys.meta_path.insert(0,NoNative())
import numpy as np
from ai_engine.neural.transformer import LMConfig,TransformerLM
from ai_engine.training.losses import token_loss
from ai_engine.training.optimizers import Adam
model=TransformerLM(LMConfig(9,width=4,heads=2,context_length=3))
x=np.array([[1,2,3]],np.int64)
loss,g=token_loss(model.forward(x,training=True),x,np.ones_like(x,bool))
model.backward(g)
step=Adam(model.named_parameters()).step()
assert step['parameter_delta_l2']>0
assert not any(name in sys.modules for name in ['ai_engine_rust','torch','tensorflow','keras','jax'])
print(json.dumps({'finite_loss':bool(np.isfinite(loss)),'updated':True}))
'''
    result=subprocess.run([sys.executable,'-I','-c',script],cwd=tmp_path,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)=={'finite_loss':True,'updated':True}
