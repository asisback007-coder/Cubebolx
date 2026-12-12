"""Small CPU timing probe, not corpus training or a Rust speed comparison.

Run with BLAS thread limits set before importing NumPy. Times include allocations.
The synthetic train-step probe updates a throwaway random model on random arrays.
"""
from __future__ import annotations
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import platform
import resource
import statistics
import time
import numpy as np
from ai_engine.math import ops
from ai_engine.neural.transformer import LMConfig,TransformerLM
from ai_engine.training.optimizers import Adam
from ai_engine.training.trainer import Trainer
from ai_engine.data.batches import Batch
from ai_engine.storage.jsonio import write_json


def timings(fn,*,warmups=3,repeats=12):
    for _ in range(warmups):fn()
    elapsed=[]
    for _ in range(repeats):
        start=time.perf_counter();fn();elapsed.append(time.perf_counter()-start)
    return {'warmups':warmups,'repeats':repeats,'median_seconds':statistics.median(elapsed),
            'min_seconds':min(elapsed),'max_seconds':max(elapsed),'allocation_included':True}


def main():
    rng=np.random.default_rng(312);report={'scope':'Microbenchmarks only; no Rust implementation or speedup claim.',
        'python':platform.python_version(),'numpy':np.__version__,'cpu_count':os.cpu_count(),
        'thread_environment':{k:os.environ.get(k,'unset') for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']},'matrix':{}}
    buf=StringIO()
    with redirect_stdout(buf):np.show_config()
    report['numpy_build_configuration']=buf.getvalue()
    for size in [16,64,256]:
        a=rng.normal(size=(size,size));b=rng.normal(size=(size,size))
        report['matrix'][str(size)]=timings(lambda:ops.matmul(a,b))
    a=rng.normal(size=(16,16)).tolist();b=rng.normal(size=(16,16)).tolist()
    def python_reference():
        return [[sum(a[i][k]*b[k][j] for k in range(16)) for j in range(16)] for i in range(16)]
    np.testing.assert_allclose(python_reference(),np.array(a)@np.array(b),atol=1e-12)
    report['pure_python_16x16']=timings(python_reference,warmups=1,repeats=5)
    config=LMConfig(384,context_length=32,width=32,heads=4,layers=1,ff_multiplier=2,dtype='float32',seed=1234)
    model=TransformerLM(config);opt=Adam(model.named_parameters(),lr=.003);trainer=Trainer(model,opt)
    x=rng.integers(0,384,size=(4,32),dtype=np.int64);y=rng.integers(0,384,size=(4,32),dtype=np.int64)
    batch=Batch(x,y,np.ones_like(x,bool),(0,1,2,3))
    report['model_config']=config.to_dict();report['parameter_count']=config.parameter_count
    report['forward']=timings(lambda:model.forward(x))
    report['synthetic_train_step']=timings(lambda:trainer.step(batch))
    report['memory']={'parameter_bytes':sum(p._value.nbytes for _,p in model.named_parameters()),
                      'parameter_gradient_adam_moment_bytes':sum(p._value.nbytes+p._grad.nbytes for _,p in model.named_parameters())+sum(a.nbytes for a in opt.state_dict()['arrays'].values()),
                      'logits_bytes_per_batch':4*32*384*4,'one_attention_probability_tensor_bytes':4*4*32*32*4,
                      'peak_process_rss_kib_linux':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      'note':'RSS includes interpreter/NumPy/BLAS and microbenchmarks. Not a measured full-corpus-run peak or capacity guarantee.'}
    report['planning_estimate']={'steps':200,'eval_rounds':5,'train_windows':464,'validation_windows':77,'batch_size':4,
        'estimated_compute_seconds':200*report['synthetic_train_step']['median_seconds']+5*(116+20)*report['forward']['median_seconds'],
        'scope':'Extrapolates this same tiny shape only; excludes I/O, checkpoint validation, tokenizer work and jitter. No large-model forecast.'}
    write_json(Path('docs/reports/numpy_cpu_baseline.json'),report)
    print({k:report[k] for k in ['parameter_count','forward','synthetic_train_step','memory','planning_estimate']})


if __name__=='__main__':main()
