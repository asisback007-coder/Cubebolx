from copy import deepcopy
from io import BytesIO
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import zipfile
import numpy as np
import pytest
from ai_engine.data.pilot import PilotRecord
from ai_engine.data.batches import WindowDataset
from ai_engine.tokenizer import ByteBPETokenizer
from ai_engine.neural.transformer import LMConfig,TransformerLM
from ai_engine.training.optimizers import Adam
from ai_engine.training.trainer import Trainer
from ai_engine.training.evaluation import evaluate,loss_alerts
from ai_engine.storage.checkpoint import save_checkpoint,load_checkpoint,CheckpointManager
from ai_engine.storage.jsonio import atomic_bytes,loads
from ai_engine.inference import generate_ids

IDENTITY={'scope':'original software fixture only','data_sha256':hashlib.sha256(b'abc/def-fixture').hexdigest()}


def setup():
    tok=ByteBPETokenizer()
    rows=tuple(PilotRecord(str(i),str(i),'train','conversation',('software_fixture',),'en',(('user',a),('assistant',b)),'fixture') for i,(a,b) in enumerate([('abc','def'),('xyz','qrs')]))
    ds=WindowDataset(rows,tok,8)
    model=TransformerLM(LMConfig(tok.vocab_size,context_length=8,width=8,heads=2,seed=9))
    opt=Adam(model.named_parameters(),lr=.003);rng=np.random.default_rng(717)
    return model,opt,rng,ds


def advance(model,opt,rng,ds,n):
    trainer=Trainer(model,opt)
    return [trainer.step(ds.sample(rng,2))['loss'] for _ in range(n)]


def test_checkpoint_exact_resume_parameters_moments_rng_losses_and_predictions(tmp_path):
    a,oa,ra,ds=setup();full=advance(a,oa,ra,ds,12)
    b,ob,rb,_=setup();first=advance(b,ob,rb,ds,5)
    p=tmp_path/'resume.npz';save_checkpoint(p,b,ob,rb,identity=IDENTITY,progress={'completed_steps':5})
    c,oc,rc,_=setup();progress=load_checkpoint(p,c,oc,rc,expected_identity=IDENTITY)
    assert progress['completed_steps']==5 and oc.step_count==5
    np.testing.assert_array_equal(b.forward(ds.batch([0]).inputs),c.forward(ds.batch([0]).inputs))
    tail=advance(c,oc,rc,ds,7)
    assert first+tail==full
    for name,param in a.named_parameters():np.testing.assert_array_equal(param.value,c.state_dict()[name])
    for name,state in oa.state_dict()['arrays'].items():np.testing.assert_array_equal(state,oc.state_dict()['arrays'][name])
    assert ra.bit_generator.state==rc.bit_generator.state
    with pytest.raises(FileExistsError):save_checkpoint(p,c,oc,rc,identity=IDENTITY,progress={'completed_steps':12})


def test_checkpoint_identity_and_corruption_do_not_mutate_live_state(tmp_path):
    model,opt,rng,ds=setup();advance(model,opt,rng,ds,1)
    p=tmp_path/'good.npz';save_checkpoint(p,model,opt,rng,identity=IDENTITY,progress={'completed_steps':1})
    before=model.state_dict();rng_before=deepcopy(rng.bit_generator.state);opt_before=opt.state_dict()
    with pytest.raises(ValueError,match='identity'):load_checkpoint(p,model,opt,rng,expected_identity={'different':'data'})
    with zipfile.ZipFile(p) as z:payload={name:z.read(name) for name in z.namelist()}
    first=next(n for n in payload if n.endswith('.npy'));changed=bytearray(payload[first]);changed[-1]^=1;payload[first]=bytes(changed)
    bad=tmp_path/'corrupt.npz'
    with zipfile.ZipFile(bad,'w') as z:
        for n,v in payload.items():z.writestr(n,v)
    with pytest.raises(ValueError,match='checksum'):load_checkpoint(bad,model,opt,rng,expected_identity=IDENTITY)
    for n,pv in before.items():np.testing.assert_array_equal(pv,model.state_dict()[n])
    assert rng.bit_generator.state==rng_before and opt.step_count==opt_before['step_count']


def test_checkpoint_rejects_forged_array_header_and_pickle(tmp_path):
    m,o,r,d=setup();p=tmp_path/'good.npz';save_checkpoint(p,m,o,r,identity=IDENTITY,progress={'completed_steps':0})
    with zipfile.ZipFile(p) as z:original={n:z.read(n) for n in z.namelist()}
    for array in [np.ones((1,),np.float64),np.array([object()],dtype=object)]:
        payload=original.copy();meta=json.loads(payload['metadata.json']);desc=meta['arrays'][0]
        stream=BytesIO();np.save(stream,array,allow_pickle=True);payload[desc['member']]=stream.getvalue()
        desc['sha256']=hashlib.sha256(stream.getvalue()).hexdigest();payload['metadata.json']=json.dumps(meta).encode()
        bad=tmp_path/'bad.npz'
        with zipfile.ZipFile(bad,'w') as z:
            for n,v in payload.items():z.writestr(n,v)
        with pytest.raises(ValueError,match='NPY'):load_checkpoint(bad,m,o,r,expected_identity=IDENTITY)


def test_best_checkpoint_is_not_overwritten_by_worse_or_nan(tmp_path):
    m,o,r,d=setup();manager=CheckpointManager(tmp_path)
    manager.save(m,o,r,identity=IDENTITY,progress={'completed_steps':0},validation_loss=5.)
    best=manager.pointer('best');best_bytes=(tmp_path/best['file']).read_bytes()
    advance(m,o,r,d,1)
    CheckpointManager(tmp_path).save(m,o,r,identity=IDENTITY,progress={'completed_steps':1},validation_loss=6.)
    assert manager.pointer('best')==best and manager.pointer('latest')['step']==1
    assert (tmp_path/best['file']).read_bytes()==best_bytes
    advance(m,o,r,d,1)
    with pytest.raises(ValueError):manager.save(m,o,r,identity=IDENTITY,progress={'completed_steps':2},validation_loss=float('nan'))
    assert manager.pointer('best')==best and not (tmp_path/'step_000002.npz').exists()
    manager.save(m,o,r,identity=IDENTITY,progress={'completed_steps':2},validation_loss=4.)
    assert manager.pointer('best')['step']==2


def test_atomic_write_failure_keeps_previous_bytes(tmp_path):
    p=tmp_path/'file';p.write_bytes(b'old')
    with patch('ai_engine.storage.jsonio.os.replace',side_effect=OSError('simulated filesystem failure')):
        with pytest.raises(OSError):atomic_bytes(p,b'new')
    assert p.read_bytes()==b'old' and not list(tmp_path.glob('.cubebolx-*'))


def test_evaluation_is_token_weighted_batch_invariant_and_read_only():
    model,opt,rng,ds=setup();advance(model,opt,rng,ds,2)
    before=model.state_dict();state=deepcopy(rng.bit_generator.state)
    a=evaluate(model,ds,batch_size=1);b=evaluate(model,ds,batch_size=3)
    assert a['target_tokens']==ds.valid_targets
    assert a['nll']==pytest.approx(b['nll'],abs=2e-6)  # BLAS batch rounding may differ.
    assert a['perplexity']==pytest.approx(np.exp(a['nll']))
    assert all(v['status']=='not_evaluated' for v in a['capability_evaluation'].values())
    for n,p in model.named_parameters():np.testing.assert_array_equal(before[n],p.value)
    assert rng.bit_generator.state==state
    assert loss_alerts(1.,2.,previous_train=1.2,previous_validation=1.5)==['large_train_validation_gap','possible_overfitting_train_down_validation_up']
    with pytest.raises(FloatingPointError):loss_alerts(float('nan'),1.)


def test_generation_reproducible_and_bounded_no_cache_mutation():
    model,opt,rng,ds=setup();prompt=[1,4,ord('a')+7,6,5]
    a=generate_ids(model,prompt,max_new_tokens=7,temperature=.8,top_k=12,rng=np.random.default_rng(5),forbidden_ids=(0,1))
    b=generate_ids(model,prompt,max_new_tokens=7,temperature=.8,top_k=12,rng=np.random.default_rng(5),forbidden_ids=(0,1))
    assert a==b and len(a.new_ids)<=7 and a.context_truncations>0
    assert all(m.state=='idle' for m in model.modules())
    greedy=generate_ids(model,prompt,max_new_tokens=1)
    stopped=generate_ids(model,prompt,max_new_tokens=3,stop_ids=(greedy.new_ids[0],))
    assert stopped.stop_reason=='stop_token' and len(stopped.new_ids)==1
    with pytest.raises(ValueError):generate_ids(model,prompt,temperature=.8)
    with pytest.raises(ValueError):generate_ids(model,prompt,max_new_tokens=513)


def test_failed_training_step_never_updates_or_leaves_consumable_gradients():
    model,opt,rng,ds=setup();before=model.state_dict();batch=ds.batch([0]);batch.targets[0,0]=999999
    with pytest.raises(ValueError):Trainer(model,opt).step(batch)
    assert model.state=='failed' and opt.step_count==0
    assert all(not p._grad_valid and p._locks==0 for _,p in model.named_parameters())
    for n,p in model.named_parameters():np.testing.assert_array_equal(p.value,before[n])
    model.reset_state();advance(model,opt,rng,ds,1)
