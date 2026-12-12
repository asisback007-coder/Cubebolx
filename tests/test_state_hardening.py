"""Post-demo API review regressions; no hyperparameter/result selection."""
from pathlib import Path
import numpy as np
import pytest
from ai_engine.neural import Parameter,StateError
from ai_engine.training.optimizers import SGD,Adam
from ai_engine.tokenizer import ByteBPETokenizer
from ai_engine.neural.transformer import TransformerLM,LMConfig
from ai_engine.storage.checkpoint import save_checkpoint,CheckpointManager


def test_value_assignment_invalidates_gradients_from_old_weights():
    p=Parameter(np.ones(2));optimizer=SGD([('p',p)],lr=.1)
    p.accumulate_grad(np.ones(2));p.assign(np.zeros(2))
    with pytest.raises(StateError):optimizer.step()


def test_boolean_special_token_id_is_not_an_integer_id():
    state=ByteBPETokenizer().to_dict();state['special_tokens']['bos']=True
    with pytest.raises(ValueError):ByteBPETokenizer.from_dict(state)


def test_empty_training_units_count_toward_input_budget():
    with pytest.raises(ValueError,match='budget'):
        ByteBPETokenizer.fit(['']*10001+['abc'],vocab_size=270,split='train',source_fingerprint='d'*64)


def test_merge_table_cannot_be_reassigned_without_rebuilding_pieces():
    tokenizer=ByteBPETokenizer()
    with pytest.raises(AttributeError):tokenizer.merges=((8,9),)


def test_checkpoint_requires_model_optimizer_object_identity(tmp_path):
    config=LMConfig(9,width=4,heads=2,context_length=3)
    a=TransformerLM(config);b=TransformerLM(config);opt=Adam(b.named_parameters())
    with pytest.raises(ValueError,match='same model'):
        save_checkpoint(tmp_path/'wrong.npz',a,opt,np.random.default_rng(1),identity={'fixture':True},progress={'completed_steps':0})


def test_latest_checkpoint_cannot_move_backwards(tmp_path):
    model=TransformerLM(LMConfig(9,width=4,heads=2,context_length=3));opt=Adam(model.named_parameters());rng=np.random.default_rng(1)
    manager=CheckpointManager(tmp_path);opt.step_count=10  # Deliberately constructed state fixture, not a training claim.
    manager.save(model,opt,rng,identity={'fixture':True},progress={'completed_steps':10},validation_loss=4.)
    opt.step_count=5
    with pytest.raises(ValueError,match='advance'):
        manager.save(model,opt,rng,identity={'fixture':True},progress={'completed_steps':5},validation_loss=3.)


def test_failed_parameter_assignment_retains_fresh_gradient():
    p=Parameter(np.ones(2));p.accumulate_grad(np.ones(2))
    with pytest.raises(ValueError):p.assign(np.ones(3))
    assert p._grad_valid and p.version==0


def test_weighted_microbatch_accumulation_matches_valid_token_mean():
    from ai_engine.training.losses import token_loss
    config=LMConfig(9,width=4,heads=2,context_length=3,dtype='float64',seed=97)
    full=TransformerLM(config);micro=TransformerLM(config)
    x=np.array([[1,2,3],[1,4,0]],np.int64);y=np.array([[2,3,5],[4,2,0]],np.int64)
    mask=np.array([[1,1,1],[1,1,0]],bool)
    full.zero_grad();_,gradient=token_loss(full.forward(x,training=True),y,mask);full.backward(gradient)
    micro.zero_grad()
    for i in range(2):
        _,gradient=token_loss(micro.forward(x[i:i+1],training=True),y[i:i+1],mask[i:i+1])
        micro.backward(gradient*(mask[i].sum()/mask.sum()))
    for (name,a),(_,b) in zip(full.named_parameters(),micro.named_parameters()):
        np.testing.assert_allclose(a.grad,b.grad,atol=1e-10,rtol=1e-9,err_msg=name)
