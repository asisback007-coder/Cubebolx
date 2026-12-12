import numpy as np
import pytest
from ai_engine.neural.normalization import LayerNorm
from ai_engine.neural.embedding import Embedding
from ai_engine.neural.attention import CausalSelfAttention,causal_probabilities
from ai_engine.neural.transformer import LMConfig,TransformerLM
from ai_engine.neural.gradients import central_difference,gradient_errors
from ai_engine.training.losses import token_loss
from ai_engine.training.optimizers import Adam


def all_gradients(module,x,upstream):
    module.zero_grad();module.forward(x,training=True);dx=module.backward(upstream)
    worst=0.
    if dx is not None:
        numeric=central_difference(lambda z:np.sum(module.forward(z)*upstream),x)
        np.testing.assert_allclose(dx,numeric,atol=1e-7,rtol=1e-5)
    for name,p in module.named_parameters():
        original=p.value;analytic=p.grad
        def loss(value):
            p.assign(value)
            return np.sum(module.forward(x)*upstream)
        try:numeric=central_difference(loss,original)
        finally:p.assign(original)
        error=gradient_errors(analytic,numeric);worst=max(worst,error['max_normalized'])
        np.testing.assert_allclose(analytic,numeric,atol=1e-7,rtol=1e-5,err_msg=name)
    return worst


def test_layernorm_all_derivatives_and_constant_rows():
    norm=LayerNorm(3);rng=np.random.default_rng(19)
    x=rng.normal(size=(2,2,3));g=rng.normal(size=x.shape)
    assert all_gradients(norm,x,g)<1e-7
    const=np.ones((2,3));np.testing.assert_array_equal(norm.forward(const),np.zeros_like(const))
    norm.forward(const,training=True);assert np.isfinite(norm.backward(np.ones_like(const))).all()
    with pytest.raises(FloatingPointError):norm.forward(np.array([[1e300,-1e300,0.]]))
    assert norm.state=='failed';norm.reset_state()


def test_embedding_repeated_ids():
    layer=Embedding(7,3,np.random.default_rng(2));ids=np.array([[1,1,3],[3,2,1]],np.int64)
    y=layer.forward(ids,training=True);assert y.shape==(2,3,3)
    assert layer.backward(np.ones_like(y)) is None
    expected=np.zeros((7,3));expected[1]=3;expected[2]=1;expected[3]=2
    np.testing.assert_array_equal(layer.weight.grad,expected)
    with pytest.raises(TypeError):layer.forward(ids.astype(np.float64))
    with pytest.raises(ValueError):layer.forward(np.array([[-1]],np.int64))


def test_attention_all_gradients_and_mask():
    rng=np.random.default_rng(8);a=CausalSelfAttention(4,2,rng)
    x=rng.normal(size=(1,3,4));g=rng.normal(size=x.shape)
    assert all_gradients(a,x,g)<1e-7
    p=causal_probabilities(np.zeros((1,2,3,3)))
    np.testing.assert_allclose(p[0,0],[[1,0,0],[.5,.5,0],[1/3,1/3,1/3]])
    with pytest.raises(ValueError):causal_probabilities(np.ones((2,3)))
    with pytest.raises(ValueError):CausalSelfAttention(3,2,rng)


def test_attention_future_cannot_influence_past_values_or_gradients():
    rng=np.random.default_rng(11);a=CausalSelfAttention(4,2,rng)
    x=rng.normal(size=(1,4,4));changed=x.copy();changed[:,2:,:]+=20
    np.testing.assert_array_equal(a.forward(x)[:,:2],a.forward(changed)[:,:2])
    y=a.forward(x,training=True);g=np.zeros_like(y);g[:,0]=1
    dx=a.backward(g);np.testing.assert_array_equal(dx[:,1:],np.zeros_like(dx[:,1:]))


def test_transformer_every_parameter_finite_differences():
    config=LMConfig(vocab_size=9,context_length=3,width=4,heads=2,layers=1,ff_multiplier=2,dtype='float64',seed=17)
    model=TransformerLM(config);x=np.array([[1,2,1]],np.int64);y=np.array([[2,1,3]],np.int64);mask=np.ones_like(x,bool)
    loss,dl=token_loss(model.forward(x,training=True),y,mask);model.backward(dl)
    assert np.isfinite(loss)
    count=0
    for name,p in model.named_parameters():
        original=p.value;analytic=p.grad
        def objective(value):
            p.assign(value)
            return token_loss(model.forward(x),y,mask)[0]
        try:numeric=central_difference(objective,original)
        finally:p.assign(original)
        np.testing.assert_allclose(analytic,numeric,atol=1e-7,rtol=1e-5,err_msg=name)
        count+=original.size
    assert count==config.parameter_count
    assert all(m.state=='idle' for m in model.modules())
    assert all(p._locks==0 for _,p in model.named_parameters())


@pytest.mark.parametrize('dtype',['float32','float64'])
def test_transformer_two_blocks_shapes_reproducibility_and_causality(dtype):
    cfg=LMConfig(vocab_size=13,context_length=5,width=8,heads=2,layers=2,dtype=dtype)
    a=TransformerLM(cfg);b=TransformerLM(cfg);ids=np.array([[1,2,3,4],[5,5,6,7]],np.int64)
    before=a.state_dict();logits=a.forward(ids)
    assert logits.shape==(2,4,13) and logits.dtype==np.dtype(dtype)
    np.testing.assert_array_equal(logits,b.forward(ids))
    other=ids.copy();other[:,3]=8
    np.testing.assert_array_equal(logits[:,:3],a.forward(other)[:,:3])
    assert all(m.state=='idle' for m in a.modules())
    for n,p in a.named_parameters():np.testing.assert_array_equal(p.value,before[n])
    a.zero_grad();loss,g=token_loss(a.forward(ids,training=True),ids,np.ones_like(ids,bool));a.backward(g)
    opt=Adam(a.named_parameters());opt.clip_grad_norm(1.);assert opt.step()['parameter_delta_l2']>0
    with pytest.raises(ValueError):a.forward(np.ones((1,6),np.int64))


def test_model_state_validation_is_atomic():
    a=TransformerLM(LMConfig(11,width=4,heads=2,context_length=3));before=a.state_dict();bad=a.state_dict()
    bad[next(iter(bad))]=np.ones(1,np.float32)
    with pytest.raises(ValueError):a.load_state_dict(bad)
    for n,p in a.named_parameters():np.testing.assert_array_equal(p.value,before[n])


def test_tiny_repeated_sequence_overfit_is_pipeline_test_not_capability():
    model=TransformerLM(LMConfig(8,width=8,heads=2,context_length=4,seed=77))
    x=np.array([[1,3,4,3],[1,3,4,3]],np.int64);y=np.array([[3,4,3,2],[3,4,3,2]],np.int64);mask=np.ones_like(x,bool)
    first=float(token_loss(model.forward(x),y,mask)[0]);opt=Adam(model.named_parameters(),lr=.02)
    for _ in range(60):
        model.zero_grad();loss,g=token_loss(model.forward(x,training=True),y,mask);model.backward(g);opt.clip_grad_norm(1.);opt.step()
    last=float(token_loss(model.forward(x),y,mask)[0])
    assert last<first*.1 and last<.15
