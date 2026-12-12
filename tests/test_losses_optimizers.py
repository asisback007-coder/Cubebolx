import copy
import numpy as np
import pytest
from ai_engine.training.losses import mse,cross_entropy,token_loss
from ai_engine.training.optimizers import SGD,Adam,global_norm
from ai_engine.neural import Dense,Parameter,StateError
from ai_engine.neural.gradients import central_difference


@pytest.mark.parametrize('reduction',['none','sum','mean'])
def test_loss_gradients(reduction):
    x=np.array([[.3,-.8,.1],[1.2,.5,-.7]]); labels=np.array([1,2],dtype=np.int64)
    up=np.array([.4,-.2]) if reduction=='none' else None
    loss,grad=cross_entropy(x,labels,reduction=reduction,upstream=up)
    fn=lambda z:float(np.sum(cross_entropy(z,labels,reduction=reduction,upstream=up)[0]*(up if up is not None else 1)))
    np.testing.assert_allclose(grad,central_difference(fn,x),atol=1e-7,rtol=1e-5)
    targets=np.zeros_like(x);up=np.full_like(x,.3) if reduction=='none' else None
    _,grad=mse(x,targets,reduction=reduction,upstream=up)
    fn=lambda z:float(np.sum(mse(z,targets,reduction=reduction,upstream=up)[0]*(up if up is not None else 1)))
    np.testing.assert_allclose(grad,central_difference(fn,x),atol=1e-7,rtol=1e-5)


def test_loss_stability_and_masks():
    loss,g=cross_entropy(np.full((2,3),1e300),np.array([0,1]))
    np.testing.assert_allclose(loss,np.log(3));np.testing.assert_allclose(g.sum(-1),0,atol=1e-16)
    loss,g=cross_entropy(np.ones((2,1),np.float32),np.zeros(2,np.int64));assert loss==0 and not g.any() and g.dtype==np.float32
    x=np.zeros((2,3,4));y=np.zeros((2,3),np.int64);mask=np.array([[1,1,1],[1,0,0]],dtype=bool)
    loss,g=token_loss(x,y,mask);assert loss==pytest.approx(np.log(4)) and not g[~mask].any()
    numeric=central_difference(lambda z:token_loss(z,y,mask)[0],x)
    np.testing.assert_allclose(g,numeric,atol=1e-7)
    with pytest.raises(ValueError):token_loss(x,y,np.zeros_like(mask))
    with pytest.raises(TypeError):cross_entropy(np.ones((2,3)),np.array([0.,1.]))
    with pytest.raises(ValueError):cross_entropy(np.ones((2,3)),np.array([0,3]))
    with pytest.raises(ValueError):mse(np.ones((2,3)),np.ones((1,3)))
    with pytest.raises(FloatingPointError):mse(np.full((1,1),1e300),np.zeros((1,1)))


@pytest.mark.parametrize('kind',[SGD,Adam])
def test_updates_state_and_stale_gradient_guard(kind):
    p=Parameter(np.array([1.,-2.]));opt=kind([('p',p)],lr=.1)
    with pytest.raises(StateError):opt.step()
    p.accumulate_grad(np.array([2.,-4.]));update=opt.step()
    expected=np.array([.8,-1.6]) if kind is SGD else np.array([.9,-1.9])
    np.testing.assert_allclose(p.value,expected,atol=1e-8)
    assert update['parameter_delta_l2']>0 and opt.step_count==1
    with pytest.raises(StateError):opt.step()
    state=opt.state_dict();q=Parameter(p.value);restored=kind([('p',q)],lr=.1);restored.load_state_dict(state)
    for param in [p,q]:param.zero_grad();param.accumulate_grad(np.array([.2,.3]))
    opt.step();restored.step();np.testing.assert_array_equal(p.value,q.value)


def test_adam_reference_two_steps_and_negative_state():
    p=Parameter(np.array([.4]));opt=Adam([('p',p)],lr=.01,beta1=.8,beta2=.9,eps=1e-7)
    m=v=0.;value=.4
    for t,g in enumerate([.3,-.1],1):
        p.zero_grad();p.accumulate_grad(np.array([g]));opt.step()
        m=.8*m+.2*g;v=.9*v+.1*g*g;value-=.01*(m/(1-.8**t))/(np.sqrt(v/(1-.9**t))+1e-7)
        assert p.value[0]==pytest.approx(value,abs=1e-14)
    bad=opt.state_dict();bad['arrays']['v/p'][0]=-1
    with pytest.raises(ValueError):opt.load_state_dict(bad)


def test_failure_atomic_update_clipping_and_invalid_parameters():
    a=Parameter(np.ones(2));b=Parameter(np.ones(2));opt=SGD([('a',a),('b',b)],lr=2.)
    a.accumulate_grad(np.ones(2));b.accumulate_grad(np.full(2,np.finfo(float).max))
    with pytest.raises(FloatingPointError):opt.step()
    np.testing.assert_array_equal(a.value,np.ones(2));assert opt.step_count==0
    a.zero_grad();b.zero_grad();a.accumulate_grad(np.array([3.,4.]));b.accumulate_grad(np.zeros(2))
    status=opt.clip_grad_norm(1.);assert status['gradient_norm_before_clip']==5 and global_norm([a.grad,b.grad])==pytest.approx(1.)
    with pytest.raises(ValueError):Adam([('a',a)],beta1=1.)
    with pytest.raises(ValueError):SGD([('a',a),('b',a)],lr=.1)


@pytest.mark.parametrize('kind',[SGD,Adam])
def test_controlled_linear_regression_learns(kind):
    model=Dense(1,1,np.random.default_rng(9));x=np.array([[-1.],[0.],[1.],[2.]])
    target=2*x+.5;opt=kind(model.named_parameters(),lr=.1)
    first=float(mse(model.forward(x),target)[0])
    before=model.weight.value
    for _ in range(120):
        model.zero_grad();y=model.forward(x,training=True);loss,g=mse(y,target);model.backward(g);opt.step()
    last=float(mse(model.forward(x),target)[0])
    assert last<first*.001 and not np.array_equal(before,model.weight.value)
