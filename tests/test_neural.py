import numpy as np
import pytest
from ai_engine.neural import Parameter, Dense, ReLU, Sigmoid, Tanh, Sequential, StateError
from ai_engine.neural.gradients import central_difference, gradient_errors


def test_parameter_ownership_and_failure_atomicity():
    a=np.ones((2,3)); p=Parameter(a); a.fill(0)
    assert p.value.sum()==6
    snapshot=p.value; snapshot.fill(2); assert p.value.sum()==6
    p.accumulate_grad(np.ones_like(a)); p.accumulate_grad(np.ones_like(a))
    assert p.grad.sum()==12 and not np.shares_memory(p.value,p.grad)
    for bad in [np.zeros(3),np.zeros((2,3),np.float32),np.full((2,3),np.inf)]:
        with pytest.raises(ValueError): p.assign(bad)
    assert p.version==0 and p.value.sum()==6
    p.assign(np.zeros_like(a)); assert p.version==1
    p.zero_grad(); assert not p.grad.any()
    with pytest.raises(TypeError): Parameter(np.ones(2,int))
    with pytest.raises(ValueError): Parameter(np.empty(0))


def test_dense_manual_and_accumulation():
    layer=Dense(2,2,np.random.default_rng(1))
    layer.weight.assign(np.array([[1.,2.],[3.,4.]])); layer.bias.assign(np.array([.5,-.5]))
    x=np.array([[1.,2.],[3.,4.]]); g=np.array([[1.,3.],[2.,4.]])
    y=layer.forward(x,training=True)
    np.testing.assert_array_equal(y,x@layer.weight.value+layer.bias.value)
    expected=x.T@g; x.fill(0); y.fill(0)  # Cached input is owned.
    np.testing.assert_array_equal(layer.backward(g),g@layer.weight.value.T)
    np.testing.assert_array_equal(layer.weight.grad,expected)
    layer.forward(np.array([[1.,2.],[3.,4.]]),training=True);layer.backward(g)
    np.testing.assert_array_equal(layer.weight.grad,2*expected)
    assert layer.state=='idle'
    with pytest.raises(StateError):layer.backward(g)


@pytest.mark.parametrize('kind',[ReLU,Sigmoid,Tanh])
def test_activation_gradients(kind):
    layer=kind(); x=np.array([[-.7,.3],[1.2,-1.8]]);g=np.array([[.1,-.4],[.3,1.1]])
    layer.forward(x,training=True);dx=layer.backward(g)
    numeric=central_difference(lambda z:np.sum(layer.forward(z)*g),x)
    np.testing.assert_allclose(dx,numeric,atol=1e-7,rtol=1e-5)
    if kind is ReLU:
        layer.forward(np.zeros((1,1)),training=True)
        assert layer.backward(np.ones((1,1)))[0,0]==0


def test_sequential_all_parameter_and_input_gradients():
    rng=np.random.default_rng(7)
    net=Sequential([Dense(2,3,rng),Tanh(),Dense(3,2,rng,bias=False)])
    x=np.array([[.2,-.4],[.7,.8]]);g=np.array([[.2,.3],[-.1,.9]])
    net.forward(x,training=True);dx=net.backward(g)
    np.testing.assert_allclose(dx,central_difference(lambda z:np.sum(net.forward(z)*g),x),atol=1e-7,rtol=1e-5)
    for name,p in net.named_parameters():
        original=p.value;analytic=p.grad
        def objective(value):
            p.assign(value)
            return np.sum(net.forward(x)*g)
        numeric=central_difference(objective,original);p.assign(original)
        assert gradient_errors(analytic,numeric)['max_absolute']<1e-7,name
        np.testing.assert_allclose(analytic,numeric,atol=1e-7,rtol=1e-5)


def test_cache_lifecycle_input_errors_and_mutation_guard():
    layer=Dense(2,3,np.random.default_rng(5))
    with pytest.raises(ValueError):layer.forward(np.ones((2,4)))
    assert layer.state=='idle'
    layer.forward(np.ones((2,2)),training=True)
    with pytest.raises(StateError):layer.forward(np.ones((2,2)))
    with pytest.raises(StateError):layer.weight.assign(layer.weight.value)
    with pytest.raises(ValueError):layer.backward(np.ones((2,2)))
    assert layer.state=='ready'
    layer.backward(np.ones((2,3)))
    assert layer.weight._locks==0
    layer.forward(np.ones((1,2)),training=True);layer.clear_cache()
    assert layer.state=='idle' and layer.weight._locks==0


def test_failure_marks_gradients_unusable_and_reset_recovers():
    net=Sequential([Dense(1,1,np.random.default_rng(1)),Tanh()])
    p=net.named_parameters()[0][1];p.assign(np.full((1,1),np.finfo(float).max))
    with pytest.raises(FloatingPointError):net.forward(np.full((1,1),2.),training=True)
    assert net.state=='failed' and not p._grad_valid and p._locks==0
    with pytest.raises(StateError):net.forward(np.ones((1,1)))
    net.reset_state();p.assign(np.ones((1,1)))
    assert np.isfinite(net.forward(np.ones((1,1)))).all()


def test_reject_reuse_dimensions_and_dtypes():
    layer=Dense(2,3,np.random.default_rng(1))
    with pytest.raises(ValueError):Sequential([layer,layer])
    with pytest.raises(ValueError):Sequential([layer,Dense(2,1,np.random.default_rng(2))])
    with pytest.raises(ValueError):layer.forward(np.ones((2,2),np.float32))
    with pytest.raises(ValueError):Dense(True,2,np.random.default_rng(1))
    with pytest.raises(ValueError):Dense(1,2,np.random.default_rng(1),initializer='unknown')


def test_seeded_initialization_does_not_touch_global_rng():
    np.random.seed(19);before=np.random.get_state()
    a=Dense(2,3,np.random.default_rng(99));b=Dense(2,3,np.random.default_rng(99))
    np.testing.assert_array_equal(a.weight.value,b.weight.value)
    after=np.random.get_state()
    assert before[0]==after[0] and before[2:]==after[2:]
    np.testing.assert_array_equal(before[1],after[1])
