"""Numerical contracts, including cases that differ from NumPy's loose inputs."""
import numpy as np
import pytest
from ai_engine.math import ops as o


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("layout", ["C", "F", "reversed", "readonly"])
def test_binary_reference_and_ownership(dtype, layout):
    a = np.arange(12, dtype=dtype).reshape(3, 4)
    if layout == "F": a = np.asfortranarray(a)
    if layout == "reversed": a = a[:, ::-1]
    if layout == "readonly": a.flags.writeable = False
    before = a.copy(); b = np.array([1, 2, 3, 4], dtype=dtype)
    for fn, ref in [(o.add, np.add), (o.subtract, np.subtract), (o.multiply, np.multiply)]:
        got = fn(a, b)
        np.testing.assert_array_equal(got, ref(a, b))
        assert got.dtype == dtype and got.flags.c_contiguous and got.flags.writeable
        assert not np.shares_memory(got, a) and not np.shares_memory(got, b)
    np.testing.assert_array_equal(before, a)
    np.testing.assert_array_equal(o.matmul(a, a.T), a @ a.T)
    t = o.transpose(a)
    assert t.shape == (4, 3) and not np.shares_memory(a, t)


def test_dtype_only_promotion_and_invalid_input():
    a = np.ones(3, np.float32); b = np.array(1.0, np.float64)
    assert o.add(a, b).dtype == np.float64
    for invalid in [[], 1., np.float32(1), np.ones(2, int), np.ones(2, np.float16), np.ones(2, dtype=">f8"), np.ma.array([1.])]:
        with pytest.raises(TypeError): o.add(a, invalid)
    with pytest.raises(ValueError): o.matmul(a, a)
    with pytest.raises(ValueError): o.matmul(np.ones((2, 3)), np.ones((2, 2)))
    with pytest.raises(ValueError): o.add(np.ones((2, 3)), np.ones(2))


@pytest.mark.parametrize("shape,axis", [((2,3),0), ((2,3),-1), ((2,3),None), ((),None), ((0,3),1)])
def test_reductions(shape, axis):
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) if shape else np.array(3., np.float32)
    for f, ref in [(o.reduce_sum,np.sum),(o.reduce_mean,np.mean),(o.reduce_max,np.max)]:
        for keep in [False,True]:
            y = f(x, axis, keep)
            assert type(y) is np.ndarray and y.dtype == x.dtype
            np.testing.assert_allclose(y, ref(x,axis=axis,keepdims=keep))
            assert not np.shares_memory(x,y)
    if x.size:
        np.testing.assert_allclose(o.logsumexp(x, axis), np.log(np.exp(x).sum(axis=axis)), rtol=1e-6)


def test_empty_and_axes():
    for axis in [0, None]:
        for fn in [o.reduce_mean,o.reduce_max,o.logsumexp]:
            with pytest.raises(ValueError): fn(np.empty((0,3)),axis)
    assert o.reduce_sum(np.empty(0)).shape == ()
    assert o.vector_dot(np.empty(0),np.empty(0)) == 0
    assert o.vector_l2_norm(np.empty(0)) == 0
    np.testing.assert_array_equal(o.matmul(np.empty((2,0)),np.empty((0,3))),np.zeros((2,3)))
    assert o.softmax(np.empty((0,3))).shape == (0,3)
    with pytest.raises(ValueError): o.softmax(np.empty((2,0)))
    for axis in [True, 0.5, (0,)]:
        with pytest.raises(TypeError): o.reduce_sum(np.ones(2),axis)
    for axis in [1,-2]:
        with pytest.raises(ValueError): o.reduce_sum(np.ones(2),axis)
    with pytest.raises(ValueError): o.softmax(np.array(2.))
    with pytest.raises(TypeError): o.reduce_sum(np.ones(2),keepdims=1)


def test_vectors_broadcast_and_zero_dimensions():
    x=np.array([3.,4.]); y=np.array([1.,2.])
    assert o.vector_dot(x,y) == 11
    np.testing.assert_array_equal(o.vector_outer(x,y),[[3,6],[4,8]])
    np.testing.assert_array_equal(o.vector_scale(x,np.array(2.)),[6,8])
    assert o.vector_l2_norm(x) == 5
    assert o.broadcast_shape((0,3),(1,3)) == (0,3)
    assert o.broadcast_shape((),(2,3)) == (2,3)
    with pytest.raises(ValueError): o.broadcast_shape((0,3),(2,3))
    with pytest.raises(TypeError): o.broadcast_shape((True,),())
    with pytest.raises(ValueError): o.broadcast_shape((-1,),())
    with pytest.raises(TypeError): o.vector_scale(x,2.)
    with pytest.raises(ValueError): o.vector_dot(x,np.ones(3))
    np.testing.assert_allclose(o.vector_l2_norm(np.array([3e200,4e200])),5e200)
    np.testing.assert_allclose(o.vector_l2_norm(np.array([3e-200,4e-200])) / 1e-200,5.)


@pytest.mark.parametrize("dtype",[np.float32,np.float64])
def test_stable_activations(dtype):
    x=np.array([-1000.,-1.,0.,1.,1000.],dtype=dtype)
    np.testing.assert_allclose(o.sigmoid(x),[0,1/(1+np.e),.5,1/(1+np.exp(-1)),1],atol=1e-7)
    np.testing.assert_allclose(o.tanh(x),np.tanh(x))
    np.testing.assert_array_equal(o.relu(x),[0,0,0,1,1000])
    for fn in [o.relu,o.sigmoid,o.tanh]:
        assert fn(np.array(0.,dtype=dtype)).shape == ()
        assert fn(np.empty(0,dtype=dtype)).size == 0
        for bad in [np.nan,np.inf,-np.inf]:
            with pytest.raises(ValueError): fn(np.array([bad],dtype=dtype))
    z=np.array([[1000,1001,999],[1,1,1]],dtype=dtype)
    p=o.softmax(z); lp=o.log_softmax(z)
    np.testing.assert_allclose(p.sum(-1),1,atol=1e-7)
    np.testing.assert_allclose(np.exp(lp),p,atol=1e-7)
    np.testing.assert_allclose(o.softmax(z+10),p,atol=1e-7)
    np.testing.assert_allclose(o.softmax(z.T,axis=0),p.T,atol=1e-7)
    assert p.dtype == dtype
    np.testing.assert_array_equal(o.softmax(np.ones((2,1),dtype)),np.ones((2,1)))


def test_extreme_numerical_policy():
    m=np.finfo(np.float64).max
    np.testing.assert_allclose(o.log_softmax(np.array([1e300,1e300])),[-np.log(2)]*2)
    np.testing.assert_array_equal(o.softmax(np.array([m,-m])),[1,0])
    with pytest.raises(FloatingPointError): o.log_softmax(np.array([m,-m]))
    with pytest.raises(FloatingPointError): o.vector_l2_norm(np.array([m,m]))
    settings=np.geterr().copy()
    assert np.isinf(o.multiply(np.array(m),np.array(2.)))
    assert np.isnan(o.subtract(np.array(np.inf),np.array(np.inf)))
    assert np.geterr() == settings
    for fn in [o.softmax,o.log_softmax,o.logsumexp]:
        with pytest.raises(ValueError): fn(np.array([np.nan]))


def test_broadcast_gradient_and_dtype_metadata():
    g=np.ones((2,3,4))
    np.testing.assert_array_equal(o.reduce_broadcast_gradient(g,(1,4)),np.full((1,4),6.))
    assert o.reduce_broadcast_gradient(g,()) == 24
    np.testing.assert_array_equal(o.reduce_broadcast_gradient(np.empty((0,3)),(1,3)),np.zeros((1,3)))
    with pytest.raises(ValueError): o.reduce_broadcast_gradient(g,(2,4))
    for dtype in [np.float32,np.float64]:
        info=o.dtype_info(dtype)
        assert info.eps == np.finfo(dtype).eps
        assert info.smallest_subnormal < info.smallest_normal
    with pytest.raises(TypeError): o.dtype_info('int64')
