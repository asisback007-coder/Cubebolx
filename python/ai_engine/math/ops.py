"""Validated CPU float32/float64 operations; no implicit input conversion.

Raw algebra follows IEEE arithmetic. Stable functions reject nonfinite inputs;
unrepresentable stable outputs raise FloatingPointError. Results own independent,
writable C-order storage (including scalar-shaped arrays). No global RNG/error state.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


FLOAT_DTYPES = (np.dtype("float32"), np.dtype("float64"))


def array(x: np.ndarray, name: str = "input", *, ndim: int | None = None) -> np.ndarray:
    """Validate without casting, reshaping or mutating the caller's array."""
    if type(x) is not np.ndarray or x.dtype not in FLOAT_DTYPES or not x.dtype.isnative:
        raise TypeError(f"{name} must be a native float32/float64 ndarray")
    if ndim is not None and x.ndim != ndim:
        raise ValueError(f"{name} must have rank {ndim}")
    return x


def require_finite(x: np.ndarray, name: str = "input") -> None:
    array(x, name)
    if not isinstance(name, str) or not name:
        raise TypeError("A nonempty diagnostic name is required")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite")


def result(x: np.ndarray, dtype: np.dtype, *, finite: bool = False) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        y = np.array(x, dtype=dtype, order="C", copy=True)
    if finite and not np.isfinite(y).all():
        raise FloatingPointError("Computed result is not finite in the required dtype")
    return y


def axis_index(axis: int, rank: int) -> int:
    if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)):
        raise TypeError("axis must be an integer, not a boolean")
    if not -rank <= axis < rank:
        raise ValueError("axis is out of range")
    return int(axis) % rank


def shape_tuple(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not isinstance(shape, tuple) or any(isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)) for d in shape):
        raise TypeError("shape must be a tuple of integer dimensions")
    if any(d < 0 for d in shape):
        raise ValueError("shape dimensions must be nonnegative")
    return tuple(map(int, shape))


def broadcast_shape(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return np.broadcast_shapes(shape_tuple(a), shape_tuple(b))


def _binary(a: np.ndarray, b: np.ndarray, fn, *, broadcast: bool = True) -> np.ndarray:
    array(a, "left"); array(b, "right")
    if broadcast:
        broadcast_shape(a.shape, b.shape)
    dtype = np.result_type(a.dtype, b.dtype)
    with np.errstate(all="ignore"):
        value = fn(a.astype(dtype, copy=False), b.astype(dtype, copy=False))
    return result(value, dtype)


def add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _binary(a, b, np.add)


def subtract(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _binary(a, b, np.subtract)


def multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _binary(a, b, np.multiply)


def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    array(a, "left", ndim=2); array(b, "right", ndim=2)
    if a.shape[1] != b.shape[0]:
        raise ValueError("Matrix inner dimensions must agree")
    return _binary(a, b, np.matmul, broadcast=False)


def transpose(a: np.ndarray) -> np.ndarray:
    array(a, ndim=2)
    return result(a.T, a.dtype)


def vector_dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    array(a, "left", ndim=1); array(b, "right", ndim=1)
    if a.shape != b.shape:
        raise ValueError("Vector lengths must agree")
    return _binary(a, b, np.dot, broadcast=False)


def vector_outer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    array(a, "left", ndim=1); array(b, "right", ndim=1)
    return _binary(a, b, np.outer, broadcast=False)


def vector_scale(a: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    array(a, "vector", ndim=1); array(alpha, "alpha", ndim=0)
    return multiply(a, alpha)


def vector_l2_norm(a: np.ndarray) -> np.ndarray:
    array(a, ndim=1); require_finite(a)
    work = np.abs(a.astype(np.float64))
    scale = work.max() if work.size else 0.0
    with np.errstate(all="ignore"):
        norm = scale * np.sqrt(np.sum((work / scale) ** 2)) if scale else 0.0
    return result(norm, a.dtype, finite=True)


def _reduction(x: np.ndarray, axis: int | None, keepdims: bool, *, nonempty: bool) -> int | None:
    array(x)
    if type(keepdims) is not bool:
        raise TypeError("keepdims must be a boolean")
    axis = None if axis is None else axis_index(axis, x.ndim)
    count = x.size if axis is None else x.shape[axis]
    if nonempty and count == 0:
        raise ValueError("Cannot reduce an empty domain")
    return axis


def _reduce(x: np.ndarray, axis, keepdims, fn, nonempty: bool) -> np.ndarray:
    axis = _reduction(x, axis, keepdims, nonempty=nonempty)
    with np.errstate(all="ignore"):
        value = fn(x, axis=axis, keepdims=keepdims)
    return result(value, x.dtype)


def reduce_sum(x: np.ndarray, axis=None, keepdims: bool = False) -> np.ndarray:
    return _reduce(x, axis, keepdims, np.sum, False)


def reduce_mean(x: np.ndarray, axis=None, keepdims: bool = False) -> np.ndarray:
    return _reduce(x, axis, keepdims, np.mean, True)


def reduce_max(x: np.ndarray, axis=None, keepdims: bool = False) -> np.ndarray:
    return _reduce(x, axis, keepdims, np.max, True)


def relu(x: np.ndarray) -> np.ndarray:
    require_finite(x)
    return result(np.maximum(x, 0), x.dtype, finite=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    require_finite(x)
    w = x.astype(np.float64)
    y = np.empty_like(w)
    positive = w >= 0
    with np.errstate(under="ignore"):
        y[positive] = 1 / (1 + np.exp(-w[positive]))
        e = np.exp(w[~positive])
        y[~positive] = e / (1 + e)
    return result(y, x.dtype, finite=True)


def tanh(x: np.ndarray) -> np.ndarray:
    require_finite(x)
    return result(np.tanh(x), x.dtype, finite=True)


def _shifted(x: np.ndarray, axis: int | None):
    w = x.astype(np.float64)
    maximum = np.max(w, axis=axis, keepdims=True)
    # Finite extreme endpoints can subtract to -Inf: exp(-Inf) is a valid zero.
    with np.errstate(over="ignore", under="ignore"):
        shifted = w - maximum
        denominator = np.exp(shifted).sum(axis=axis, keepdims=True)
    return maximum, shifted, denominator


def logsumexp(x: np.ndarray, axis=None, keepdims: bool = False) -> np.ndarray:
    axis = _reduction(x, axis, keepdims, nonempty=True)
    require_finite(x)
    maximum, _, denominator = _shifted(x, axis)
    with np.errstate(over="ignore"):
        y = maximum + np.log(denominator)
    if not keepdims:
        y = np.squeeze(y, axis=axis)
    return result(y, x.dtype, finite=True)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    array(x)
    axis = axis_index(axis, x.ndim)
    _reduction(x, axis, True, nonempty=True); require_finite(x)
    _, shifted, denominator = _shifted(x, axis)
    with np.errstate(under="ignore"):
        y = np.exp(shifted) / denominator
    return result(y, x.dtype, finite=True)


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    array(x)
    axis = axis_index(axis, x.ndim)
    _reduction(x, axis, True, nonempty=True); require_finite(x)
    _, shifted, denominator = _shifted(x, axis)
    return result(shifted - np.log(denominator), x.dtype, finite=True)


def reduce_broadcast_gradient(gradient: np.ndarray, input_shape: tuple[int, ...]) -> np.ndarray:
    """Sum (never average) contributions over axes expanded by broadcasting."""
    require_finite(gradient, "gradient")
    shape_tuple(input_shape)
    if len(input_shape) > gradient.ndim or broadcast_shape(input_shape, gradient.shape) != gradient.shape:
        raise ValueError("Input shape cannot broadcast to the gradient shape")
    g = gradient
    with np.errstate(over="ignore", invalid="ignore"):
        while g.ndim > len(input_shape):
            g = g.sum(axis=0)
        for axis, (old, expanded) in enumerate(zip(input_shape, g.shape)):
            if old == 1 and expanded != 1:
                g = g.sum(axis=axis, keepdims=True)
    return result(g.reshape(input_shape), gradient.dtype, finite=True)


@dataclass(frozen=True)
class DtypeInfo:
    name: str
    itemsize: int
    eps: float
    smallest_normal: float
    smallest_subnormal: float
    max: float


def dtype_info(dtype) -> DtypeInfo:
    d = np.dtype(dtype)
    if d not in FLOAT_DTYPES or not d.isnative:
        raise TypeError("Only native float32 and float64 are supported")
    f = np.finfo(d)
    return DtypeInfo(d.name, d.itemsize, float(f.eps), float(f.smallest_normal), float(f.smallest_subnormal), float(f.max))
