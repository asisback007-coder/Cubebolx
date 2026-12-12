"""Stateless losses return (loss, derivative), not an implicit gradient tape.

Float64 work improves stability. Outputs/derivatives return in model dtype.
Mean cross-entropy divides by examples; token_loss divides by VALID target tokens.
"""
from __future__ import annotations
import numpy as np
from ai_engine.math import ops


def _reduce(losses, derivative, dtype, reduction, upstream):
    if reduction not in {"none", "sum", "mean"}:
        raise ValueError("reduction must be none, sum or mean")
    shape = losses.shape if reduction == "none" else ()
    if upstream is None:
        if reduction == "none":
            raise ValueError("Unreduced losses require an explicit upstream")
        upstream = np.array(1., dtype=dtype)
    ops.require_finite(upstream, "upstream")
    if upstream.shape != shape or upstream.dtype != dtype:
        raise ValueError("Loss upstream shape/dtype mismatch")
    loss = losses if reduction == "none" else losses.sum() if reduction == "sum" else losses.mean()
    scale = upstream.astype(np.float64) / (losses.size if reduction == "mean" else 1)
    while scale.ndim < derivative.ndim:
        scale = scale[..., None]
    return ops.result(loss, dtype, finite=True), ops.result(derivative * scale, dtype, finite=True)


def mse(prediction: np.ndarray, target: np.ndarray, *, reduction="mean", upstream=None):
    ops.array(prediction, ndim=2); ops.require_finite(prediction)
    ops.array(target, ndim=2); ops.require_finite(target, "target")
    if prediction.shape != target.shape or prediction.dtype != target.dtype or prediction.size == 0:
        raise ValueError("MSE needs equal, nonempty shapes and dtypes")
    with np.errstate(over="ignore", invalid="ignore"):
        error = prediction.astype(np.float64) - target.astype(np.float64)
        squares = error ** 2
    if not np.isfinite(squares).all():
        raise FloatingPointError("MSE work overflow")
    return _reduce(squares, 2 * error, prediction.dtype, reduction, upstream)


def cross_entropy(logits: np.ndarray, labels: np.ndarray, *, reduction="mean", upstream=None):
    ops.array(logits, ndim=2); ops.require_finite(logits, "logits")
    if logits.size == 0:
        raise ValueError("Cross entropy needs nonempty rows and classes")
    if type(labels) is not np.ndarray or labels.dtype != np.dtype('int64') or labels.shape != (logits.shape[0],):
        raise TypeError("Labels must be native int64 with one label per logit row")
    if (labels < 0).any() or (labels >= logits.shape[1]).any():
        raise ValueError("Label out of range")
    work = logits.astype(np.float64)
    with np.errstate(over="ignore", under="ignore"):
        shifted = work - work.max(-1, keepdims=True)
        e = np.exp(shifted)
    denominator = e.sum(-1, keepdims=True)
    losses = np.log(denominator[:, 0]) - shifted[np.arange(len(labels)), labels]
    gradient = e / denominator
    gradient[np.arange(len(labels)), labels] -= 1
    return _reduce(losses, gradient, logits.dtype, reduction, upstream)


def token_loss(logits: np.ndarray, labels: np.ndarray, mask: np.ndarray):
    """(B,T,V), (B,T), bool(B,T) -> mean NLL and (B,T,V) derivative.

    Padded rows are completely omitted from the loss, not divided into the mean.
    Invalid labels are rejected even at masked positions (use a valid PAD ID).
    """
    ops.array(logits, ndim=3); ops.require_finite(logits, "logits")
    if type(labels) is not np.ndarray or labels.dtype != np.dtype('int64') or labels.shape != logits.shape[:2]:
        raise TypeError("Token targets must be native int64 with shape (B,T)")
    if type(mask) is not np.ndarray or mask.dtype != np.dtype('bool') or mask.shape != labels.shape:
        raise TypeError("Token mask must be boolean with shape (B,T)")
    if not mask.any() or (labels < 0).any() or (labels >= logits.shape[-1]).any():
        raise ValueError("No valid targets or target ID out of vocabulary")
    loss, selected = cross_entropy(logits[mask], labels[mask])
    gradient = np.zeros_like(logits)
    gradient[mask] = selected
    return loss, gradient
