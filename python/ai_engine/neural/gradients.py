"""Small finite-difference diagnostics, never the production backward method."""
from __future__ import annotations
from collections.abc import Callable
import numpy as np
from ai_engine.math.ops import require_finite


def central_difference(function: Callable[[np.ndarray], float], x: np.ndarray, step: float = 1e-6) -> np.ndarray:
    require_finite(x)
    if x.dtype != np.float64 or not np.isfinite(step) or step <= 0:
        raise ValueError("Use float64 and a positive finite difference step")
    gradient = np.empty_like(x)
    for index in np.ndindex(x.shape):
        h = step * max(1., abs(float(x[index])))
        plus, minus = x.copy(), x.copy()
        plus[index] += h; minus[index] -= h
        a, b = float(function(plus)), float(function(minus))
        if not np.isfinite([a,b]).all():
            raise FloatingPointError("Nonfinite finite-difference probe")
        gradient[index] = (a - b) / (2*h)
    return gradient


def gradient_errors(analytic: np.ndarray, numeric: np.ndarray) -> dict[str, float]:
    require_finite(analytic); require_finite(numeric)
    if analytic.shape != numeric.shape or not analytic.size:
        raise ValueError("Gradient comparison needs identical nonempty shapes")
    absolute = np.abs(analytic - numeric)
    normalized = absolute / np.maximum(1, np.maximum(np.abs(analytic), np.abs(numeric)))
    return {"max_absolute": float(absolute.max()), "max_normalized": float(normalized.max())}
