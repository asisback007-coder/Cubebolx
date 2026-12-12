"""Nucleus filtering of an already normalized, permitted-token distribution."""
from __future__ import annotations
import math
import numpy as np
from ai_engine.math.ops import require_finite


def validate_top_p(top_p: float | None) -> None:
    if top_p is not None and (isinstance(top_p, bool) or not isinstance(top_p, (int, float))
                              or not math.isfinite(top_p) or not 0 < top_p <= 1):
        raise ValueError('top_p must be in (0, 1] or None')


def nucleus_candidates(choices: np.ndarray, probabilities: np.ndarray,
                       top_p: float) -> tuple[np.ndarray, np.ndarray]:
    """Smallest descending-probability prefix with mass >= p, then renormalize.

    Includes the token crossing the threshold, always keeps at least one token,
    breaks ties by ascending ID, and never modifies the caller's arrays. p=1
    preserves ordering/probabilities exactly for legacy seeded sampling parity.
    """
    validate_top_p(top_p)
    if top_p is None:
        raise ValueError('A concrete nucleus threshold is required')
    if type(choices) is not np.ndarray or choices.dtype != np.dtype('int64') or choices.ndim != 1 or not choices.size:
        raise ValueError('Choices must be nonempty native int64 IDs')
    if (choices < 0).any() or len(set(map(int, choices))) != choices.size:
        raise ValueError('Candidate IDs must be nonnegative and unique')
    require_finite(probabilities, 'sampling probabilities')
    if probabilities.shape != choices.shape or (probabilities < 0).any():
        raise ValueError('Probability shape/domain mismatch')
    tolerance = 1e-6 if probabilities.dtype == np.dtype('float32') else 1e-12
    if abs(float(probabilities.sum(dtype=np.float64)) - 1.) > tolerance:
        raise ValueError('Sampling probabilities must sum to one')
    if top_p == 1:
        return choices.copy(), probabilities.copy()
    order = np.lexsort((choices, -probabilities))
    cumulative = np.cumsum(probabilities[order], dtype=np.float64)
    count = min(len(order), int(np.searchsorted(cumulative, top_p, side='left')) + 1)
    kept = order[:count]
    weights = probabilities[kept].astype(np.float64)
    weights /= weights.sum()
    return choices[kept].copy(), weights
