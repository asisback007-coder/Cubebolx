"""Pure, completed-step-indexed schedules; no hidden resume cursor/state."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class LearningRateSchedule:
    base_lr: float
    total_steps: int
    kind: str = 'constant'
    warmup_steps: int = 0
    min_ratio: float = 1.

    def __post_init__(self):
        if self.kind not in ('constant', 'warmup_cosine'):
            raise ValueError('Unknown learning-rate schedule')
        for value, name in [(self.base_lr, 'base_lr'), (self.min_ratio, 'min_ratio')]:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if self.min_ratio > 1:
            raise ValueError('Minimum learning-rate ratio must not exceed one')
        if type(self.total_steps) is not int or self.total_steps < 1:
            raise ValueError('Positive total_steps required')
        if type(self.warmup_steps) is not int or not 0 <= self.warmup_steps < self.total_steps:
            raise ValueError('warmup_steps must be within the update budget')
        if self.kind == 'constant' and (self.warmup_steps != 0 or self.min_ratio != 1):
            raise ValueError('Constant schedule has no warmup or decay')

    def rate(self, completed_steps: int) -> float:
        """Rate for the NEXT update; optimizer.step_count is the only cursor.

        Warmup update indices 0..W-1 use base*(index+1)/W. Cosine begins at
        base at index W and ends at base*min_ratio at index N-1. A one-step
        no-warmup schedule uses base; no meaningful decay interval exists.
        """
        if type(completed_steps) is not int or not 0 <= completed_steps < self.total_steps:
            raise ValueError('Schedule step is outside the declared update budget')
        if self.kind == 'constant':
            return float(self.base_lr)
        if completed_steps < self.warmup_steps:
            return float(self.base_lr * (completed_steps + 1) / self.warmup_steps)
        progress = (completed_steps - self.warmup_steps) / max(1, self.total_steps - 1 - self.warmup_steps)
        return float(self.base_lr * (self.min_ratio + (1 - self.min_ratio) * .5 * (1 + math.cos(math.pi * progress))))

    def to_dict(self):
        return asdict(self)
