"""Explicit single or token-weighted accumulated update; no hidden training loop."""
from __future__ import annotations
import math
import numpy as np
from ai_engine.data.batches import Batch
from .losses import token_loss
from .optimizers import Optimizer, global_norm
from .schedules import LearningRateSchedule


class Trainer:
    def __init__(self, model, optimizer: Optimizer, *, clip_norm: float = 1.,
                 schedule: LearningRateSchedule | None = None):
        if tuple(optimizer.parameters) != model.named_parameters():
            raise ValueError("Optimizer must own this model's exact parameter objects")
        if isinstance(clip_norm, bool) or not isinstance(clip_norm, (int, float)) or not math.isfinite(clip_norm) or clip_norm <= 0:
            raise ValueError('Positive finite clipping norm required')
        self.model = model
        self.optimizer = optimizer
        self.clip_norm = float(clip_norm)
        if schedule is not None and (not isinstance(schedule, LearningRateSchedule) or schedule.base_lr != optimizer.lr):
            raise ValueError('Schedule must match the optimizer base learning rate')
        self.schedule = schedule

    def step(self, batch: Batch):
        return self.step_batches((batch,))

    def step_batches(self, batches):
        """One optimizer update over all supplied microbatches.

        For n_j valid targets in microbatch j and N=sum(n_j), backward receives
        (n_j/N)*gradient_of_mean_loss_j. This equals a valid-token mean across the
        entire update, NOT an unweighted average of unequal microbatch means.
        Each forward/backward frees its cache before the next; clipping is once,
        after accumulation. Invalid later batches invalidate all partial gradients.
        """
        batches = tuple(batches)
        if not batches or not all(isinstance(b, Batch) for b in batches):
            raise ValueError('Need nonempty Batch microbatches')
        if any(type(b.mask) is not np.ndarray or b.mask.dtype != np.dtype('bool') or b.mask.ndim != 2 or not b.mask.any() for b in batches):
            raise ValueError('Each microbatch requires a boolean mask with intended targets')
        counts = [int(b.mask.sum()) for b in batches]
        total_targets = sum(counts)
        rate = self.optimizer.lr if self.schedule is None else self.schedule.rate(self.optimizer.step_count)
        self.model.zero_grad()
        try:
            weighted_loss = 0.
            for batch, count in zip(batches, counts):
                logits = self.model.forward(batch.inputs, training=True)
                loss, gradient = token_loss(logits, batch.targets, batch.mask)
                self.model.backward(gradient * (count / total_targets))
                weighted_loss += float(loss) * count / total_targets
            norm = global_norm(p._grad for _, p in self.model.named_parameters())
            per_parameter = {name: global_norm([p._grad]) for name, p in self.model.named_parameters()}
            zeros = sum(np.count_nonzero(p._grad == 0) for _, p in self.model.named_parameters())
            total = sum(p._grad.size for _, p in self.model.named_parameters())
            clipped = self.optimizer.clip_grad_norm(self.clip_norm)
            update = self.optimizer.step(learning_rate=rate)
            alerts = []
            if norm == 0:
                alerts.append('zero_global_gradient')
            elif norm < 1e-10:
                alerts.append('very_small_global_gradient')
            if norm > 100 * self.clip_norm:
                alerts.append('large_gradient_before_clip')
            if update['parameter_delta_l2'] == 0:
                alerts.append('zero_parameter_update')
            return {'loss': weighted_loss, 'valid_target_tokens': total_targets,
                    'microbatches': len(batches), 'learning_rate': rate, 'zero_gradient_fraction': zeros / total,
                    'parameter_gradient_norms': per_parameter, 'alerts': alerts, **clipped, **update}
        except Exception:
            self.model._fail()
            raise
