"""Dense SGD/Adam with validated, failure-atomic proposed updates.

No weight tying, sparse state or mixed precision. Adam is classical Adam (not
AdamW): no hidden weight decay. Checkpoints restore copies, never pickle objects.
"""
from __future__ import annotations
from collections.abc import Iterable
import math
import numpy as np
from ai_engine.neural.base import Parameter, StateError
from ai_engine.math import ops


def global_norm(arrays: Iterable[np.ndarray]) -> float:
    arrays = tuple(arrays)
    if not all(np.isfinite(a).all() for a in arrays):
        raise FloatingPointError("Nonfinite value in norm inputs")
    maximum = max((float(np.max(np.abs(a))) for a in arrays if a.size), default=0.)
    if maximum == 0:
        return 0.
    value = maximum * math.sqrt(sum(float(np.sum((a.astype(np.float64) / maximum) ** 2)) for a in arrays))
    if not math.isfinite(value):
        raise FloatingPointError("Global norm is not representable")
    return value


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


class Optimizer:
    def __init__(self, named_parameters, lr: float):
        self.parameters = tuple(named_parameters)
        if not self.parameters or len({n for n,p in self.parameters}) != len(self.parameters) or len({id(p) for n,p in self.parameters}) != len(self.parameters):
            raise ValueError("Optimizer needs unique named parameters")
        if not all(isinstance(n,str) and n and isinstance(p,Parameter) for n,p in self.parameters):
            raise TypeError("Invalid named parameters")
        self.lr = _positive(lr,"learning rate")
        self.step_count = 0

    def _ready(self):
        for _, p in self.parameters:
            if p._locks or not p._grad_valid:
                raise StateError("Optimizer requires completed fresh gradients and no pending forward")
            if not np.isfinite(p._grad).all():
                raise FloatingPointError("Optimizer received nonfinite gradient")

    def clip_grad_norm(self, maximum: float) -> dict[str, float]:
        maximum = _positive(maximum,"clip norm")
        self._ready()
        norm = global_norm(p._grad for _,p in self.parameters)
        factor = min(1., maximum/norm) if norm else 1.
        for _,p in self.parameters:
            p._grad *= factor
        return {"gradient_norm_before_clip":norm,"gradient_norm_after_clip":global_norm(p._grad for _,p in self.parameters),"clip_factor":factor}

    def config(self):
        return {"kind":type(self).__name__,"lr":self.lr}

    def state_dict(self):
        return {"config":self.config(),"step_count":self.step_count,"arrays":{}}

    def validate_state(self, state):
        if set(state) != {"config","step_count","arrays"} or state['config'] != self.config() or type(state['step_count']) is not int or state['step_count'] < 0:
            raise ValueError("Optimizer state/config mismatch")
        if any(p._locks for _,p in self.parameters):
            raise StateError("Cannot restore optimizer with pending forward")
        expected = self.state_dict()['arrays']
        if set(state['arrays']) != set(expected):
            raise ValueError("Optimizer array names differ")
        clean = {}
        for name, template in expected.items():
            a = state['arrays'][name]
            ops.require_finite(a, "optimizer state")
            if a.shape != template.shape or a.dtype != template.dtype:
                raise ValueError("Optimizer state shape/dtype mismatch")
            if name.startswith('v/') and (a < 0).any():
                raise ValueError("Adam second moments cannot be negative")
            clean[name] = a.copy()
        return {"config":self.config(),"step_count":state['step_count'],"arrays":clean}

    def load_state_dict(self, state):
        clean = self.validate_state(state)
        self.step_count = clean['step_count']
        self._restore_arrays(clean['arrays'])

    def _restore_arrays(self, arrays):
        if arrays:
            raise ValueError("Unexpected optimizer arrays")

    def _commit(self, candidates, new_arrays=None):
        # All proposed state has been checked and allocated before live mutation.
        for (_,p), value in zip(self.parameters,candidates):
            p.validate_value(value)
        delta = global_norm(value.astype(np.float64)-p._value.astype(np.float64) for (_,p),value in zip(self.parameters,candidates))
        for (_,p),value in zip(self.parameters,candidates):
            p.assign(value)
            p._grad_valid = False  # No accidental second update from stale gradients.
        if new_arrays is not None:
            self._restore_arrays(new_arrays)
        self.step_count += 1
        return {"step":self.step_count,"parameter_delta_l2":delta}


class SGD(Optimizer):
    def step(self, *, learning_rate: float | None = None):
        self._ready()
        rate = _positive(self.lr if learning_rate is None else learning_rate, 'effective learning rate')
        candidates=[]
        for _,p in self.parameters:
            with np.errstate(over='ignore',invalid='ignore'):
                candidate=p._value.astype(np.float64)-rate*p._grad.astype(np.float64)
            candidates.append(ops.result(candidate,p._value.dtype,finite=True))
        return self._commit(candidates)


class Adam(Optimizer):
    def __init__(self,named_parameters,lr=1e-3,*,beta1=.9,beta2=.999,eps=1e-8):
        super().__init__(named_parameters,lr)
        if any(isinstance(v,bool) or not isinstance(v,(float,int)) or not 0 <= v < 1 for v in [beta1,beta2]):
            raise ValueError("Adam betas must be in [0,1)")
        self.beta1=float(beta1);self.beta2=float(beta2);self.eps=_positive(eps,'epsilon')
        self.m={name:np.zeros_like(p._value) for name,p in self.parameters}
        self.v={name:np.zeros_like(p._value) for name,p in self.parameters}

    def config(self):
        return {**super().config(),"beta1":self.beta1,"beta2":self.beta2,"eps":self.eps}

    def state_dict(self):
        return {**super().state_dict(),"arrays":{**{'m/'+n:a.copy() for n,a in self.m.items()},**{'v/'+n:a.copy() for n,a in self.v.items()}}}

    def _restore_arrays(self,arrays):
        self.m={n:arrays['m/'+n] for n,_ in self.parameters}
        self.v={n:arrays['v/'+n] for n,_ in self.parameters}

    def step(self, *, learning_rate: float | None = None):
        self._ready(); t=self.step_count+1; candidates=[]; arrays={}
        rate = _positive(self.lr if learning_rate is None else learning_rate, 'effective learning rate')
        for n,p in self.parameters:
            g=p._grad.astype(np.float64)
            with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
                m=self.beta1*self.m[n]+(1-self.beta1)*g
                v=self.beta2*self.v[n]+(1-self.beta2)*(g*g)
                # State is stored in the model dtype; use that rounded state in update.
                arrays['m/'+n]=ops.result(m,p._value.dtype,finite=True)
                arrays['v/'+n]=ops.result(v,p._value.dtype,finite=True)
                mh=arrays['m/'+n].astype(np.float64)/(1-self.beta1**t)
                vh=arrays['v/'+n].astype(np.float64)/(1-self.beta2**t)
                value=p._value.astype(np.float64)-rate*mh/(np.sqrt(vh)+self.eps)
            candidates.append(ops.result(value,p._value.dtype,finite=True))
        return self._commit(candidates,arrays)
