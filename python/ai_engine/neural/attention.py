"""Causal scaled dot-product multi-head attention, manual backward.

Sequence matmuls are explicit internal NumPy operations; the public numerical
matmul contract remains rank-2. Only right-padded batches are supported. Padding
queries are ignored by the loss; a real query cannot see future/right-pad keys.
"""
from __future__ import annotations
import numpy as np
from ai_engine.math import ops
from .base import Module,positive_int
from .layers import Dense


def causal_probabilities(scores: np.ndarray) -> np.ndarray:
    ops.require_finite(scores,'attention scores')
    if scores.ndim!=4 or scores.shape[-1]!=scores.shape[-2] or scores.size==0:
        raise ValueError('Attention scores must be nonempty (B,H,T,T)')
    t=scores.shape[-1];allowed=np.tri(t,dtype=bool)
    work=np.where(allowed,scores.astype(np.float64),-np.inf)
    with np.errstate(over='ignore',under='ignore'):
        exponent=np.exp(work-work.max(-1,keepdims=True))
    return ops.result(exponent/exponent.sum(-1,keepdims=True),scores.dtype,finite=True)


class CausalSelfAttention(Module):
    def __init__(self,width: int,heads: int,rng: np.random.Generator,*,dtype=np.float64):
        super().__init__(dtype)
        self.width=positive_int(width,'width');self.heads=positive_int(heads,'heads')
        if width%heads:raise ValueError('width must be divisible by heads')
        self.head_width=width//heads
        # An np.float64 scalar would promote float32 arrays under NumPy 2.x.
        self.scale=self.dtype.type(1/np.sqrt(self.head_width))
        self.qkv=self.register_module('qkv',Dense(width,3*width,rng,dtype=dtype))
        self.projection=self.register_module('projection',Dense(width,width,rng,dtype=dtype))

    def _validate_input(self,x):
        super()._validate_input(x)
        if x.ndim!=3 or x.shape[-1]!=self.width:
            raise ValueError('Attention expects (B,T,width)')

    def _forward(self,x,training):
        b,t,d=x.shape
        joined=self.qkv.forward(x.reshape(b*t,d),training=training).reshape(b,t,3*d)
        q,k,v=(a.reshape(b,t,self.heads,self.head_width).transpose(0,2,1,3) for a in np.split(joined,3,axis=-1))
        scores=(q@k.swapaxes(-1,-2))*self.scale
        p=causal_probabilities(scores)
        combined=(p@v).transpose(0,2,1,3).reshape(b*t,d)
        y=self.projection.forward(combined,training=training).reshape(b,t,d)
        return y,(q,k,v,p) if training else None

    def _backward(self,g):
        q,k,v,p=self._cache;b,t,d=g.shape
        dc=self.projection.backward(g.reshape(b*t,d)).reshape(b,t,self.heads,self.head_width).transpose(0,2,1,3)
        dv=p.swapaxes(-1,-2)@dc
        dp=dc@v.swapaxes(-1,-2)
        ds=p*(dp-(dp*p).sum(axis=-1,keepdims=True))
        dq=(ds@k)*self.scale;dk=(ds.swapaxes(-1,-2)@q)*self.scale
        joined=np.concatenate([a.transpose(0,2,1,3).reshape(b,t,d) for a in [dq,dk,dv]],axis=-1)
        return self.qkv.backward(ops.result(joined.reshape(b*t,3*d),self.dtype,finite=True)).reshape(b,t,d)
