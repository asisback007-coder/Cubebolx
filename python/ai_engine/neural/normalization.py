"""Per-token LayerNorm with explicit affine and input derivatives."""
from __future__ import annotations
import math
import numpy as np
from ai_engine.math import ops
from .base import Module,positive_int


class LayerNorm(Module):
    def __init__(self,width: int,*,dtype=np.float64,eps: float=1e-5):
        super().__init__(dtype);self.width=positive_int(width,'width')
        if isinstance(eps,bool) or not isinstance(eps,(float,int)) or not math.isfinite(eps) or eps<=0:
            raise ValueError('LayerNorm epsilon must be positive and finite')
        self.eps=float(eps)
        self.scale=self.register_parameter('scale',np.ones(width,self.dtype))
        self.bias=self.register_parameter('bias',np.zeros(width,self.dtype))

    def _validate_input(self,x):
        super()._validate_input(x)
        if x.shape[-1]!=self.width:
            raise ValueError('LayerNorm last dimension mismatch')

    def _forward(self,x,training):
        work=x.astype(np.float64)
        centered=work-work.mean(axis=-1,keepdims=True)
        variance=(centered*centered).mean(axis=-1,keepdims=True)
        if not np.isfinite(variance).all():
            raise FloatingPointError('LayerNorm variance overflow')
        inv=1/np.sqrt(variance+self.eps)
        normalized=centered*inv
        if not np.isfinite(normalized).all() or not np.isfinite(inv).all():
            raise FloatingPointError('LayerNorm working arithmetic overflow')
        y=normalized*self.scale._value+self.bias._value
        return y,(normalized,inv) if training else None

    def _backward(self,g):
        normalized,inv=self._cache
        work=g.astype(np.float64)
        axes=tuple(range(g.ndim-1))
        dscale=(work*normalized).sum(axis=axes)
        dbias=work.sum(axis=axes)
        dn=work*self.scale._value
        dx=inv*(dn-dn.mean(axis=-1,keepdims=True)-normalized*(dn*normalized).mean(axis=-1,keepdims=True))
        dx=ops.result(dx,self.dtype,finite=True)
        ds=ops.result(dscale,self.dtype,finite=True);db=ops.result(dbias,self.dtype,finite=True)
        self.scale.accumulate_grad(ds);self.bias.accumulate_grad(db)
        return dx
