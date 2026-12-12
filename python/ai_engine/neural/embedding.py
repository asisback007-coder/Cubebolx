"""Dense token lookup; repeated token indices accumulate with np.add.at."""
from __future__ import annotations
import numpy as np
from .base import Module,positive_int


def token_ids(x: np.ndarray, vocab: int) -> None:
    if type(x) is not np.ndarray or x.dtype!=np.dtype('int64') or x.ndim!=2:
        raise TypeError('Token IDs must be native int64 with shape (B,T)')
    if x.size==0 or (x<0).any() or (x>=vocab).any():
        raise ValueError('Token IDs must be nonempty and in vocabulary')


class Embedding(Module):
    def __init__(self,vocab: int,width: int,rng: np.random.Generator,*,dtype=np.float64):
        super().__init__(dtype)
        self.vocab=positive_int(vocab,'vocab');self.width=positive_int(width,'width')
        if not isinstance(rng,np.random.Generator):raise TypeError('Owned Generator required')
        self.weight=self.register_parameter('weight',(rng.standard_normal((vocab,width))*.02).astype(self.dtype))

    def _validate_input(self,x):
        token_ids(x,self.vocab)

    def _forward(self,x,training):
        return self.weight._value[x],x.copy() if training else None

    def _backward(self,g):
        delta=np.zeros_like(self.weight._value)
        np.add.at(delta,self._cache,g)
        self.weight.accumulate_grad(delta)
        return None  # Discrete IDs have no continuous input gradient.
