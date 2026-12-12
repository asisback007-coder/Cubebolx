"""Tiny decoder-only language model: all forward/backward logic is Python/NumPy.

Learned absolute positions, pre-LayerNorm, causal multi-head attention, ReLU MLP,
residual additions and an untied logit head. No dropout, autograd, external weights,
KV cache, positional extrapolation or claim of production capability.
"""
from __future__ import annotations
from dataclasses import asdict,dataclass
import numpy as np
from ai_engine.math import ops
from .base import Module,positive_int
from .layers import Dense,ReLU
from .embedding import Embedding,token_ids
from .normalization import LayerNorm
from .attention import CausalSelfAttention


@dataclass(frozen=True)
class LMConfig:
    vocab_size: int
    context_length: int=32
    width: int=32
    heads: int=4
    layers: int=1
    ff_multiplier: int=2
    dtype: str='float32'
    seed: int=1234

    def __post_init__(self):
        for name in ['vocab_size','context_length','width','heads','layers','ff_multiplier']:
            positive_int(getattr(self,name),name)
        if self.width%self.heads:raise ValueError('width must be divisible by heads')
        if self.dtype not in {'float32','float64'}:raise ValueError('Unsupported model dtype')
        if type(self.seed) is not int or not 0<=self.seed<2**63:raise ValueError('Invalid initialization seed')

    def to_dict(self):
        return asdict(self)

    @property
    def parameter_count(self):
        d=self.width;f=d*self.ff_multiplier;v=self.vocab_size
        return 2*v*d+self.context_length*d+self.layers*(4*d*d+2*d*f+9*d+f)+2*d+v


class TransformerBlock(Module):
    def __init__(self,config: LMConfig,rng: np.random.Generator):
        super().__init__(config.dtype);self.width=config.width
        self.norm1=self.register_module('norm1',LayerNorm(config.width,dtype=config.dtype))
        self.attention=self.register_module('attention',CausalSelfAttention(config.width,config.heads,rng,dtype=config.dtype))
        self.norm2=self.register_module('norm2',LayerNorm(config.width,dtype=config.dtype))
        self.fc1=self.register_module('fc1',Dense(config.width,config.width*config.ff_multiplier,rng,dtype=config.dtype,initializer='he'))
        self.activation=self.register_module('activation',ReLU(config.dtype))
        self.fc2=self.register_module('fc2',Dense(config.width*config.ff_multiplier,config.width,rng,dtype=config.dtype))

    def _validate_input(self,x):
        super()._validate_input(x)
        if x.ndim!=3 or x.shape[-1]!=self.width:raise ValueError('Block expects (B,T,width)')

    def _forward(self,x,training):
        b,t,d=x.shape
        a=self.attention.forward(self.norm1.forward(x,training=training),training=training)
        residual=ops.add(x,a)
        normalized=self.norm2.forward(residual,training=training)
        hidden=self.activation.forward(self.fc1.forward(normalized.reshape(b*t,d),training=training),training=training)
        y=residual+self.fc2.forward(hidden,training=training).reshape(b,t,d)
        return y,(b,t,d) if training else None

    def _backward(self,g):
        b,t,d=self._cache
        df=self.fc1.backward(self.activation.backward(self.fc2.backward(g.reshape(b*t,d)))).reshape(b,t,d)
        residual=g+self.norm2.backward(df)
        return residual+self.norm1.backward(self.attention.backward(residual))


class TransformerLM(Module):
    def __init__(self,config: LMConfig):
        if not isinstance(config,LMConfig):raise TypeError('LMConfig required')
        super().__init__(config.dtype);self.config=config
        rng=np.random.default_rng(config.seed)
        self.embedding=self.register_module('embedding',Embedding(config.vocab_size,config.width,rng,dtype=config.dtype))
        self.position=self.register_parameter('position',(rng.standard_normal((config.context_length,config.width))*.02).astype(self.dtype))
        self.blocks=[]
        for i in range(config.layers):
            self.blocks.append(self.register_module(f'blocks.{i}',TransformerBlock(config,rng)))
        self.final_norm=self.register_module('final_norm',LayerNorm(config.width,dtype=config.dtype))
        self.head=self.register_module('head',Dense(config.width,config.vocab_size,rng,dtype=config.dtype))
        if sum(p._value.size for _,p in self.named_parameters())!=config.parameter_count:
            raise RuntimeError('Model parameter count does not match configuration')

    def _validate_input(self,x):
        token_ids(x,self.config.vocab_size)
        if x.shape[1]>self.config.context_length:raise ValueError('Input exceeds learned context length')

    def _forward(self,x,training):
        b,t=x.shape;d=self.config.width
        hidden=self.embedding.forward(x,training=training)+self.position._value[None,:t,:]
        for block in self.blocks:
            hidden=block.forward(hidden,training=training)
        normalized=self.final_norm.forward(hidden,training=training)
        logits=self.head.forward(normalized.reshape(b*t,d),training=training).reshape(b,t,self.config.vocab_size)
        return logits,(b,t,d) if training else None

    def _backward(self,g):
        b,t,d=self._cache
        hidden=self.final_norm.backward(self.head.backward(g.reshape(b*t,self.config.vocab_size)).reshape(b,t,d))
        for block in reversed(self.blocks):hidden=block.backward(hidden)
        position=np.zeros_like(self.position._value);position[:t]=hidden.sum(axis=0)
        self.position.accumulate_grad(position)
        self.embedding.backward(hidden)
        return None  # IDs are discrete; parameter gradients are available.

    def state_dict(self):
        return {name:p.value for name,p in self.named_parameters()}

    def validate_state(self,state):
        params=dict(self.named_parameters())
        if not isinstance(state,dict) or set(state)!=set(params):raise ValueError('Model parameter names differ')
        if any(m.state!='idle' for m in self.modules()):raise ValueError('Model must be idle for state restoration')
        copies={}
        for name,p in params.items():
            p.validate_value(state[name]);copies[name]=state[name].copy()
        return copies

    def load_state_dict(self,state):
        clean=self.validate_state(state)
        for name,p in self.named_parameters():p.assign(clean[name]);p.zero_grad()
