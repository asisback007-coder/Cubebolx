"""Greedy or seeded temperature/top-k/top-p sampling; no KV cache.

Long prompts are explicitly left-cropped to the learned context, positions restart
at zero. This is a limitation, not persistent conversation memory. Byte-token
sequences may be invalid UTF-8; preserve raw IDs/bytes and report decoding errors.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from ai_engine.math.ops import softmax
from ai_engine.neural.transformer import TransformerLM
from .sampling import nucleus_candidates, validate_top_p


@dataclass(frozen=True)
class Generation:
    token_ids: tuple[int,...]
    new_ids: tuple[int,...]
    stop_reason: str
    context_truncations: int


def generate_ids(model: TransformerLM,prompt: list[int],*,max_new_tokens: int=64,temperature: float=0.,top_k: int | None=None,top_p: float | None=None,
                 rng: np.random.Generator | None=None,stop_ids: tuple[int,...]=(),forbidden_ids: tuple[int,...]=()) -> Generation:
    validate_top_p(top_p)
    v=model.config.vocab_size
    if not prompt or any(type(t) is not int or not 0<=t<v for t in prompt):raise ValueError('Invalid prompt token IDs')
    if type(max_new_tokens) is not int or not 0<=max_new_tokens<=512:raise ValueError('Generation limited to 512 new tokens')
    if isinstance(temperature,bool) or not isinstance(temperature,(float,int)) or not math.isfinite(temperature) or temperature<0:raise ValueError('Invalid temperature')
    if top_k is not None and (type(top_k) is not int or not 1<=top_k<=v):raise ValueError('Invalid top_k')
    if temperature>0 and not isinstance(rng,np.random.Generator):raise ValueError('Sampling requires an owned RNG')
    if any(type(i) is not int or not 0<=i<v for i in (*stop_ids,*forbidden_ids)):raise ValueError('Invalid stopping/forbidden ID')
    if set(stop_ids)&set(forbidden_ids):raise ValueError('Stopping IDs cannot also be forbidden')
    candidates=np.array([i for i in range(v) if i not in forbidden_ids],dtype=np.int64)
    if not candidates.size:raise ValueError('No permitted tokens')
    ids=list(prompt);new=[];truncations=0;reason='token_limit'
    for _ in range(max_new_tokens):
        truncations+=int(len(ids)>model.config.context_length)
        context=np.array([ids[-model.config.context_length:]],dtype=np.int64)
        logits=model.forward(context)[0,-1].astype(np.float64)
        choices=candidates
        if top_k is not None and top_k<len(choices):
            order=np.lexsort((choices,-logits[choices]))
            choices=choices[order[:top_k]]
        if temperature==0:
            # Stable lowest-ID tie-break in greedy mode, even after top-k sorting.
            maximum=logits[choices].max();token=int(np.min(choices[logits[choices]==maximum]))
        else:
            shifted=logits[choices]-logits[choices].max()
            with np.errstate(over='ignore',divide='ignore'):
                scaled=shifted/temperature
            if not np.isfinite(scaled).all():raise FloatingPointError('Sampling temperature creates nonfinite logits')
            probabilities=softmax(scaled)
            if top_p is not None:
                choices,probabilities=nucleus_candidates(choices,probabilities,top_p)
            token=int(rng.choice(choices,p=probabilities))
        ids.append(token);new.append(token)
        if token in stop_ids:
            reason='stop_token';break
    return Generation(tuple(ids),tuple(new),reason,truncations)
