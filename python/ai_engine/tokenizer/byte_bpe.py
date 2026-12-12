"""Deterministic, bounded byte-pair encoding trained only on declared TRAIN text.

Raw byte coverage is unconditional for valid Unicode. No Unicode normalization,
regex pretokenization, whitespace changes, copied vocabulary, or stochastic merges.
Training/encoding are intentionally simple O(merges * input bytes) algorithms for
small local pilots, NOT corpus-scale implementations.
"""
from __future__ import annotations
from collections import Counter
from collections.abc import Iterable
from copy import deepcopy
import hashlib
from pathlib import Path
import re
from ai_engine.storage.jsonio import dumps, loads, write_json


SPECIAL = {"pad":0, "bos":1, "eos":2, "system":3, "user":4, "assistant":5, "eot":6}
BYTE_OFFSET = len(SPECIAL)
BASE_VOCAB = BYTE_OFFSET + 256
MAX_VOCAB = 8192
MAX_PIECE_BYTES = 1024


def _replace(sequence: list[int], pair: tuple[int,int], token: int) -> list[int]:
    output = []
    index = 0
    while index < len(sequence):
        if index+1 < len(sequence) and (sequence[index],sequence[index+1]) == pair:
            output.append(token); index += 2
        else:
            output.append(sequence[index]); index += 1
    return output


def _raw(text: str) -> list[int]:
    if not isinstance(text,str):
        raise TypeError('Tokenizer input must be text')
    # Strict encoding rejects isolated surrogates instead of silently replacing them.
    return [BYTE_OFFSET+b for b in text.encode('utf-8',errors='strict')]


class ByteBPETokenizer:
    def __init__(self, merges: Iterable[tuple[int,int]] = (), *, provenance=None):
        pairs = tuple(tuple(pair) for pair in merges)
        if BASE_VOCAB+len(pairs) > MAX_VOCAB or len(set(pairs)) != len(pairs):
            raise ValueError('Too many or repeated merge pairs')
        pieces = [b'']*BYTE_OFFSET + [bytes([i]) for i in range(256)]
        for index,pair in enumerate(pairs):
            if len(pair)!=2 or any(type(i) is not int or not BYTE_OFFSET <= i < BASE_VOCAB+index for i in pair):
                raise ValueError('Merge must reference earlier, non-special IDs')
            piece=pieces[pair[0]]+pieces[pair[1]]
            if len(piece)>MAX_PIECE_BYTES:
                raise ValueError('Merge piece exceeds byte budget')
            pieces.append(piece)
        if pairs and (not isinstance(provenance,dict) or provenance.get('split')!='train' or not re.fullmatch('[0-9a-f]{64}',str(provenance.get('source_fingerprint','')))):
            raise ValueError('Learned merges require a TRAIN fingerprint')
        self._merges = pairs
        self._pieces = tuple(pieces)
        self._provenance = deepcopy(provenance) if provenance is not None else {"kind":"fixed_utf8_bytes_no_fit"}
        dumps(self._provenance)

    @property
    def merges(self) -> tuple[tuple[int,int],...]:
        return self._merges

    @property
    def vocab_size(self) -> int:
        return len(self._pieces)

    @property
    def special_ids(self) -> dict[str,int]:
        return SPECIAL.copy()

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(dumps(self.to_dict()).encode()).hexdigest()

    @classmethod
    def fit(cls, texts: Iterable[str], *, vocab_size: int, split: str, source_fingerprint: str, max_training_bytes: int = 1_000_000):
        if split != 'train':
            raise ValueError('Tokenizer may only be fitted on TRAIN text')
        if type(vocab_size) is not int or not BASE_VOCAB <= vocab_size <= MAX_VOCAB:
            raise ValueError('Requested vocabulary is outside bounded pilot range')
        if not re.fullmatch('[0-9a-f]{64}',source_fingerprint):
            raise ValueError('A SHA-256 input manifest fingerprint is required')
        if type(max_training_bytes) is not int or max_training_bytes <= 0:
            raise ValueError('Training-byte budget must be positive')
        sequences=[]; total=0
        for unit_index,text in enumerate(texts):
            ids=_raw(text); total+=len(ids)
            if total>max_training_bytes or unit_index>=10000:
                raise ValueError('Tokenizer training input exceeds pilot budget')
            if ids: sequences.append(ids)
        if not sequences:
            raise ValueError('Cannot train on empty text')
        merges=[];lengths=[0]*BYTE_OFFSET+[1]*256
        for token in range(BASE_VOCAB,vocab_size):
            counts=Counter(pair for sequence in sequences for pair in zip(sequence,sequence[1:]) if lengths[pair[0]]+lengths[pair[1]] <= MAX_PIECE_BYTES)
            if not counts: break
            # Stable, explicit tie-break: frequency descending, token-ID pair ascending.
            pair,count=min(counts.items(),key=lambda item:(-item[1],item[0]))
            if count<2: break
            merges.append(pair);lengths.append(lengths[pair[0]]+lengths[pair[1]])
            sequences=[_replace(seq,pair,token) for seq in sequences]
        provenance={"kind":"own_byte_bpe","split":"train","source_fingerprint":source_fingerprint,
                    "training_utf8_bytes":total,"nonempty_text_units":len(sequences),"requested_vocab_size":vocab_size,
                    "tie_break":"frequency_desc_token_ids_asc","minimum_pair_count":2}
        return cls(merges,provenance=provenance)

    def encode(self, text: str) -> list[int]:
        sequence=_raw(text)
        for token,pair in enumerate(self.merges,BASE_VOCAB):
            sequence=_replace(sequence,pair,token)
        return sequence

    def decode_bytes(self, ids: Iterable[int], *, skip_special: bool = False) -> bytes:
        pieces=[]
        for token in ids:
            if type(token) is not int or not 0 <= token < self.vocab_size:
                raise ValueError('Invalid token ID')
            if token<BYTE_OFFSET:
                if not skip_special:
                    raise ValueError('Structural token in plain-text decoding')
            else:
                pieces.append(self._pieces[token])
        return b''.join(pieces)

    def decode(self, ids: Iterable[int], *, skip_special: bool = False, errors: str = 'strict') -> str:
        if errors not in {'strict','replace'}:
            raise ValueError('Only strict or explicit replacement decoding is supported')
        return self.decode_bytes(ids,skip_special=skip_special).decode('utf-8',errors=errors)

    def encode_messages(self, messages: list[dict[str,str]]) -> list[int]:
        """Inject role markers structurally; marker-looking text is always literal."""
        if not isinstance(messages,list) or not messages:
            raise ValueError('A nonempty message list is required')
        sequence=[SPECIAL['bos']]
        roles=[]
        for message in messages:
            if not isinstance(message,dict) or set(message)!={'role','content'} or message['role'] not in {'system','user','assistant'}:
                raise ValueError('Invalid message format')
            roles.append(message['role'])
            sequence.extend([SPECIAL[message['role']],*self.encode(message['content']),SPECIAL['eot']])
        conversation=roles[1:] if roles[0]=='system' else roles
        if not conversation or conversation != ['user' if i%2==0 else 'assistant' for i in range(len(conversation))] or len(conversation)%2:
            raise ValueError('Expected a complete alternating user/assistant conversation')
        return sequence+[SPECIAL['eos']]

    def to_dict(self) -> dict:
        return {"schema_version":1,"algorithm":"cubebolx-byte-bpe","encoding":"utf-8","normalization":"none",
                "special_tokens":SPECIAL.copy(),"merges":[list(pair) for pair in self.merges],"provenance":deepcopy(self._provenance)}

    @classmethod
    def from_dict(cls,state):
        keys={'schema_version','algorithm','encoding','normalization','special_tokens','merges','provenance'}
        if not isinstance(state,dict) or set(state)!=keys or type(state['schema_version']) is not int or state['schema_version']!=1:
            raise ValueError('Invalid tokenizer schema')
        if state['algorithm']!='cubebolx-byte-bpe' or state['encoding']!='utf-8' or state['normalization']!='none' or state['special_tokens']!=SPECIAL:
            raise ValueError('Incompatible tokenizer contract')
        if not isinstance(state['special_tokens'],dict) or any(type(v) is not int for v in state['special_tokens'].values()):
            raise ValueError('Special-token IDs must be integers, not booleans')
        if not isinstance(state['merges'],list) or not isinstance(state['provenance'],dict):
            raise ValueError('Invalid tokenizer state')
        return cls(state['merges'],provenance=state['provenance'])

    def save(self,path: Path) -> None:
        write_json(path,self.to_dict())

    @classmethod
    def load(cls,path: Path):
        if Path(path).stat().st_size>4_000_000:
            raise ValueError('Tokenizer file exceeds metadata budget')
        return cls.from_dict(loads(Path(path).read_text(encoding='utf-8')))
