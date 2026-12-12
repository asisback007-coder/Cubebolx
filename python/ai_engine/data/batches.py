"""Record-bounded next-token windows with explicit objective and padding masks.

Every intended target appears once in a full evaluation pass. Windows never cross
records; long records lose earlier-window context. All-token behavior is the
backwards-compatible default. Assistant mode removes only zero-supervision windows.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ai_engine.neural.base import positive_int
from ai_engine.tokenizer import ByteBPETokenizer
from .pilot import PilotRecord
from .objectives import frame_targets


@dataclass(frozen=True)
class Batch:
    inputs: np.ndarray
    targets: np.ndarray
    mask: np.ndarray
    window_indices: tuple[int, ...]


class WindowDataset:
    def __init__(self, records: tuple[PilotRecord, ...], tokenizer: ByteBPETokenizer,
                 context: int, *, objective: str = 'all'):
        positive_int(context, 'context')
        if not records or len({r.split for r in records}) != 1 or len({r.id for r in records}) != len(records):
            raise ValueError('Need unique records from exactly one split')
        self.records = tuple(records)
        self.context = context
        self.vocab_size = tokenizer.vocab_size
        self.split = records[0].split
        self.pad = tokenizer.special_ids['pad']
        self.objective = objective
        framed = tuple(frame_targets(tokenizer, r.messages(), objective) for r in records)
        self.sequences = tuple(item[0] for item in framed)
        self.target_masks = tuple(item[1] for item in framed)
        windows = []
        scored = []
        self.skipped_zero_target_windows = 0
        for record, seq in enumerate(self.sequences):
            for start in range(0, len(seq) - 1, context):
                count = min(context, len(seq) - 1 - start)
                targets = sum(self.target_masks[record][start + 1:start + count + 1])
                if not targets:
                    self.skipped_zero_target_windows += 1
                    continue
                windows.append((record, start, count))
                scored.append(targets)
        self.windows = tuple(windows)
        self.window_target_counts = tuple(scored)
        self.valid_targets = sum(scored)
        self.framed_targets = sum(len(seq) - 1 for seq in self.sequences)
        self.record_windows = tuple(tuple(i for i, (r, _, _) in enumerate(self.windows) if r == j)
                                    for j in range(len(self.records)))
        if not self.windows or any(not indices for indices in self.record_windows):
            raise ValueError('Every record must have intended target tokens')

    def __len__(self):
        return len(self.windows)

    def batch(self, indices) -> Batch:
        indices = tuple(indices)
        if not indices or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or not 0 <= i < len(self) for i in indices):
            raise ValueError('Invalid window indices')
        x = np.full((len(indices), self.context), self.pad, np.int64)
        y = x.copy()
        mask = np.zeros_like(x, dtype=bool)
        for i, index in enumerate(indices):
            record, start, count = self.windows[index]
            seq = self.sequences[record]
            x[i, :count] = seq[start:start + count]
            y[i, :count] = seq[start + 1:start + 1 + count]
            mask[i, :count] = self.target_masks[record][start + 1:start + 1 + count]
        return Batch(x, y, mask, tuple(map(int, indices)))

    def sample(self, rng: np.random.Generator, batch_size: int) -> Batch:
        if self.split != 'train':
            raise ValueError('Random training batches require train split')
        if not isinstance(rng, np.random.Generator):
            raise TypeError('Owned RNG required')
        positive_int(batch_size, 'batch_size')
        return self.batch(rng.integers(len(self), size=batch_size))

    def sequential_batches(self, batch_size: int):
        positive_int(batch_size, 'batch_size')
        for start in range(0, len(self), batch_size):
            yield self.batch(range(start, min(len(self), start + batch_size)))

    def batches_for_records(self, indices, *, windows_per_batch: int = 4):
        """All scored windows per selected record, preserving order and repeats.

        Lets experiments sample identical record IDs across context sizes. The
        trainer must normalize the entire update by total intended targets.
        """
        positive_int(windows_per_batch, 'windows_per_batch')
        indices = tuple(indices)
        if not indices or any(type(i) is not int or not 0 <= i < len(self.records) for i in indices):
            raise ValueError('Invalid record indices')
        windows = tuple(w for i in indices for w in self.record_windows[i])
        for start in range(0, len(windows), windows_per_batch):
            yield self.batch(windows[start:start + windows_per_batch])
