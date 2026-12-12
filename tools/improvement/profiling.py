"""Small fresh-process synthetic-ID resource probes, never corpus training."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import resource
import statistics
import time
import numpy as np
from ai_engine.neural.transformer import LMConfig, TransformerLM
from ai_engine.data.batches import Batch
from ai_engine.training.optimizers import Adam
from ai_engine.training.trainer import Trainer
from ai_engine.storage.jsonio import dumps

CASES = {f'context{t}': dict(context_length=t) for t in [32, 64, 128, 256]}
CASES.update({'two_layers': dict(context_length=128, layers=2),
              'width64': dict(context_length=128, width=64),
              'two_heads': dict(context_length=128, heads=2),
              'vocab512': dict(context_length=128, vocab_size=512)})


def profile_case(name):
    config = LMConfig(**{'vocab_size': 384, 'seed': 1701, **CASES[name]})
    model = TransformerLM(config)
    optimizer = Adam(model.named_parameters(), lr=.003)
    trainer = Trainer(model, optimizer)
    rng = np.random.default_rng(5)
    shape = (4, config.context_length)
    x = rng.integers(config.vocab_size, size=shape, dtype=np.int64)
    y = rng.integers(config.vocab_size, size=shape, dtype=np.int64)
    mask = np.ones(shape, bool)
    batch = Batch(x, y, mask, (0, 1, 2, 3))
    def timing(function):
        for _ in range(2):
            function()
        times = []
        for _ in range(5):
            start = time.perf_counter()
            function()
            times.append(time.perf_counter() - start)
        return {'median_seconds': statistics.median(times), 'min_seconds': min(times),
                'max_seconds': max(times), 'warmups': 2, 'repeats': 5}
    forward = timing(lambda: model.forward(x))
    step = timing(lambda: trainer.step(batch))
    return {'case': name, 'scope': 'Throwaway synthetic-ID forward/update timing, not a corpus-trained model or capability result.',
            'configuration': asdict(config), 'batch_size': 4, 'parameter_count': config.parameter_count,
            'parameter_bytes': 4 * config.parameter_count, 'four_buffer_lower_bound_bytes': 16 * config.parameter_count,
            'one_attention_probability_tensor_bytes': 4 * 4 * config.heads * config.context_length**2,
            'logit_tensor_bytes': 4 * 4 * config.context_length * config.vocab_size,
            'forward': forward, 'train_step': step, 'peak_process_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'native_comparison': 'not_run_no_native_implementation_or_toolchain'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=tuple(CASES))
    args = parser.parse_args()
    print(dumps(profile_case(args.case)))
