"""Shared data/initialization/version contracts for the bounded study."""
from __future__ import annotations
import hashlib
import os
import platform
from pathlib import Path
import numpy as np
import ai_engine
from ai_engine.data import load_local_pilot, WindowDataset
from ai_engine.tokenizer import ByteBPETokenizer
from ai_engine.neural.transformer import TransformerLM
from ai_engine.training.optimizers import Adam
from ai_engine.training.trainer import Trainer
from ai_engine.storage.jsonio import dumps
from tools.model_experiment import model_hash
from .configuration import ROOT, model_config, schedule_for


def code_version():
    paths = [*sorted((ROOT / 'python/ai_engine').rglob('*.py')),
             *sorted(Path(__file__).parent.glob('*.py')), ROOT / 'tools/model_experiment.py']
    files = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return {'sha256': hashlib.sha256(dumps(files).encode()).hexdigest(), 'files': files}


def matched_model(config, arm, seed):
    """All arms receive the same own-random common arrays/position prefixes."""
    reference = TransformerLM(model_config(config, arm, seed, context=256))
    state = reference.state_dict()
    state['position'] = state['position'][:arm['context']].copy()
    model = TransformerLM(model_config(config, arm, seed))
    model.load_state_dict(state)
    return model


def new_runtime(config, arm, seed):
    model = matched_model(config, arm, seed)
    optimizer = Adam(model.named_parameters(), **config['optimizer'])
    rng = np.random.default_rng(seed['batches'])
    trainer = Trainer(model, optimizer, clip_norm=config['training']['clip_norm'], schedule=schedule_for(config, arm))
    return model, optimizer, rng, trainer


def prepare(config, arm, seed, *, include_test=False):
    threads = {k: os.environ.get(k, 'unset') for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']}
    if any(value != '1' for value in threads.values()):
        raise ValueError('Set BLAS/OMP/MKL thread variables to 1 before starting Python')
    bundle = load_local_pilot(ROOT, expected_inventory_sha256=config['dataset_inventory_sha256'])
    tok = ByteBPETokenizer.fit((text for r in bundle.records['train'] for _, text in r.turns),
                              vocab_size=config['vocab_size'], split='train', source_fingerprint=bundle.training_fingerprint)
    if tok.vocab_size != config['vocab_size']:
        raise ValueError('Fitted vocabulary mismatch')
    splits = ['train', 'validation', 'test'] if include_test else ['train', 'validation']
    datasets = {split: {objective: WindowDataset(bundle.records[split], tok, arm['context'], objective=objective)
                       for objective in ['all', 'assistant']} for split in splits}
    version = code_version()
    identity = {'study_config': config, 'arm': arm, 'seeds': seed,
                'schedule': schedule_for(config, arm).to_dict(), 'dataset_fingerprint': bundle.fingerprint,
                'training_fingerprint': bundle.training_fingerprint, 'tokenizer_fingerprint': tok.fingerprint,
                'engine_and_study_code_sha256': version['sha256'], 'python_version': platform.python_version(),
                'numpy_version': np.__version__, 'engine_version': ai_engine.__version__, 'threads': threads}
    return bundle, tok, datasets, identity, version


def record_batches(dataset, rng, config):
    indices = list(map(int, rng.integers(len(dataset.records), size=config['training']['records_per_update'])))
    batches = tuple(dataset.batches_for_records(indices, windows_per_batch=config['training']['windows_per_batch']))
    return indices, batches


def dataset_counts(datasets):
    return {s: {o: {'records': len(d.records), 'windows': len(d), 'scored_targets': d.valid_targets,
                   'framed_targets': d.framed_targets, 'skipped_zero_target_windows': d.skipped_zero_target_windows}
                for o, d in objectives.items()} for s, objectives in datasets.items()}
