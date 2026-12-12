"""Fail-closed gates for the explicitly planned six-arm local study."""
from __future__ import annotations
from pathlib import Path
import math
from ai_engine.storage.jsonio import loads, dumps
from ai_engine.neural.transformer import LMConfig
from ai_engine.training.schedules import LearningRateSchedule
from ai_engine.inference.sampling import validate_top_p

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'configs/improvement_study.json'
ARM_LAYOUT = [('all_c32', 'all', 32, 'constant'),
              ('assistant_c32', 'assistant', 32, 'constant'),
              ('assistant_c64', 'assistant', 64, 'constant'),
              ('assistant_c128', 'assistant', 128, 'constant'),
              ('assistant_c256', 'assistant', 256, 'constant'),
              ('assistant_c128_cosine', 'assistant', 128, 'warmup_cosine')]


def integer(value, lo, hi, name):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f'Invalid/beyond-study {name}')


def read_config(path: Path = DEFAULT):
    return validate(loads(Path(path).read_text('utf-8')))


def validate(config):
    keys = {'schema_version', 'purpose', 'dataset_inventory_sha256', 'vocab_size', 'model', 'initialization',
            'optimizer', 'training', 'seeds', 'arms', 'cosine', 'generation', 'selection', 'final_test_policy', 'budget'}
    if not isinstance(config, dict) or set(config) != keys or type(config['schema_version']) is not int or config['schema_version'] != 1:
        raise ValueError('Unknown study schema')
    if config['purpose'] != 'bounded_synthetic_objective_context_study':
        raise ValueError('Unknown study purpose')
    if config['initialization'] != 'random_context256_reference_shared_parameter_prefixes':
        raise ValueError('Matched initialization is required')
    if config['vocab_size'] != 384 or type(config['vocab_size']) is not int:
        raise ValueError('This study fixes the tokenizer, not a vocabulary search')
    expected_model = dict(width=32, heads=4, layers=1, ff_multiplier=2, dtype='float32')
    if config['model'] != expected_model or any(type(config['model'][k]) is not int for k in ['width', 'heads', 'layers', 'ff_multiplier']):
        raise ValueError('Outside the planned model geometry')
    if len(config['arms']) != 6 or any(set(a) != {'id', 'objective', 'context', 'schedule'} for a in config['arms']):
        raise ValueError('Study requires the six preregistered arms')
    layout = [(a['id'], a['objective'], a['context'], a['schedule']) for a in config['arms']]
    if layout != ARM_LAYOUT:
        raise ValueError('Changed context/objective arms need a new plan')
    train = config['training']
    if set(train) != {'steps', 'records_per_update', 'windows_per_batch', 'clip_norm', 'evaluate_every', 'restart_at_step'}:
        raise ValueError('Unknown training fields')
    for key, lo, hi in [('steps', 2, 200), ('records_per_update', 1, 2), ('windows_per_batch', 1, 4),
                         ('evaluate_every', 1, 200), ('restart_at_step', 1, 199)]:
        integer(train[key], lo, hi, key)
    if train['restart_at_step'] >= train['steps'] or train['restart_at_step'] % train['evaluate_every']:
        raise ValueError('Restart must be an intermediate evaluated step')
    if type(train['clip_norm']) not in (float, int) or not math.isfinite(train['clip_norm']) or not 0 < train['clip_norm'] <= 10:
        raise ValueError('Invalid clipping norm')
    if len(config['seeds']) != 2 or {s['id'] for s in config['seeds']} != {'s1', 's2'}:
        raise ValueError('Exactly the two declared seeds are required')
    for seed in config['seeds']:
        if set(seed) != {'id', 'model', 'batches'}:
            raise ValueError('Invalid seed fields')
        integer(seed['model'], 0, 2**63 - 1, 'model seed')
        integer(seed['batches'], 0, 2**63 - 1, 'batch seed')
    if len({s['model'] for s in config['seeds']}) != 2 or len({s['batches'] for s in config['seeds']}) != 2:
        raise ValueError('Seed pairs must differ')
    if set(config['optimizer']) != {'lr', 'beta1', 'beta2', 'eps'}:
        raise ValueError('Unknown optimizer fields')
    for key in ['lr', 'eps']:
        value = config['optimizer'][key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Invalid optimizer positive scalar')
    for key in ['beta1', 'beta2']:
        value = config['optimizer'][key]
        if type(value) not in (int, float) or not 0 <= value < 1:
            raise ValueError('Invalid Adam beta')
    if set(config['cosine']) != {'warmup_steps', 'min_ratio'}:
        raise ValueError('Unknown cosine fields')
    for arm in config['arms']:
        schedule_for(config, arm)
    gen = config['generation']
    if set(gen) != {'max_new_tokens', 'seed', 'protocols'}:
        raise ValueError('Unknown generation fields')
    integer(gen['max_new_tokens'], 1, 64, 'generation length')
    integer(gen['seed'], 0, 2**62 - 1, 'generation seed')
    if [p['id'] for p in gen['protocols']] != ['greedy', 'temperature', 'top_k', 'top_p']:
        raise ValueError('Fixed decoding protocols required')
    for p in gen['protocols']:
        if set(p) != {'id', 'temperature', 'top_k', 'top_p'}:
            raise ValueError('Unknown decoding fields')
        if type(p['temperature']) not in (float, int) or not math.isfinite(p['temperature']) or p['temperature'] < 0:
            raise ValueError('Invalid temperature')
        if p['top_k'] is not None:
            integer(p['top_k'], 1, 384, 'top_k')
        validate_top_p(p['top_p'])
    if config['selection'] != 'mean_best_assistant_validation_nll_over_both_seeds' or config['final_test_policy'] != 'selected_arm_both_seeds_and_all_c32_only_no_post_test_tuning':
        raise ValueError('Selection/test policy may not change silently')
    if set(config['budget']) != {'seconds_per_run', 'total_study_seconds', 'rss_mib_per_process', 'runtime_artifacts_mib'}:
        raise ValueError('Unknown resource gates')
    for key, cap in [('seconds_per_run', 120), ('total_study_seconds', 240), ('rss_mib_per_process', 512), ('runtime_artifacts_mib', 60)]:
        integer(config['budget'][key], 1, cap, key)
    return loads(dumps(config))  # Independent finite-JSON configuration snapshot.


def schedule_for(config, arm):
    return LearningRateSchedule(config['optimizer']['lr'], config['training']['steps'], arm['schedule'],
                                **(config['cosine'] if arm['schedule'] == 'warmup_cosine' else {}))


def model_config(config, arm, seed, *, context=None):
    return LMConfig(config['vocab_size'], context_length=arm['context'] if context is None else context,
                    seed=seed['model'], **config['model'])
