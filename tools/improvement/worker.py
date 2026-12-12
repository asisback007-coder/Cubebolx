"""One bounded study arm/seed. Dry-run default; no test scoring or data downloads."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
import resource
import time
import numpy as np
from ai_engine.storage.jsonio import dumps, write_json
from ai_engine.storage.checkpoint import CheckpointManager, load_checkpoint
from ai_engine.training.evaluation import evaluate, loss_alerts
from .configuration import ROOT, DEFAULT, read_config, validate
from .runtime import prepare, new_runtime, record_batches, dataset_counts, model_hash


def run(config, arm, seed, directory: Path, *, resume: Path | None = None):
    config = validate(config)
    if arm not in config['arms'] or seed not in config['seeds']:
        raise ValueError('Arm/seeds must belong to the declared study')
    allowed = (ROOT / 'artifacts/model_runs').resolve()
    directory = Path(directory).resolve()
    if not directory.is_relative_to(allowed) or directory == allowed:
        raise ValueError('Use a new ignored model-run directory')
    if directory.exists():
        raise FileExistsError('Never overwrite prior run directories')
    start = time.perf_counter()
    bundle, tok, datasets, identity, version = prepare(config, arm, seed)
    model, opt, rng, trainer = new_runtime(config, arm, seed)
    if resume is not None:
        load_checkpoint(resume, model, opt, rng, expected_identity=identity)
    train = config['training']
    if opt.step_count >= train['steps']:
        raise ValueError('Checkpoint has already completed the fixed budget')
    initial_hash = model_hash(model)
    start_step = opt.step_count
    directory.mkdir(parents=True)
    write_json(directory / 'configuration.json', config)
    write_json(directory / 'identity.json', identity)
    write_json(directory / 'code_version.json', version)
    write_json(directory / 'data_manifest.json', bundle.manifest)
    tok.save(directory / 'tokenizer.json')
    manager = CheckpointManager(directory / 'checkpoints')
    curves, restarts, step_logs = [], [], []
    training_data = datasets['train'][arm['objective']]
    assistant_data = datasets['train']['assistant']
    per_record_assistant = [sum(assistant_data.window_target_counts[w] for w in indices)
                            for indices in assistant_data.record_windows]

    def budget():
        if time.perf_counter() - start > config['budget']['seconds_per_run']:
            raise TimeoutError('Declared per-run time cap reached; no automatic continuation')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > config['budget']['rss_mib_per_process'] * 1024:
            raise MemoryError('Observed process RSS exceeds the declared study cap')

    def inspect_and_save():
        budget()
        metrics = {'train_assistant': evaluate(model, assistant_data, batch_size=4),
                   'validation_assistant': evaluate(model, datasets['validation']['assistant'], batch_size=4)}
        if arm['objective'] == 'all':
            metrics['train_objective'] = evaluate(model, training_data, batch_size=4)
        else:
            metrics['train_objective'] = metrics['train_assistant']
        previous = curves[-1] if curves else None
        warnings = loss_alerts(metrics['train_assistant']['nll'], metrics['validation_assistant']['nll'],
                               previous_train=previous['train_assistant_nll'] if previous else None,
                               previous_validation=previous['validation_assistant_nll'] if previous else None)
        entry = {'step': opt.step_count, 'train_objective_nll': metrics['train_objective']['nll'],
                 'train_assistant_nll': metrics['train_assistant']['nll'],
                 'validation_assistant_nll': metrics['validation_assistant']['nll'], 'alerts': warnings}
        curves.append(entry)
        manager.save(model, opt, rng, identity=identity, progress={'completed_steps': opt.step_count},
                     validation_loss=entry['validation_assistant_nll'])
        write_json(directory / 'loss_curve.json', curves)
        print(arm['id'], seed['id'], entry, flush=True)
        budget()

    try:
        inspect_and_save()
        with (directory / 'training_log.jsonl').open('x', encoding='utf-8') as log:
            while opt.step_count < train['steps']:
                budget()
                indices, batches = record_batches(training_data, rng, config)
                step_start = time.perf_counter()
                record = trainer.step_batches(batches)
                record.update({'step_seconds': time.perf_counter() - step_start, 'record_indices': indices,
                               'record_ids': [training_data.records[i].id for i in indices],
                               'window_indices': [i for b in batches for i in b.window_indices],
                               'assistant_target_exposures': sum(per_record_assistant[i] for i in indices)})
                step_logs.append(record)
                log.write(dumps(record) + '\n')
                log.flush()
                if opt.step_count % train['evaluate_every'] == 0 or opt.step_count == train['steps']:
                    inspect_and_save()
                if opt.step_count == train['restart_at_step']:
                    before = model_hash(model)
                    before_rng = deepcopy(rng.bit_generator.state)
                    before_opt = opt.state_dict()
                    next_rate = trainer.schedule.rate(opt.step_count)
                    probe = training_data.batch([0]).inputs
                    predicted = model.forward(probe)
                    latest = manager.pointer('latest')
                    model, opt, rng, trainer = new_runtime(config, arm, seed)
                    load_checkpoint(manager.directory / latest['file'], model, opt, rng, expected_identity=identity)
                    checks = {'parameters': before == model_hash(model), 'rng': before_rng == rng.bit_generator.state,
                              'moments': all(np.array_equal(a, opt.state_dict()['arrays'][n]) for n, a in before_opt['arrays'].items()),
                              'predictions': np.array_equal(predicted, model.forward(probe)),
                              'next_learning_rate': next_rate == trainer.schedule.rate(opt.step_count)}
                    if not all(checks.values()):
                        raise RuntimeError('Scheduled checkpoint restart equivalence failed')
                    restarts.append({'step': opt.step_count, 'checks': checks})
        last_hash = model_hash(model)
        best = manager.pointer('best')
        selected, selected_opt, selected_rng, _ = new_runtime(config, arm, seed)
        load_checkpoint(manager.directory / best['file'], selected, selected_opt, selected_rng, expected_identity=identity)
        selected_metrics = {s: {o: evaluate(selected, d, batch_size=4) for o, d in objectives.items()}
                            for s, objectives in datasets.items()}
        budget()
        result = {'status': 'completed_development_study_run', 'arm': arm, 'seeds': seed, 'identity': identity,
                  'parameter_count': model.config.parameter_count, 'data_counts': dataset_counts(datasets),
                  'start_step': start_step, 'completed_steps': opt.step_count, 'loss_curve': curves,
                  'initial_parameter_sha256': initial_hash, 'last_parameter_sha256': last_hash,
                  'selected_parameter_sha256': model_hash(selected), 'best_checkpoint': best,
                  'latest_checkpoint': manager.pointer('latest'), 'selected_metrics': selected_metrics, 'restart_checks': restarts,
                  'step_summary': {'updates': len(step_logs), 'scored_target_exposures': sum(r['valid_target_tokens'] for r in step_logs),
                                   'assistant_target_exposures': sum(r['assistant_target_exposures'] for r in step_logs),
                                   'clipped_steps': sum(r['clip_factor'] < 1 for r in step_logs),
                                   'gradient_norm_min': min(r['gradient_norm_before_clip'] for r in step_logs),
                                   'gradient_norm_max': max(r['gradient_norm_before_clip'] for r in step_logs),
                                   'median_update_seconds': float(np.median([r['step_seconds'] for r in step_logs])),
                                   'target_tokens_per_update': sum(r['valid_target_tokens'] for r in step_logs) / len(step_logs),
                                   'alerts': [{'step': r['step'], 'alerts': r['alerts']} for r in step_logs if r['alerts']],
                                   'record_schedule_sha256': hashlib.sha256(dumps([r['record_indices'] for r in step_logs]).encode()).hexdigest()},
                  'wall_seconds_including_preparation_evaluation_checkpoints': time.perf_counter() - start,
                  'peak_process_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  'test_evaluated': False, 'limitations': ['Tiny synthetic English-only data', 'No independent capability scores',
                      'Same update/record/assistant-target exposures, not equal FLOPs', 'Window context resets at boundaries',
                      'Two seeds are not broad statistical evidence', 'This is not separate-corpus pretraining followed by instruction tuning']}
        write_json(directory / 'result.json', result)
        return result
    except Exception as exc:
        write_json(directory / 'failure.json', {'status': 'failed', 'completed_steps': opt.step_count,
                   'exception': type(exc).__name__, 'reason': str(exc), 'elapsed_seconds': time.perf_counter() - start,
                   'corrective_action': 'Stop and inspect; do not silently retry or enlarge the run.'})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--seed', required=True)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    config = read_config(args.config)
    arm = next((a for a in config['arms'] if a['id'] == args.arm), None)
    seed = next((s for s in config['seeds'] if s['id'] == args.seed), None)
    if arm is None or seed is None:
        raise ValueError('Unknown arm/seed')
    if not args.run:
        if args.resume:
            raise ValueError('Resume needs explicit --run')
        _, _, datasets, _, _ = prepare(config, arm, seed)
        print(dumps({'status': 'preflight_only_no_training', 'counts': dataset_counts(datasets)}))
    else:
        if args.run_dir is None:
            raise ValueError('Explicit new run directory required')
        run(config, arm, seed, args.run_dir, resume=args.resume)


if __name__ == '__main__':
    main()
