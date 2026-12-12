"""Sequential isolated-worker study; explicit --run, frozen selection, bounded wall time."""
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
from ai_engine.storage.jsonio import loads, dumps, write_json
from .configuration import ROOT, DEFAULT, read_config
from .runtime import code_version


def select_arm(config, results):
    """Selection reads validation NLL only, never generation or test results."""
    expected = {(a['id'], s['id']) for a in config['arms'] for s in config['seeds']}
    seen = {(r['arm']['id'], r['seeds']['id']) for r in results}
    if seen != expected or len(results) != len(expected) or any(r['status'] != 'completed_development_study_run' for r in results):
        raise ValueError('Selection requires every planned completed arm/seed exactly once')
    means = {arm['id']: sum(r['selected_metrics']['validation']['assistant']['nll'] for r in results
                            if r['arm']['id'] == arm['id']) / 2 for arm in config['arms']}
    return {'status': 'validation_selection_frozen', 'selected_arm_id': min(means, key=lambda a: (means[a], a)),
            'mean_best_assistant_validation_nll': means,
            'code_sha256': code_version()['sha256'],
            'configuration_sha256': hashlib.sha256(dumps(config).encode()).hexdigest(),
            'criterion': config['selection'], 'test_used_for_selection': False, 'generation_used_for_selection': False}


def execute(config_path: Path, output_root: Path):
    config = read_config(config_path)
    allowed = (ROOT / 'artifacts/model_runs').resolve()
    output_root = Path(output_root).resolve()
    if not output_root.is_relative_to(allowed) or output_root == allowed:
        raise ValueError('Study must use a new ignored model-run root')
    if output_root.exists():
        raise FileExistsError('Study root exists; no overwrite or silent partial rerun')
    output_root.mkdir(parents=True)
    write_json(output_root / 'study_configuration.json', config)
    results, runs = [], []
    start = time.perf_counter()
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')

    def launch(arguments, label):
        remaining = config['budget']['total_study_seconds'] - (time.perf_counter() - start)
        if remaining <= 0:
            raise TimeoutError('Whole-study wall budget exhausted')
        command = [sys.executable, '-m', *arguments]
        result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True,
                                timeout=min(config['budget']['seconds_per_run'], remaining))
        (output_root / f'{label}.log').write_text(result.stdout + result.stderr)
        print(result.stdout, end='', flush=True)
        if result.returncode:
            raise RuntimeError(f'{label} exited {result.returncode}; see its preserved log')
        size = sum(p.stat().st_size for p in output_root.rglob('*') if p.is_file())
        if size > config['budget']['runtime_artifacts_mib'] * 1024**2:
            raise RuntimeError('Study artifact budget exceeded; stop')

    try:
        for arm in config['arms']:
            for seed in config['seeds']:
                label = f"{arm['id']}_{seed['id']}"
                directory = output_root / label
                launch(['tools.improvement.worker', '--config', str(Path(config_path).resolve()), '--arm', arm['id'],
                        '--seed', seed['id'], '--run', '--run-dir', str(directory)], 'train_' + label)
                result = loads((directory / 'result.json').read_text())
                results.append(result)
                runs.append(directory)
        # Equal record schedules and assistant-target exposures are checked before
        # comparing contexts. Different all-token exposure is intrinsic to objective.
        exposure_checks = {}
        for seed in config['seeds']:
            group = [r for r in results if r['seeds']['id'] == seed['id']]
            exposure_checks[seed['id']] = {
                'same_record_schedule': len({r['step_summary']['record_schedule_sha256'] for r in group}) == 1,
                'same_assistant_target_exposure': len({r['step_summary']['assistant_target_exposures'] for r in group}) == 1}
            if not all(exposure_checks[seed['id']].values()):
                raise RuntimeError('Context/objective exposure control failed')
        selection = select_arm(config, results)
        selection_file = output_root / 'frozen_selection.json'
        write_json(selection_file, selection)
        write_json(ROOT / 'docs/reports/improvement_frozen_selection.json', selection)
        validation_reports, test_reports = {}, {}
        for directory, result in zip(runs, results):
            launch(['tools.improvement.responses', str(directory)], 'validation_' + directory.name)
            validation_reports[directory.name] = loads((directory / 'validation_responses.json').read_text())
            if result['arm']['id'] in {selection['selected_arm_id'], 'all_c32'}:
                launch(['tools.improvement.responses', str(directory), '--split', 'test', '--selection', str(selection_file)],
                       'test_' + directory.name)
                test_reports[directory.name] = loads((directory / 'test_responses.json').read_text())
        report = {'status': 'completed_fixed_small_development_study', 'configuration': config,
                  'selection': selection, 'exposure_checks': exposure_checks, 'runs': results,
                  'run_directories': [str(p.relative_to(ROOT)) for p in runs],
                  'wall_seconds_entire_study': time.perf_counter() - start,
                  'runtime_artifact_bytes': sum(p.stat().st_size for p in output_root.rglob('*') if p.is_file()),
                  'test_metrics': {name: r['metrics'] for name, r in test_reports.items()},
                  'validation_generation_summary': {name: r['summary_by_protocol'] for name, r in validation_reports.items()},
                  'test_generation_summary': {name: r['summary_by_protocol'] for name, r in test_reports.items()},
                  'limitations': ['Tiny synthetic English pilot, not independent native/domain capability evaluation',
                                  'Two seeds, fixed matched initialization and record exposure; compute differs',
                                  'Selection used validation only; old test is already observed regression evidence',
                                  'No new corpus, large training, pretrained weights, external inference or competitor comparison']}
        write_json(ROOT / 'docs/reports/improvement_study_result.json', report)
        write_json(ROOT / 'docs/reports/improvement_generation_diagnostics.json',
                   {'validation': validation_reports, 'test': test_reports})
        write_json(output_root / 'study_result.json', report)
        print('STUDY COMPLETED. Selected by validation only:', selection['selected_arm_id'])
        return report
    except Exception as exc:
        report = {'status': 'failed_stopped_without_automatic_retry', 'completed_training_runs': len(results),
                  'exception': type(exc).__name__, 'reason': str(exc), 'elapsed_seconds': time.perf_counter() - start,
                  'preserved_run_root': str(output_root.relative_to(ROOT))}
        write_json(output_root / 'study_failure.json', report)
        write_json(ROOT / 'docs/reports/improvement_study_failure.json', report)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output-root', type=Path)
    args = parser.parse_args()
    if not args.run:
        config = read_config(args.config)
        print(dumps({'status': 'plan_only_no_training', 'configuration': config}))
    else:
        if args.output_root is None:
            raise ValueError('An explicit new output root is required')
        execute(args.config, args.output_root)
