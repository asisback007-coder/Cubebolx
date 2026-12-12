"""All-case final-turn diagnostics, not a semantic/native capability grader."""
from __future__ import annotations
import argparse
import hashlib
from itertools import groupby
from pathlib import Path
import numpy as np
from ai_engine.inference import generate_ids
from ai_engine.math.ops import softmax
from ai_engine.storage.jsonio import loads, dumps, write_json
from ai_engine.storage.checkpoint import load_checkpoint, CheckpointManager
from ai_engine.training.evaluation import evaluate
from .runtime import prepare, new_runtime, code_version
from .configuration import read_config


def repetition(ids):
    triples = [tuple(ids[i:i + 3]) for i in range(max(0, len(ids) - 2))]
    return {'repeated_trigram_fraction': (len(triples) - len(set(triples))) / len(triples) if triples else 0.,
            'longest_identical_token_run': max((len(list(g)) for _, g in groupby(ids)), default=0)}


def summarize(cases):
    n = len(cases)
    return {'cases': n, 'nonempty': sum(c['nonempty'] for c in cases),
            'exact_reference_matches': sum(c['reference_exact_match'] for c in cases),
            'initial_prompt_crops': sum(c['prompt_cropped'] for c in cases),
            'empty_first_stop': sum(c['empty_first_stop'] for c in cases),
            'valid_utf8': sum(c['valid_utf8'] for c in cases),
            'token_limit_stops': sum(c['stop_reason'] == 'token_limit' for c in cases),
            'mean_repeated_trigram_fraction': sum(c['repeated_trigram_fraction'] for c in cases) / n if n else None,
            'semantic_accuracy': 'not_scored_no_independent_rubrics_or_review'}


def generate_cases(model, tok, records, generation):
    special = tok.special_ids
    forbidden = tuple(special[k] for k in ['pad', 'bos', 'system', 'user', 'assistant'])
    stop = (special['eos'], special['eot'])
    allowed = np.array([i for i in range(tok.vocab_size) if i not in forbidden], np.int64)
    cases = []
    for number, record in enumerate(records):
        if record.turns[-1][0] != 'assistant':
            raise ValueError('Expected a withheld final assistant reference')
        prompt = [special['bos']]
        for role, content in record.turns[:-1]:
            prompt.extend([special[role], *tok.encode(content), special['eot']])
        prompt.append(special['assistant'])
        logits = model.forward(np.array([prompt[-model.config.context_length:]], np.int64))[0, -1].astype(np.float64)
        probabilities = softmax(logits[allowed])
        first_stop_mass = sum(float(probabilities[i]) for i, t in enumerate(allowed) if t in stop)
        for protocol in generation['protocols']:
            output = generate_ids(model, prompt, max_new_tokens=generation['max_new_tokens'],
                                  temperature=protocol['temperature'], top_k=protocol['top_k'], top_p=protocol['top_p'],
                                  rng=np.random.default_rng(generation['seed'] + number), stop_ids=stop, forbidden_ids=forbidden)
            raw = tok.decode_bytes(output.new_ids, skip_special=True)
            try:
                text = raw.decode('utf-8')
                valid = True
            except UnicodeDecodeError:
                text = raw.decode('utf-8', errors='replace')
                valid = False
            content_ids = [i for i in output.new_ids if i not in stop]
            cases.append({'id': record.id, 'group': record.group, 'objective': record.objective,
                          'subject_tags': list(record.categories), 'language': record.language,
                          'protocol': protocol['id'], 'prompt_tokens': len(prompt),
                          'prompt_cropped': len(prompt) > model.config.context_length,
                          'context_truncations': output.context_truncations, 'stop_reason': output.stop_reason,
                          'stop_token_id': output.new_ids[-1] if output.stop_reason == 'stop_token' else None,
                          'empty_first_stop': not content_ids and output.stop_reason == 'stop_token',
                          'untempered_first_stop_probability': first_stop_mass,
                          'new_ids': list(output.new_ids), 'raw_bytes_hex': raw.hex(), 'response': text,
                          'valid_utf8': valid, 'nonempty': bool(text.strip()),
                          'reference_sha256': hashlib.sha256(record.turns[-1][1].encode()).hexdigest(),
                          'reference_exact_match': text.strip() == record.turns[-1][1].strip(), **repetition(content_ids)})
    return cases


def run(directory: Path, split='validation', *, selection=None):
    if split not in ['validation', 'test']:
        raise ValueError('Only evaluation partitions are accepted')
    directory = Path(directory)
    destination = directory / f'{split}_responses.json'
    if destination.exists():
        raise FileExistsError('Do not overwrite response evidence')
    saved = loads((directory / 'result.json').read_text())
    config = read_config(directory / 'configuration.json')
    arm, seed = saved['arm'], saved['seeds']
    if split == 'test':
        if not isinstance(selection, dict) or selection.get('status') != 'validation_selection_frozen':
            raise ValueError('Freeze validation-only arm selection before test scoring')
        if (selection.get('code_sha256') != code_version()['sha256'] or
            selection.get('configuration_sha256') != hashlib.sha256(dumps(config).encode()).hexdigest() or
            arm['id'] not in {selection.get('selected_arm_id'), 'all_c32'}):
            raise ValueError('Test authorization/configuration mismatch')
    bundle, tok, datasets, identity, _ = prepare(config, arm, seed, include_test=split == 'test')
    if identity != saved['identity']:
        raise ValueError('Current implementation/configuration/data differs from the trained run')
    model, opt, rng, _ = new_runtime(config, arm, seed)
    manager = CheckpointManager(directory / 'checkpoints')
    best = manager.pointer('best')
    load_checkpoint(manager.directory / best['file'], model, opt, rng, expected_identity=identity)
    cases = generate_cases(model, tok, bundle.records[split], config['generation'])
    protocols = {p['id']: summarize([c for c in cases if c['protocol'] == p['id']]) for p in config['generation']['protocols']}
    report = {'scope': 'Every original synthetic final assistant turn; prior turns use recorded reference history. No semantic grading.',
              'split': split, 'arm': arm, 'seeds': seed, 'identity': identity, 'best_checkpoint': best,
              'protocols': config['generation'], 'summary_by_protocol': protocols, 'cases': cases,
              'metrics': {o: evaluate(model, ds, batch_size=4) for o, ds in datasets[split].items()},
              'limitations': ['Exact text match is not semantic correctness', 'Repeated-trigram rate is a token-level diagnostic',
                              'English synthetic pilot only', 'Cropping can remove question/history',
                              'Existing test is observed regression evidence, not independent capability certification']}
    write_json(destination, report)
    print(split, arm['id'], seed['id'], protocols)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--selection', type=Path)
    args = parser.parse_args()
    selection = loads(args.selection.read_text()) if args.selection else None
    run(args.directory, args.split, selection=selection)
