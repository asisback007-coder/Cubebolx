from copy import deepcopy
from types import SimpleNamespace
import hashlib
import string
from pathlib import Path
import numpy as np
import pytest
from ai_engine.data.pilot import PilotRecord
from ai_engine.data.batches import WindowDataset
from ai_engine.tokenizer import ByteBPETokenizer
from ai_engine.neural.transformer import LMConfig, TransformerLM
from ai_engine.training.losses import token_loss
from tools.improvement.configuration import read_config, validate
from tools.improvement.runtime import matched_model
from tools.improvement.study import select_arm
from tools.improvement.responses import generate_cases, repetition
from tools.improvement import worker


def test_context_initialization_has_identical_common_weights_and_position_prefix():
    config = read_config()
    seed = config['seeds'][0]
    large = matched_model(config, config['arms'][4], seed).state_dict()
    for arm in config['arms'][:4]:
        small = matched_model(config, arm, seed).state_dict()
        for name, value in small.items():
            reference = large[name][:arm['context']] if name == 'position' else large[name]
            np.testing.assert_array_equal(value, reference, err_msg=name)


@pytest.mark.parametrize('context', [32, 64, 128, 256])
def test_contexts_forward_backward_are_finite_and_causal(context):
    model = TransformerLM(LMConfig(9, context_length=context, width=4, heads=2, seed=16))
    rng = np.random.default_rng(7)
    x = rng.integers(1, 9, (1, context), dtype=np.int64)
    original = model.forward(x)
    altered = x.copy()
    altered[:, context // 2:] = 0
    np.testing.assert_array_equal(original[:, :context // 2], model.forward(altered)[:, :context // 2])
    mask = np.zeros_like(x, bool)
    mask[:, context // 2:] = True
    loss, grad = token_loss(model.forward(x, training=True), x, mask)
    model.backward(grad)
    assert np.isfinite(loss) and all(np.isfinite(p.grad).all() for _, p in model.named_parameters())
    with pytest.raises(ValueError, match='context'):
        model.forward(np.ones((1, context + 1), np.int64))


def test_study_gates_no_arbitrary_geometry_extra_arms_or_time():
    config = read_config()
    for path, value in [(('model', 'width'), 128), (('training', 'steps'), 1000),
                        (('budget', 'total_study_seconds'), 600), (('budget', 'rss_mib_per_process'), 4096),
                        (('vocab_size',), 512), (('initialization',), 'different'),
                        (('training', 'restart_at_step'), 49)]:
        bad = deepcopy(config)
        target = bad
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(ValueError):
            validate(bad)


def test_selection_requires_all_seeds_and_uses_only_validation():
    config = read_config()
    results = [{'status': 'completed_development_study_run', 'arm': arm, 'seeds': seed,
                'selected_metrics': {'validation': {'assistant': {'nll': 2. + index}}},
                'test_nll': -1000 if index else 1000, 'generation': 'not used'}
               for index, arm in enumerate(config['arms']) for seed in config['seeds']]
    chosen = select_arm(config, results)
    assert chosen['selected_arm_id'] == 'all_c32'
    assert not chosen['test_used_for_selection'] and not chosen['generation_used_for_selection']
    with pytest.raises(ValueError):
        select_arm(config, results[:-1])


def test_final_turn_prompt_has_no_reference_and_empty_eos_is_reported():
    tok = ByteBPETokenizer()
    row = PilotRecord('a', 'a', 'validation', 'conversation', ('fixture',), 'en',
                      (('user', 'ask'), ('assistant', 'secret-answer')), 'fixture')
    seen = []
    def forward(x):
        seen.append(x.copy())
        return np.zeros((*x.shape, tok.vocab_size), np.float32)
    model = SimpleNamespace(config=SimpleNamespace(vocab_size=tok.vocab_size, context_length=64), forward=forward)
    config = {'seed': 1, 'max_new_tokens': 3, 'protocols': [{'id': 'greedy', 'temperature': 0., 'top_k': None, 'top_p': None}]}
    cases = generate_cases(model, tok, (row,), config)
    assert all(x[0].tolist() == [1, 4, *tok.encode('ask'), 6, 5] for x in seen)
    assert cases[0]['empty_first_stop'] and cases[0]['stop_token_id'] == 2
    assert not cases[0]['reference_exact_match'] and not cases[0]['nonempty']
    assert repetition([7] * 6)['longest_identical_token_run'] == 6
    assert repetition([])['repeated_trigram_fraction'] == 0


def test_worker_full_lifecycle_and_resume_on_software_fixtures(monkeypatch, tmp_path):
    # Exercise real worker/checkpoint logic without training on a live corpus in a test.
    config = read_config()
    config['training'].update(steps=4, evaluate_every=2, restart_at_step=2)
    config['cosine']['warmup_steps'] = 1
    arm, seed = config['arms'][-1], config['seeds'][0]
    # Original deterministic byte-pair fixture, not the private train-fitted vocabulary.
    units = (left + right + left + right
             for left in string.ascii_lowercase for right in string.ascii_lowercase)
    tok = ByteBPETokenizer.fit(
        units, vocab_size=config['vocab_size'], split='train',
        source_fingerprint=hashlib.sha256(b'original-alphabet-pair-software-fixture-v1').hexdigest(),
    )
    assert tok.vocab_size == config['vocab_size']
    records = {s: tuple(PilotRecord(str(i), str(i), s, 'fixture', ('fixture',), 'en',
                      (('user', a), ('assistant', b)), 'fixture') for i, (a, b) in enumerate([('abc', 'def'), ('xyz', 'qrs')]))
               for s in ['train', 'validation']}
    datasets = {s: {o: WindowDataset(rows, tok, arm['context'], objective=o) for o in ['all', 'assistant']}
                for s, rows in records.items()}
    identity = {'fixture': True, 'schedule': config['cosine'], 'steps': 4}
    bundle = SimpleNamespace(manifest={'scope': 'software fixtures only'})
    monkeypatch.setattr(worker, 'ROOT', tmp_path)
    monkeypatch.setattr(worker, 'prepare', lambda *args: (bundle, tok, datasets, identity, {'fixture': True}))
    directory = tmp_path / 'artifacts/model_runs/smoke'
    result = worker.run(config, arm, seed, directory)
    assert result['completed_steps'] == 4 and not result['test_evaluated']
    assert all(result['restart_checks'][0]['checks'].values())
    before = hashlib.sha256((directory / 'result.json').read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        worker.run(config, arm, seed, directory)
    assert hashlib.sha256((directory / 'result.json').read_bytes()).hexdigest() == before
    resumed = worker.run(config, arm, seed, directory.parent / 'resumed', resume=directory / 'checkpoints/step_000002.npz')
    assert resumed['last_parameter_sha256'] == result['last_parameter_sha256']
    assert resumed['start_step'] == 2
