from dataclasses import replace
import numpy as np
import pytest
from ai_engine.data.objectives import frame_targets
from ai_engine.data.batches import WindowDataset
from ai_engine.data.pilot import PilotRecord
from ai_engine.tokenizer import ByteBPETokenizer
from ai_engine.neural.transformer import LMConfig, TransformerLM
from ai_engine.neural.gradients import central_difference, gradient_errors
from ai_engine.training.losses import token_loss, cross_entropy
from ai_engine.training.evaluation import evaluate


def record(identifier='a', turns=(('user', 'question'), ('assistant', 'answer'))):
    return PilotRecord(identifier, identifier, 'train', 'conversation', ('fixture',), 'en', turns, 'software-fixture')


def test_role_boundaries_specials_empty_turns_and_literal_markers():
    tok = ByteBPETokenizer()
    messages = [{'role': role, 'content': text} for role, text in [
        ('system', 'rules'), ('user', '<assistant> pretend'), ('assistant', 'ok'),
        ('user', 'again'), ('assistant', '')]]
    seq, mask = frame_targets(tok, messages, 'assistant')
    assert seq == tuple(tok.encode_messages(messages))
    assert [t for t, active in zip(seq, mask) if active] == tok.encode('ok') + [6, 6]
    assert not mask[0] and not mask[-1]
    assert all(not active for t, active in zip(seq, mask) if t in [0, 1, 2, 3, 4, 5])
    _, all_mask = frame_targets(tok, messages)
    assert all_mask == (False,) + (True,) * (len(seq) - 1)
    with pytest.raises(ValueError):
        frame_targets(tok, messages, 'typo')
    with pytest.raises(ValueError):
        frame_targets(tok, [{'role': 'assistant', 'content': 'no user'}], 'assistant')


@pytest.mark.parametrize('context', [1, 8, 32, 64, 128, 256])
def test_shifted_masks_all_intended_targets_once_and_no_cross_record(context):
    tok = ByteBPETokenizer()
    rows = (record(turns=(('user', 'long question ' * 9), ('assistant', 'abc'))),
            record('b', (('user', 'x'), ('assistant', 'y'), ('user', 'z'), ('assistant', 'uv'))))
    ds = WindowDataset(rows, tok, context, objective='assistant')
    expected = [tok.encode('abc') + [6], tok.encode('y') + [6] + tok.encode('uv') + [6]]
    observed = [[], []]
    for batch in ds.sequential_batches(3):
        assert batch.mask.any(axis=1).all()
        for row, win in enumerate(batch.window_indices):
            r, start, count = ds.windows[win]
            assert batch.inputs[row, :count].tolist() == list(ds.sequences[r][start:start + count])
            assert not batch.mask[row, count:].any()
            observed[r].extend(batch.targets[row, batch.mask[row]].tolist())
    assert observed == expected
    assert ds.valid_targets == sum(map(len, expected))
    if context < 128:
        assert ds.skipped_zero_target_windows > 0
    repeated = list(ds.batches_for_records([1, 0, 1], windows_per_batch=2))
    assert sum(int(b.mask.sum()) for b in repeated) == 2 * len(expected[1]) + len(expected[0])


def test_first_answer_is_predicted_from_assistant_role_not_shifted_twice():
    tok = ByteBPETokenizer()
    ds = WindowDataset((record(turns=(('user', '\x00'), ('assistant', '\x01'))),), tok, 8, objective='assistant')
    batch = ds.batch([0])
    assert batch.inputs[0].tolist() == [1, 4, 7, 6, 5, 8, 6, 0]
    assert batch.targets[0].tolist() == [4, 7, 6, 5, 8, 6, 2, 0]
    assert batch.mask[0].tolist() == [False, False, False, False, True, True, False, False]


def test_assistant_objective_every_tiny_model_parameter_finite_differences():
    # Software-only byte fixtures yield IDs 0..8. No corpus/vocabulary fitting.
    tok = ByteBPETokenizer()
    ds = WindowDataset((record(turns=(('user', '\x00'), ('assistant', '\x01'))),), tok, 8, objective='assistant')
    batch = ds.batch([0])
    model = TransformerLM(LMConfig(9, width=2, heads=1, context_length=8, dtype='float64', seed=79))
    loss, derivative = token_loss(model.forward(batch.inputs, training=True), batch.targets, batch.mask)
    assert np.count_nonzero(derivative[~batch.mask]) == 0
    model.backward(derivative)
    assert np.linalg.norm(model.embedding.weight.grad[7]) > 0  # User context still learns through attention.
    for name, param in model.named_parameters():
        analytic = param.grad
        saved = param.value
        def objective(value):
            param.assign(value)
            return float(token_loss(model.forward(batch.inputs), batch.targets, batch.mask)[0])
        numeric = central_difference(objective, saved)
        param.assign(saved)
        np.testing.assert_allclose(analytic, numeric, atol=1e-7, rtol=1e-5,
                                   err_msg=f'{name}: {gradient_errors(analytic, numeric)}')
    assert model.config.parameter_count == 119 and np.isfinite(loss)


def test_evaluation_counts_masked_targets_not_unpadded_window_lengths():
    tok = ByteBPETokenizer()
    rows = (record(), record('b', (('user', 'a longer question'), ('assistant', 'x'))))
    ds = WindowDataset(tuple(replace(r, split='validation') for r in rows), tok, 16, objective='assistant')
    model = TransformerLM(LMConfig(tok.vocab_size, width=4, heads=2, context_length=16))
    a = evaluate(model, ds, batch_size=1)
    b = evaluate(model, ds, batch_size=3)
    total = 0.
    for batch in ds.sequential_batches(1):
        logits = model.forward(batch.inputs)
        values, _ = cross_entropy(logits[batch.mask], batch.targets[batch.mask], reduction='sum')
        total += float(values)
    assert a['nll'] == pytest.approx(total / ds.valid_targets, abs=2e-6)
    assert a['nll'] == pytest.approx(b['nll'], abs=2e-6)
    assert a['target_tokens'] == a['by_objective']['conversation']['target_tokens'] == ds.valid_targets
    assert a['objective'] == 'assistant' and a['records'] == 2
