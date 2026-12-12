from types import SimpleNamespace
import numpy as np
import pytest
from ai_engine.inference.sampling import nucleus_candidates
from ai_engine.inference import generate_ids


def test_nucleus_keeps_crossing_token_ties_and_normalizes_without_mutation():
    ids = np.array([8, 4, 6, 2], np.int64)
    p = np.array([.15, .2, .2, .45], np.float64)
    old = p.copy()
    selected, weights = nucleus_candidates(ids, p, .7)
    assert selected.tolist() == [2, 4, 6]  # .45+.20=.65 < .7; crossing token retained.
    np.testing.assert_allclose(weights, np.array([.45, .2, .2]) / .85)
    np.testing.assert_array_equal(p, old)
    assert nucleus_candidates(ids, p, .01)[0].tolist() == [2]
    same_ids, same_p = nucleus_candidates(ids, p, 1.)
    np.testing.assert_array_equal(ids, same_ids)
    np.testing.assert_array_equal(p, same_p)
    same_p[:] = 0
    np.testing.assert_array_equal(p, old)


@pytest.mark.parametrize('p', [0., -.1, 1.01, float('nan'), float('inf'), True, '0.9'])
def test_invalid_nucleus_thresholds(p):
    with pytest.raises(ValueError):
        nucleus_candidates(np.array([0, 1], np.int64), np.array([.5, .5]), p)


def fake_model(logits):
    values = np.array(logits, np.float64)
    return SimpleNamespace(config=SimpleNamespace(vocab_size=len(values), context_length=3),
                           forward=lambda x: np.broadcast_to(values, (*x.shape, len(values))).copy())


def test_temperature_topk_topp_seed_stopping_and_length_contracts():
    model = fake_model([9., 8., 7., 6., 5.])
    settings = dict(max_new_tokens=9, temperature=.8, top_k=3, top_p=.8, forbidden_ids=(0,))
    a = generate_ids(model, [1, 2], rng=np.random.default_rng(9), **settings)
    b = generate_ids(model, [1, 2], rng=np.random.default_rng(9), **settings)
    assert a == b and set(a.new_ids) <= {1, 2} and len(a.new_ids) == 9
    assert a.context_truncations > 0 and a.stop_reason == 'token_limit'
    immediate = generate_ids(model, [1], stop_ids=(1,), forbidden_ids=(0,), top_p=.5)
    assert immediate.new_ids == (1,) and immediate.stop_reason == 'stop_token'
    assert generate_ids(model, [1], max_new_tokens=0).new_ids == ()
    with pytest.raises(ValueError):
        generate_ids(model, [1], temperature=.8, top_p=.9)
    with pytest.raises(ValueError):
        generate_ids(model, [1], stop_ids=(0,), forbidden_ids=(0,))


def test_p_one_preserves_legacy_seeded_sequence_and_greedy_argmax():
    model = fake_model([2., 1., 3., 0.])
    args = dict(temperature=.7, top_k=3, max_new_tokens=12)
    a = generate_ids(model, [0], rng=np.random.default_rng(71), **args)
    b = generate_ids(model, [0], rng=np.random.default_rng(71), top_p=1., **args)
    assert a == b
    assert generate_ids(model, [0], max_new_tokens=3, top_p=.001).new_ids == (2, 2, 2)


def test_invalid_or_zero_probability_distribution_rejected():
    ids = np.array([0, 1], np.int64)
    for p in [np.array([0., 0.]), np.array([-.1, 1.1]), np.array([np.nan, 1.]), np.ones(3)]:
        with pytest.raises(ValueError):
            nucleus_candidates(ids, p, .9)
