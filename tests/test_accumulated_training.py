import numpy as np
import pytest
from ai_engine.data.batches import Batch
from ai_engine.neural.transformer import LMConfig, TransformerLM
from ai_engine.training.trainer import Trainer
from ai_engine.training.optimizers import SGD, Adam


def batches():
    x = np.array([[1, 4, 7, 5], [1, 4, 8, 5], [1, 4, 6, 5]], np.int64)
    y = np.array([[4, 7, 5, 8], [4, 8, 5, 7], [4, 6, 5, 2]], np.int64)
    mask = np.array([[0, 0, 0, 1], [0, 1, 1, 1], [0, 0, 1, 1]], bool)
    full = Batch(x, y, mask, (0, 1, 2))
    parts = [Batch(x[:1], y[:1], mask[:1], (0,)), Batch(x[1:], y[1:], mask[1:], (1, 2))]
    return full, parts


@pytest.mark.parametrize('optimizer', [SGD, Adam])
def test_unequal_microbatches_match_single_valid_token_mean_update(optimizer):
    config = LMConfig(9, context_length=4, width=4, heads=2, dtype='float64', seed=123)
    a, b = TransformerLM(config), TransformerLM(config)
    oa, ob = optimizer(a.named_parameters(), lr=.001), optimizer(b.named_parameters(), lr=.001)
    full, parts = batches()
    first = Trainer(a, oa).step(full)
    second = Trainer(b, ob).step_batches(parts)
    assert first['loss'] == pytest.approx(second['loss'], abs=1e-12)
    assert second['valid_target_tokens'] == 6 and second['microbatches'] == 2
    for (name, p), (_, q) in zip(a.named_parameters(), b.named_parameters()):
        np.testing.assert_allclose(p.value, q.value, atol=1e-12, rtol=1e-12, err_msg=name)
    assert oa.step_count == ob.step_count == 1


def test_failed_later_microbatch_never_applies_partial_update():
    model = TransformerLM(LMConfig(9, context_length=4, width=4, heads=2))
    opt = Adam(model.named_parameters())
    before = model.state_dict()
    _, parts = batches()
    parts[1].targets[0, 0] = 1000
    with pytest.raises(ValueError):
        Trainer(model, opt).step_batches(parts)
    assert model.state == 'failed' and opt.step_count == 0
    for name, param in model.named_parameters():
        np.testing.assert_array_equal(before[name], param.value)
        assert not param._grad_valid


def test_empty_or_zero_supervision_update_rejected_before_mutation():
    model = TransformerLM(LMConfig(9, context_length=4, width=4, heads=2))
    opt = Adam(model.named_parameters())
    trainer = Trainer(model, opt)
    full, _ = batches()
    full.mask[:] = False
    for bad in [[], [full], [object()]]:
        with pytest.raises(ValueError):
            trainer.step_batches(bad)
    assert opt.step_count == 0 and model.state == 'idle'
