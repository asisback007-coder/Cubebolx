from dataclasses import replace
from copy import deepcopy
import numpy as np
import pytest
from ai_engine.neural import Parameter
from ai_engine.neural.transformer import LMConfig, TransformerLM
from ai_engine.data.batches import Batch
from ai_engine.training.optimizers import SGD, Adam
from ai_engine.training.schedules import LearningRateSchedule
from ai_engine.training.trainer import Trainer
from ai_engine.storage.checkpoint import save_checkpoint, load_checkpoint


def test_schedule_index_boundaries_warmup_and_final_rate():
    schedule = LearningRateSchedule(.01, 10, 'warmup_cosine', 2, .1)
    rates = [schedule.rate(i) for i in range(10)]
    assert rates[:3] == [.005, .01, .01]
    assert rates[-1] == pytest.approx(.001)
    assert all(a >= b for a, b in zip(rates[2:], rates[3:]))
    assert [LearningRateSchedule(.01, 10).rate(i) for i in range(10)] == [.01] * 10
    for step in [-1, 10, True, .5]:
        with pytest.raises(ValueError):
            schedule.rate(step)
    assert LearningRateSchedule(.01, 1, 'warmup_cosine', 0, .1).rate(0) == .01


@pytest.mark.parametrize('changes', [{'base_lr': 0}, {'base_lr': float('nan')}, {'total_steps': True},
                                    {'warmup_steps': 10}, {'min_ratio': 0}, {'min_ratio': 2}, {'kind': 'unknown'}])
def test_invalid_schedule_configuration(changes):
    args = dict(base_lr=.01, total_steps=10, kind='warmup_cosine', warmup_steps=2, min_ratio=.1)
    args.update(changes)
    with pytest.raises(ValueError):
        LearningRateSchedule(**args)


@pytest.mark.parametrize('kind', [SGD, Adam])
def test_per_step_rate_never_mutates_base_config_or_invalid_updates(kind):
    p = Parameter(np.ones(1, np.float64))
    opt = kind([('p', p)], lr=.1)
    config = opt.config()
    p.accumulate_grad(np.ones(1))
    with pytest.raises(ValueError):
        opt.step(learning_rate=0.)
    assert opt.step_count == 0 and p.value[0] == 1
    opt.step(learning_rate=.05)
    assert p.value[0] == pytest.approx(.95, abs=1e-8) and opt.config() == config


def test_scheduled_accumulation_exact_checkpoint_resume(tmp_path):
    config = LMConfig(9, context_length=4, width=4, heads=2, seed=17)
    schedule = LearningRateSchedule(.003, 12, 'warmup_cosine', 3, .1)
    identity = {'fixture': 'schedule-resume', 'schedule': schedule.to_dict()}
    def runtime():
        m = TransformerLM(config)
        o = Adam(m.named_parameters(), lr=.003)
        r = np.random.default_rng(71)
        return m, o, r, Trainer(m, o, schedule=schedule)
    def advance(runtime, steps):
        model, opt, rng, trainer = runtime
        records = []
        for _ in range(steps):
            x = rng.integers(1, 9, (2, 4), dtype=np.int64)
            y = np.roll(x, -1, axis=1)
            mask = np.array([[0, 0, 1, 1], [0, 1, 1, 1]], bool)
            parts = [Batch(x[i:i+1], y[i:i+1], mask[i:i+1], (i,)) for i in range(2)]
            records.append(trainer.step_batches(parts))
        return records
    full = runtime()
    expected = advance(full, 12)
    part = runtime()
    first = advance(part, 5)
    path = tmp_path / 'resume.npz'
    save_checkpoint(path, *part[:3], identity=identity, progress={'completed_steps': 5})
    continued = runtime()
    progress = load_checkpoint(path, *continued[:3], expected_identity=identity)
    assert progress['completed_steps'] == 5
    assert first + advance(continued, 7) == expected
    for (name, p), (_, q) in zip(full[0].named_parameters(), continued[0].named_parameters()):
        np.testing.assert_array_equal(p.value, q.value, err_msg=name)
    for name, value in full[1].state_dict()['arrays'].items():
        np.testing.assert_array_equal(value, continued[1].state_dict()['arrays'][name])
    assert full[2].bit_generator.state == continued[2].bit_generator.state
    before = continued[0].state_dict()
    wrong = {**identity, 'schedule': replace(schedule, min_ratio=.2).to_dict()}
    with pytest.raises(ValueError, match='identity'):
        load_checkpoint(path, *continued[:3], expected_identity=wrong)
    for name, value in before.items():
        np.testing.assert_array_equal(value, continued[0].state_dict()[name])
    with pytest.raises(ValueError, match='budget'):
        advance(continued, 1)
