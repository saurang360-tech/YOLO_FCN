import numpy as np
import pytest

from detectionLoss import DetectionLoss
from experiment_config import ExperimentConfig


def sample(kind='object'):
    return dict(image=np.zeros((3, 8, 8), np.float32),
                boxes=[] if kind == 'empty' else [[0, 0, 2, 2]],
                labels=[] if kind == 'empty' else [0],
                difficult=[] if kind == 'empty' else [kind == 'ignored'])


def test_objects_outweigh_all_background_and_grid_size_does_not_dilute():
    loss = DetectionLoss(num_classes=1, balance_objectness=True)
    for size in (2, 4, 8):
        metrics, grad = loss(np.zeros((6, size, size), np.float32), sample())
        assert metrics['objectness'] == pytest.approx(1.25 * np.log(2))
        assert abs(grad[0][grad[0] < 0].sum()) == pytest.approx(.5)
        assert grad[0][grad[0] > 0].sum() == pytest.approx(.125)
    assert ExperimentConfig.LOSS['balance_objectness'] is True


@pytest.mark.parametrize('kind', ['object', 'empty', 'ignored'])
def test_balanced_batch_parity_and_numeric_gradient(kind):
    loss = DetectionLoss(num_classes=1, balance_objectness=True)
    raw = np.random.default_rng(8).normal(size=(6, 2, 2)).astype(np.float32)
    metrics, grad = loss(raw, sample(kind))
    batched, batch_grad = loss.batch(raw[None], [sample(kind)])
    assert batched[0] == pytest.approx(metrics, rel=1e-6, abs=1e-6)
    np.testing.assert_allclose(batch_grad[0], grad, atol=1e-6)
    for row, col in np.ndindex(2, 2):
        plus, minus = raw.copy(), raw.copy()
        plus[0, row, col] += .002
        minus[0, row, col] -= .002
        numeric = (loss(plus, sample(kind))[0]['total'] -
                   loss(minus, sample(kind))[0]['total']) / .004
        assert grad[0, row, col] == pytest.approx(numeric, abs=2e-4)


def test_all_ignored_and_extreme_logits_are_finite():
    loss = DetectionLoss(num_classes=1, balance_objectness=True)
    raw = np.zeros((1, 6, 1, 1), np.float32)
    raw[:, 0] = 1000
    metrics, grad = loss.batch(raw, [sample('ignored')])
    assert metrics[0]['total'] == 0
    assert not grad.any()
    for kind in ('empty', 'object'):
        for logit in (-1000, 1000):
            raw[:, 0] = logit
            metrics, grad = loss.batch(raw, [sample(kind)])
            assert np.isfinite(metrics[0]['total'])
            assert np.isfinite(grad).all()
