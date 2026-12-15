import numpy as np
import pytest

from experiments.adaptive_swarm import AdaptiveSwarm
from experiments.map_aligned_loss import MapAlignedLoss


def sample():
    return dict(image=np.zeros((3, 8, 8), np.float32),
                boxes=np.array([[2, 2, 6, 6]], np.float32),
                labels=np.array([0]), difficult=np.array([False]))


def test_iou_term_gradient_matches_finite_difference():
    loss = MapAlignedLoss(num_classes=2, collision='largest', iou_weight=1.0)
    raw = np.zeros((7, 1, 1), np.float32)
    raw[1:5, 0, 0] = [.50, .50, .50, .50]
    metrics, gradient = loss(raw, sample())
    assert metrics['iou'] == pytest.approx(0.0, abs=1e-7)
    for channel in range(1, 5):
        plus, minus = raw.copy(), raw.copy()
        plus[channel, 0, 0] += 1e-3
        minus[channel, 0, 0] -= 1e-3
        numerical = (loss(plus, sample())[0]['iou'] - loss(minus, sample())[0]['iou']) / 2e-3
        assert gradient[channel, 0, 0] == pytest.approx(numerical, abs=2e-3, rel=2e-2)


def test_quality_objectness_and_iou_are_finite_for_bad_boxes():
    loss = MapAlignedLoss(num_classes=2, collision='largest')
    raw = np.zeros((7, 1, 1), np.float32)
    raw[1:5, 0, 0] = [0., 0., -1., -1.]
    metrics, gradient = loss(raw, sample())
    assert np.isfinite(gradient).all()
    assert np.isfinite(metrics['total'])
    assert metrics['iou'] > 0


def test_adaptive_schedule_responds_to_validation_not_epoch_count():
    control = AdaptiveSwarm()
    initial = control.observe(.01, 2.0)
    assert initial['learning_rate'] == .03
    assert initial['noise_strength'] < .15
    control.observe(.01, 2.1)
    plateau = control.observe(.01, 2.2)
    assert plateau['learning_rate'] == .015
    assert plateau['noise_strength'] > initial['noise_strength']
    # No elapsed-time input exists; repeated progress keeps the current rate.
    improving = control.observe(.02, 2.3)
    assert improving['learning_rate'] == .015
    assert improving['action'] == 'progress'
