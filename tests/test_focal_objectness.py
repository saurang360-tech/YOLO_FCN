import numpy as np
import pytest

from detectionLoss import DetectionLoss
from experiments.focal_objectness import FocalObjectnessLoss


def sample():
    return dict(image=np.zeros((3, 8, 8), np.float32),
                boxes=np.array([[0, 0, 4, 4], [4, 4, 8, 8]], np.float32),
                labels=np.array([0, 1]), difficult=np.array([False, True]))


@pytest.mark.parametrize('alpha,gamma', [(.25, 2), (.5, 2), (.5, 0)])
def test_focal_objectness_gradients_and_reference(alpha, gamma):
    raw = np.random.default_rng(5).normal(size=(7, 2, 2)).astype(np.float32)
    loss = FocalObjectnessLoss(alpha=alpha, gamma=gamma, num_classes=2)
    actual, grad = loss(raw, sample())
    reference, original_grad = DetectionLoss(num_classes=2)(raw, sample())
    assert actual['reference_total'] == pytest.approx(reference['total'], abs=1e-6)
    np.testing.assert_allclose(grad[1:], original_grad[1:], atol=1e-7)
    for row in range(2):
        for col in range(2):
            plus, minus = raw.copy(), raw.copy()
            plus[0, row, col] += .002
            minus[0, row, col] -= .002
            numeric = (loss(plus, sample())[0]['total'] -
                       loss(minus, sample())[0]['total']) / .004
            assert grad[0, row, col] == pytest.approx(numeric, abs=2e-4, rel=.005)
    assert grad[0, 1, 1] == 0  # Difficult-only cell is ignored.


def test_focal_handles_empty_images_extreme_logits_and_cuda_parity():
    empty = dict(image=np.zeros((3, 8, 8), np.float32), boxes=np.empty((0, 4)), labels=[])
    raw = np.zeros((2, 7, 2, 2), np.float32)
    raw[:, 0] = [[[-1000, 1000], [0, -1]], [[1000, -1000], [-1, 0]]]
    loss = FocalObjectnessLoss(num_classes=2)
    metrics, grad = loss.batch(raw, [sample(), empty])
    assert np.isfinite(grad).all()
    assert all(np.isfinite(m['total']) for m in metrics)
    cp = pytest.importorskip('cupy')
    gpu_metrics, gpu_grad = loss.batch(cp.asarray(raw), [sample(), empty], xp=cp)
    np.testing.assert_allclose(cp.asnumpy(gpu_grad), grad, rtol=2e-6, atol=1e-6)
    for a, b in zip(metrics, gpu_metrics):
        assert b == pytest.approx(a, rel=2e-6, abs=1e-6)


def test_focal_positive_and_negative_gradients_point_in_correct_direction():
    raw = np.zeros((7, 2, 2), np.float32)
    raw[0, 0, 0] = -5  # Missed object.
    raw[0, 0, 1] = -5  # Easy background.
    _, gradient = FocalObjectnessLoss(num_classes=2)(raw, sample())
    assert gradient[0, 0, 0] < 0
    assert gradient[0, 0, 1] > 0
    assert abs(gradient[0, 0, 0]) > 1000 * abs(gradient[0, 0, 1])


@pytest.mark.parametrize('empty', [False, True])
def test_balanced_bce_cpu_finite_difference(empty):
    from experiments.focal_objectness import BalancedObjectnessLoss
    s = sample()
    if empty:
        s = dict(image=np.zeros((3, 8, 8), np.float32), boxes=np.empty((0, 4)), labels=[])
    raw = np.random.default_rng(15).normal(size=(7, 2, 2)).astype(np.float32)
    loss = BalancedObjectnessLoss(alpha=.5, num_classes=2)
    metrics, grad = loss(raw, s)
    original, original_grad = DetectionLoss(num_classes=2)(raw, s)
    assert metrics['reference_total'] == pytest.approx(original['total'], abs=1e-6)
    np.testing.assert_allclose(grad[1:], original_grad[1:], atol=1e-7)
    for row in range(2):
        for col in range(2):
            plus, minus = raw.copy(), raw.copy()
            plus[0, row, col] += .002
            minus[0, row, col] -= .002
            numeric = (loss(plus, s)[0]['total']-loss(minus, s)[0]['total'])/.004
            assert grad[0, row, col] == pytest.approx(numeric, abs=2e-4, rel=.005)
