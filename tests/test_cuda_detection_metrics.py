import numpy as np
import pytest

from detection_metrics import VOCDetectionMetrics


@pytest.fixture(scope='module')
def cuda_metrics():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('No CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    from gpu_detection_metrics import CUDAVOCDetectionMetrics
    return cp, CUDAVOCDetectionMetrics


def compare(predictions, samples, cuda_metrics):
    cp, evaluator = cuda_metrics
    cpu, gpu = VOCDetectionMetrics(), evaluator()
    for prediction, sample in zip(predictions, samples, strict=True):
        cpu.update(prediction, sample)
    gpu.update_batch(cp.asarray(predictions), samples)
    assert gpu.summarize() == pytest.approx(cpu.summarize(), abs=1e-12)
    np.testing.assert_array_equal(gpu.positives, cpu.positives)
    for expected, actual in zip(cpu.results, gpu.results, strict=True):
        if expected:
            np.testing.assert_allclose(np.concatenate(actual), np.concatenate(expected), atol=1e-14)


@pytest.mark.parametrize('grid', [14, 28])
def test_random_batches_match_numpy(cuda_metrics, grid):
    rng = np.random.default_rng(92)
    predictions = rng.normal(size=(7, 25, grid, grid)).astype(np.float32)
    samples = []
    for i in range(7):
        boxes = rng.uniform(0, 32, (i, 4))
        boxes[:, 2:] += boxes[:, :2] + 1
        samples.append({'image': np.zeros((3, 64, 48), dtype=np.float32), 'boxes': boxes,
                        'labels': rng.integers(0, 20, i), 'difficult': rng.random(i) < .2})
    compare(predictions, samples, cuda_metrics)


def test_ties_duplicates_difficult_and_iou_half(cuda_metrics):
    predictions = np.zeros((3, 7, 2, 2), dtype=np.float32)
    for row in range(2):
        for col in range(2):
            predictions[:, 1, row, col] = 1 - col
            predictions[:, 2, row, col] = 1 - row
    predictions[:, 3:5] = .5  # Every cell predicts [2,2,6,6].
    samples = [
        {'image': np.zeros((3, 8, 8)), 'boxes': np.array([[2, 2, 6, 6]]), 'labels': [0]},
        {'image': np.zeros((3, 8, 8)), 'boxes': np.array([[2, 2, 6, 6]]),
         'labels': [0], 'difficult': [True]},
        {'image': np.zeros((3, 8, 8)), 'boxes': np.array([[2, 2, 4, 6]]), 'labels': [0]},
    ]
    compare(predictions, samples, cuda_metrics)


def test_all_invalid_boxes_and_empty_truth(cuda_metrics):
    predictions = np.zeros((1, 7, 2, 2), dtype=np.float32)
    sample = {'image': np.zeros((3, 8, 8)), 'boxes': np.empty((0, 4)),
              'labels': np.empty(0, dtype=int)}
    cp, evaluator = cuda_metrics
    gpu = evaluator()
    gpu.update_batch(cp.asarray(predictions), [sample])
    assert gpu.summarize() == {'map50': None}
    predictions[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='NaN'):
        gpu.update_batch(cp.asarray(predictions), [sample])


def test_cuda_validation_does_not_download_raw_predictions(cuda_metrics, monkeypatch):
    from trainer import validate_epoch
    from detectionLoss import DetectionLoss
    cp, evaluator = cuda_metrics

    class Model:
        xp = cp
        def forward(self, images, *, cache):
            raw = cp.zeros((len(images), 7, 1, 1), dtype=cp.float32)
            raw[:, 1:5] = .5
            return raw

    def forbidden(*args):
        raise AssertionError('Raw prediction download in trainer')

    monkeypatch.setattr('trainer.to_numpy', forbidden)
    sample = {'image': np.zeros((3, 8, 8), dtype=np.float32),
              'boxes': np.array([[2, 2, 6, 6]]), 'labels': np.array([0])}
    metrics = validate_epoch(Model(), [sample], DetectionLoss(num_classes=2), epoch=1,
                             limit=0, seed=42, log_every=0, detection_metrics=evaluator())
    assert metrics['map50'] == 1.
