import numpy as np

from detectionLoss import DetectionLoss
from train_two_stage import phase_for_epoch, should_validate


def test_two_stage_alternates_equal_phases_and_waits_two_cycles_to_validate():
    assert [phase_for_epoch(epoch, 2, True) for epoch in range(1, 13)] == [
        "grid_class", "grid_class", "joint", "joint",
        "grid_class", "grid_class", "joint", "joint",
        "grid_class", "grid_class", "joint", "joint",
    ]
    assert [epoch for epoch in range(1, 13)
            if should_validate(epoch, 2, True, 5, 12)] == [8, 12]
    assert [epoch for epoch in range(1, 9)
            if should_validate(epoch, 2, False, 5, 8)] == [5, 8]


def test_grid_class_phase_has_zero_box_gradient_but_keeps_other_gradients():
    sample = {"image": np.zeros((3, 8, 8), dtype=np.float32),
              "boxes": np.array([[1, 1, 5, 5]], dtype=np.float32),
              "labels": np.array([1])}
    predictions = np.zeros((7, 2, 2), dtype=np.float32)
    metrics, gradient = DetectionLoss(num_classes=2, box_weight=0)(predictions, sample)
    assert metrics["box"] > 0  # Measured even when excluded from the objective.
    assert metrics["total"] == metrics["objectness"] + metrics["classification"]
    assert np.all(gradient[1:5] == 0)
    assert np.any(gradient[0] != 0)
    assert np.any(gradient[5:] != 0)
