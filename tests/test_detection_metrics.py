import csv

import numpy as np
import pytest

from detectionLoss import DetectionLoss
from detection_metrics import VOCDetectionMetrics, average_precision, match_detections
from trainer import append_metrics, validate_epoch


def test_difficult_duplicates_and_iou_boundary():
    truth = np.array([[0, 0, 4, 4], [4, 4, 8, 8]])
    detections = np.array([[4, 4, 8, 8], [0, 0, 2, 4], [0, 0, 4, 4], [1, 1, 2, 2]])
    matches = match_detections(detections, truth, np.array([False, True]))
    np.testing.assert_array_equal(matches, [-1, 1, 0, 0])


def test_ap_integrates_precision_envelope_over_recall():
    scores_and_matches = np.array([[.7, 1], [.8, 0], [.9, 1]])
    assert average_precision(scores_and_matches, 2) == pytest.approx(5 / 6)


def test_validation_decodes_predictions_and_writes_map(tmp_path):
    class Model:
        xp = np

        def forward(self, images, *, cache):
            assert not cache
            prediction = np.zeros((len(images), 7, 1, 1), dtype=np.float32)
            prediction[:, 1:5] = .5
            prediction[:, 5] = 1
            return prediction

    sample = {
        "image": np.zeros((3, 8, 8), dtype=np.float32),
        "boxes": np.array([[2, 2, 6, 6], [0, 0, 1, 1]], dtype=np.float32),
        "labels": np.array([0, 1]),
    }
    metrics = validate_epoch(Model(), [sample], DetectionLoss(num_classes=2, collision="largest"),
                             epoch=1, limit=0, seed=42, log_every=0,
                             detection_metrics=VOCDetectionMetrics())
    assert metrics["ap50_aeroplane"] == 1.
    assert metrics["ap50_bicycle"] == 0.
    assert "ap50_bird" not in metrics
    assert metrics["map50"] == .5

    path = tmp_path / "metrics.csv"
    append_metrics(path, 1, "train", {"total": 1.})
    append_metrics(path, 1, "val", metrics)
    with path.open(newline="", encoding="utf-8") as handle:
        training, validation = list(csv.DictReader(handle))
    assert training["map50"] == validation["ap50_bird"] == ""
    assert validation["map50"] == "0.5"
