"""VOC-style all-points detection AP at IoU 0.5."""

import numpy as np

from prediction_decoding import decode_candidates
from vocDataset import VOC_CLASSES


AP_COLUMNS = tuple(f"ap50_{name}" for name in VOC_CLASSES)
DETECTION_COLUMNS = ("map50", *AP_COLUMNS)


def average_precision(scores_and_matches, positives):
    """Integrate the interpolated precision envelope over recall."""
    order = np.argsort(-scores_and_matches[:, 0], kind="stable")
    true_positives = np.cumsum(scores_and_matches[order, 1])
    recall = np.r_[0., true_positives / positives, 1.]
    precision = np.r_[0., true_positives / np.arange(1, len(order) + 1), 0.]
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.dot(np.diff(recall), envelope[1:]))


def match_detections(boxes, truth, difficult):
    """Mark each ranked detection as true (1), false (0), or ignored (-1)."""
    matches = np.zeros(len(boxes), dtype=np.int8)
    if not len(truth) or not len(boxes):
        return matches
    top_left = np.maximum(boxes[:, None, :2], truth[None, :, :2])
    bottom_right = np.minimum(boxes[:, None, 2:], truth[None, :, 2:])
    intersections = np.maximum(bottom_right - top_left, 0).prod(axis=2)
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    truth_areas = (truth[:, 2:] - truth[:, :2]).prod(axis=1)
    iou = intersections / (areas[:, None] + truth_areas - intersections)
    best = iou.argmax(axis=1)
    claimed = np.zeros(len(truth), dtype=bool)
    for index in np.flatnonzero(iou[np.arange(len(boxes)), best] >= .5):
        target = best[index]
        if difficult[target]:
            matches[index] = -1
        elif not claimed[target]:
            matches[index] = 1
            claimed[target] = True
    return matches


class VOCDetectionMetrics:
    def __init__(self):
        self.positives = np.zeros(len(VOC_CLASSES), dtype=np.int64)
        self.results = [[] for _ in VOC_CLASSES]

    def update(self, prediction, sample):
        boxes, labels, scores, *_ = decode_candidates(prediction, sample["image"].shape[1:])
        truth = np.asarray(sample["boxes"]).reshape(-1, 4)
        truth_labels = np.asarray(sample["labels"], dtype=np.int64)
        difficult = np.asarray(sample.get("difficult", np.zeros(len(truth), dtype=bool)), dtype=bool)
        self.positives += np.bincount(truth_labels[~difficult], minlength=len(VOC_CLASSES))
        # Matching is image-local. Keep only scores and outcomes for global AP ranking.
        for label in np.unique(labels):
            if label >= len(VOC_CLASSES):
                continue
            predicted = labels == label
            annotated = truth_labels == label
            matches = match_detections(boxes[predicted], truth[annotated], difficult[annotated])
            keep = matches >= 0
            if keep.any():
                self.results[label].append(np.column_stack((scores[predicted][keep], matches[keep])))

    def summarize(self):
        metrics = {}
        for key, positives, results in zip(AP_COLUMNS, self.positives, self.results, strict=True):
            if positives:
                metrics[key] = average_precision(np.concatenate(results), positives) if results else 0.
        return {"map50": float(np.mean(list(metrics.values()))) if metrics else None, **metrics}
