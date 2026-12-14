"""Shared decoding for validation and the prediction viewer."""

import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return np.exp(-np.logaddexp(0., -z))


def decode_candidates(raw, image_size, *, threshold=0, max_candidates=None):
    """Return score-ranked boxes and their class, score, and grid arrays."""
    raw = np.asarray(raw)
    if raw.ndim != 3 or raw.shape[0] < 6 or raw.shape[1] != raw.shape[2]:
        raise ValueError("Expected (5 + C, S, S) prediction tensor")
    if not np.isfinite(raw).all():
        raise ValueError("Predictions contain NaN or infinity")
    h, w = image_size
    if h <= 0 or w <= 0 or not 0 <= threshold <= 1 or (max_candidates is not None and max_candidates <= 0):
        raise ValueError("Invalid size, threshold, or candidate limit")
    s = raw.shape[1]
    objectness = sigmoid(raw[0])
    logits = raw[5:].astype(np.float64)
    logits -= logits.max(axis=0, keepdims=True)
    e = np.exp(logits)
    probabilities = e / e.sum(axis=0, keepdims=True)
    classes = probabilities.argmax(axis=0)
    class_probs = probabilities.max(axis=0)
    confidence = objectness * class_probs

    flat_confidence = confidence.ravel()
    candidates = np.flatnonzero(flat_confidence >= threshold)
    # Stable sorting preserves row-major order for equal confidence scores.
    best = candidates[np.argsort(-flat_confidence[candidates], kind="stable")]
    rows, cols = np.divmod(best[:max_candidates], s)
    offset_x, offset_y, width, height = raw[1:5, rows, cols].astype(np.float64)
    cx = (cols + offset_x) * w / s
    cy = (rows + offset_y) * h / s
    half_w, half_h = width * w / 2, height * h / 2
    x0, x1 = np.clip([cx - half_w, cx + half_w], 0, w)
    y0, y1 = np.clip([cy - half_h, cy + half_h], 0, h)
    valid = (x1 > x0) & (y1 > y0)
    rows, cols = rows[valid], cols[valid]
    boxes = np.column_stack((x0[valid], y0[valid], x1[valid], y1[valid]))
    cells = (rows, cols)
    return boxes, classes[cells], confidence[cells], objectness[cells], class_probs[cells], rows, cols
