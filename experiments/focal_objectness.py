"""Experimental focal objectness; the production CPU reference is unchanged.

Only the objectness term is replaced. Sum focal terms per image and normalize
by its positive-cell count (at least one), following RetinaNet's reduction.
This is not used by trainer.py until an experiment is explicitly promoted.
"""
import math

import numpy as np

from array_backend import to_numpy
from detectionLoss import DetectionLoss


class FocalObjectnessLoss(DetectionLoss):
    def __init__(self, *, alpha=.25, gamma=2., **kwargs):
        super().__init__(**kwargs)
        if not math.isfinite(alpha) or not 0 < alpha < 1:
            raise ValueError('alpha must be between zero and one')
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError('gamma must be finite and nonnegative')
        self.alpha, self.gamma = alpha, gamma

    def batch(self, predictions, samples, *, xp=np):
        metrics, grad = super().batch(predictions, samples, xp=xp)
        pred = xp.asarray(predictions, dtype=np.float32)
        masks, valid = [], []
        for sample in samples:
            assigned, ignore, *_ = self._assign(sample, pred.shape[-1])
            positive = assigned >= 0
            masks.append(positive)
            valid.append(positive | ~ignore)
        pos = xp.asarray(np.array(masks), dtype=np.float32)
        valid = xp.asarray(np.array(valid), dtype=np.float32)
        sign = 2 * pos - 1
        signed_logits = sign * pred[:, 0]
        # Work in log space: stable even for logits of magnitude 1000.
        log_pt = -xp.logaddexp(0., -signed_logits)
        log_one_minus_pt = -xp.logaddexp(0., signed_logits)
        pt = xp.exp(log_pt)
        one_minus_pt = xp.exp(log_one_minus_pt)
        focus = xp.exp(self.gamma * log_one_minus_pt)
        weight = (self.alpha * pos + (1 - self.alpha) * (1 - pos)) * valid
        denominator = xp.maximum(pos.sum(axis=(1, 2)), 1)
        focal = -(weight * focus * log_pt).sum(axis=(1, 2)) / denominator
        # Full derivative includes the derivative of the focusing factor.
        grad[:, 0] = (weight * sign * focus *
                      (self.gamma * pt * log_pt - one_minus_pt) /
                      denominator[:, None, None])
        for metric, value in zip(metrics, to_numpy(focal)):
            metric['reference_total'] = metric['total']
            metric['objectness'] = float(value)
            metric['total'] = (float(value) + self.box_weight * metric['box'] +
                               self.class_weight * metric['classification'])
        return metrics, grad

    def __call__(self, predictions, sample):
        metrics, grad = self.batch(np.asarray(predictions)[None], [sample])
        return metrics[0], grad[0]


class BalancedObjectnessLoss(DetectionLoss):
    """BCE with separately averaged positives/background, no focal factor."""
    def __init__(self, *, alpha=.5, **kwargs):
        super().__init__(**kwargs)
        if not math.isfinite(alpha) or not 0 < alpha < 1:
            raise ValueError('alpha must be between zero and one')
        self.alpha = alpha

    def batch(self, predictions, samples, *, xp=np):
        metrics, gradient = super().batch(predictions, samples, xp=xp)
        logits = xp.asarray(predictions, dtype=np.float32)[:, 0]
        positive, negative = [], []
        for sample in samples:
            assigned, ignore, *_ = self._assign(sample, logits.shape[-1])
            pos = assigned >= 0
            positive.append(pos)
            negative.append(~pos & ~ignore)
        pos, neg = xp.asarray(np.array(positive)), xp.asarray(np.array(negative))
        weight = (self.alpha * pos / xp.maximum(pos.sum((1, 2)), 1)[:, None, None] +
                  (1-self.alpha) * neg / xp.maximum(neg.sum((1, 2)), 1)[:, None, None])
        value = (weight * (xp.logaddexp(0., logits) - pos * logits)).sum((1, 2))
        gradient[:, 0] = weight * (xp.exp(-xp.logaddexp(0., -logits)) - pos)
        for metric, loss in zip(metrics, to_numpy(value)):
            metric['reference_total'] = metric['total']
            metric['objectness'] = float(loss)
            metric['total'] = float(loss) + self.box_weight*metric['box'] + self.class_weight*metric['classification']
        return metrics, gradient

    def __call__(self, predictions, sample):
        metrics, gradient = self.batch(np.asarray(predictions)[None], [sample])
        return metrics[0], gradient[0]
