"""Experimental differentiable box-quality loss; production loss stays unchanged.

Adds an IoU regression term and uses detached predicted IoU as the positive
objectness target. The latter teaches confidence to rank well-localized boxes;
the explicit IoU term supplies the box-coordinate gradient.
"""
import numpy as np

from array_backend import to_numpy
from detectionLoss import DetectionLoss


class MapAlignedLoss(DetectionLoss):
    def __init__(self, *, iou_weight=1.0, **kwargs):
        super().__init__(**kwargs)
        if not np.isfinite(iou_weight) or iou_weight < 0:
            raise ValueError('iou_weight must be finite and nonnegative')
        self.iou_weight = float(iou_weight)

    def batch(self, predictions, samples, *, xp=np):
        metrics, gradient = super().batch(predictions, samples, xp=xp)
        pred = xp.asarray(predictions, dtype=np.float32)
        n, _, s, _ = pred.shape
        # The IoU-derived target is deliberately detached: it updates objectness
        # confidence, while the separate IoU loss updates box coordinates.
        quality = xp.zeros((n, s, s), dtype=np.float32)
        iou_gradient = xp.zeros((n, 4, s, s), dtype=np.float32)
        iou_loss = xp.zeros(n, dtype=xp.float64)
        positive = np.zeros((n, s, s), dtype=bool)
        for i, sample in enumerate(samples):
            assigned, _, boxes, _, _, h, w = self._assign(sample, s)
            rows, cols = np.where(assigned >= 0)
            if not len(rows):
                continue
            ids = assigned[rows, cols]
            truths = boxes[ids]
            gx0, gy0, gx1, gy1 = truths.T
            tcx = (gx0 + gx1) * (.5 / w)
            tcy = (gy0 + gy1) * (.5 / h)
            tw = (gx1 - gx0) / w
            th = (gy1 - gy0) / h

            x = pred[i, 1, rows, cols].astype(xp.float64)
            y = pred[i, 2, rows, cols].astype(xp.float64)
            raw_w = pred[i, 3, rows, cols].astype(xp.float64)
            raw_h = pred[i, 4, rows, cols].astype(xp.float64)
            pw, ph = xp.maximum(raw_w, 1e-6), xp.maximum(raw_h, 1e-6)
            pcx, pcy = (cols + x) / s, (rows + y) / s
            pl, pr = pcx - pw * .5, pcx + pw * .5
            pt, pb = pcy - ph * .5, pcy + ph * .5
            tl, tr = xp.asarray(tcx - tw * .5), xp.asarray(tcx + tw * .5)
            tt, tb = xp.asarray(tcy - th * .5), xp.asarray(tcy + th * .5)

            iw = xp.maximum(xp.minimum(pr, tr) - xp.maximum(pl, tl), 0.)
            ih = xp.maximum(xp.minimum(pb, tb) - xp.maximum(pt, tt), 0.)
            inter = iw * ih
            union = pw * ph + xp.asarray(tw * th) - inter
            iou = inter / xp.maximum(union, 1e-12)
            quality[i, rows, cols] = iou.astype(xp.float32)
            iou_loss[i] = (1. - iou).mean()

            # Piecewise analytic derivative of intersection-over-union.
            right_x = xp.where(pr < tr, 1., xp.where(pr == tr, .5, 0.))
            left_x = xp.where(pl > tl, 1., xp.where(pl == tl, .5, 0.))
            bottom_y = xp.where(pb < tb, 1., xp.where(pb == tb, .5, 0.))
            top_y = xp.where(pt > tt, 1., xp.where(pt == tt, .5, 0.))
            dw_dx = right_x - left_x
            dw_dwidth = .5 * (right_x + left_x)
            dh_dy = bottom_y - top_y
            dh_dheight = .5 * (bottom_y + top_y)
            di_dx, di_dy = dw_dx * ih, dh_dy * iw
            di_dw, di_dh = dw_dwidth * ih, dh_dheight * iw
            inv_union_sq = 1. / xp.maximum(union * union, 1e-24)
            d_iou_dx = (di_dx * union + inter * di_dx) * inv_union_sq
            d_iou_dy = (di_dy * union + inter * di_dy) * inv_union_sq
            d_iou_dw = (di_dw * union - inter * (ph - di_dw)) * inv_union_sq
            d_iou_dh = (di_dh * union - inter * (pw - di_dh)) * inv_union_sq
            count = max(len(rows), 1)
            iou_gradient[i, 0, rows, cols] = (-self.iou_weight * d_iou_dx / s / count).astype(xp.float32)
            iou_gradient[i, 1, rows, cols] = (-self.iou_weight * d_iou_dy / s / count).astype(xp.float32)
            iou_gradient[i, 2, rows, cols] = (-self.iou_weight * d_iou_dw / count * (raw_w > 1e-6)).astype(xp.float32)
            iou_gradient[i, 3, rows, cols] = (-self.iou_weight * d_iou_dh / count * (raw_h > 1e-6)).astype(xp.float32)
            positive[i, rows, cols] = True

        # Replace binary positive objectness targets with localization quality.
        pos = xp.asarray(positive, dtype=np.float32)
        ignored = xp.zeros_like(pos)
        for i, sample in enumerate(samples):
            assigned, ignore, *_ = self._assign(sample, s)
            ignored[i] = xp.asarray(ignore & (assigned < 0))
        weights = xp.where(pos > 0, self.positive_weight,
                           xp.where(ignored > 0, 0., self.negative_weight))
        logits = pred[:, 0]
        counts = xp.maximum(pos.sum((1, 2)) + (1. - pos - ignored).sum((1, 2)), 1.)
        obj_loss = (weights * (xp.logaddexp(0., logits) - quality * logits)).sum((1, 2)) / counts
        obj_grad = weights * (xp.exp(-xp.logaddexp(0., -logits)) - quality) / counts[:, None, None]

        iou_loss_cpu = to_numpy(iou_loss)
        obj_loss_cpu = to_numpy(obj_loss)
        for i, item in enumerate(metrics):
            item['reference_total'] = item['total']
            item['iou'] = float(iou_loss_cpu[i])
            item['objectness'] = float(obj_loss_cpu[i])
            item['total'] = (item['objectness'] + self.box_weight * item['box'] +
                             self.class_weight * item['classification'] +
                             self.iou_weight * item['iou'])
        gradient[:, 0] = obj_grad
        gradient[:, 1:5] += iou_gradient
        return metrics, gradient

    def __call__(self, predictions, sample):
        values, gradient = self.batch(np.asarray(predictions)[None], [sample], xp=np)
        return values[0], gradient[0]
