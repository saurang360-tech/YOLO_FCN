"""AI-developed CUDA VOC evaluator; detection_metrics.py is the CPU reference.

Decode and match complete batches on device. Only compact scores, class IDs,
and match outcomes cross to the CPU for the unchanged global AP calculation.
The evaluator uses float64 geometry/scoring, stable ordering, and no NMS,
matching the reference's conventions.
"""

import numpy as np
import cupy as cp

from detection_metrics import VOCDetectionMetrics
from vocDataset import VOC_CLASSES


_MATCH = cp.RawKernel(r'''
extern "C" __global__ void match_voc(
    const double* boxes, const int* labels, const bool* valid,
    const double* truth, const int* truth_labels, const bool* difficult,
    const int* counts, int* claimed, signed char* matches,
    int n, int k, int g, int classes) {
    int job = blockIdx.x * blockDim.x + threadIdx.x;
    if (job >= n * classes) return;
    int image = job / classes, label = job % classes;
    for (int p = 0; p < k; ++p) {
        int d = image * k + p;
        if (!valid[d] || labels[d] != label) continue;
        const double* b = boxes + d * 4;
        int best = -1;
        double best_iou = -1.0;
        for (int q = 0; q < counts[image]; ++q) {
            int target = image * g + q;
            if (truth_labels[target] != label) continue;
            const double* t = truth + target * 4;
            double iw = fmax(0.0, fmin(b[2], t[2]) - fmax(b[0], t[0]));
            double ih = fmax(0.0, fmin(b[3], t[3]) - fmax(b[1], t[1]));
            double inter = iw * ih;
            double area = (b[2]-b[0]) * (b[3]-b[1]);
            double ta = (t[2]-t[0]) * (t[3]-t[1]);
            double iou = inter / (area + ta - inter);
            if (iou > best_iou) { best_iou = iou; best = target; }
        }
        signed char result = 0;
        if (best >= 0 && best_iou >= 0.5) {
            if (difficult[best]) result = -1;
            else if (!claimed[best]) { result = 1; claimed[best] = 1; }
        }
        matches[d] = result;
    }
}
''', 'match_voc', options=('--fmad=false',))


class CUDAVOCDetectionMetrics(VOCDetectionMetrics):
    def update(self, prediction, sample):
        self.update_batch(cp.asarray(prediction)[None], [sample])

    def update_batch(self, predictions, samples):
        raw = cp.asarray(predictions)
        if (raw.ndim != 4 or raw.shape[1] < 6 or raw.shape[2] != raw.shape[3]
                or raw.shape[0] != len(samples)):
            raise ValueError('Expected (N, 5 + C, S, S) predictions and N samples')
        if not bool(cp.isfinite(raw).all()):
            raise ValueError('Predictions contain NaN or infinity')
        n, _, s, _ = raw.shape
        if not n:
            return
        sizes = np.array([sample['image'].shape[1:] for sample in samples])
        if np.any(sizes <= 0):
            raise ValueError('Invalid image size')
        raw = raw.astype(cp.float64)
        logits = raw[:, 5:] - raw[:, 5:].max(axis=1, keepdims=True)
        exp = cp.exp(logits)
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        labels = probabilities.argmax(axis=1).reshape(n, -1).astype(cp.int32)
        scores = (cp.exp(-cp.logaddexp(0., -raw[:, 0])) * probabilities.max(axis=1)).reshape(n, -1)
        # CuPy argsort is stable: equal scores preserve row-major cell order.
        order = cp.argsort(-scores, axis=1)
        batch = cp.arange(n)[:, None]
        scores, labels = scores[batch, order], labels[batch, order]
        h = cp.asarray(sizes[:, 0], dtype=cp.float64)[:, None, None]
        w = cp.asarray(sizes[:, 1], dtype=cp.float64)[:, None, None]
        rows, cols = cp.indices((s, s), dtype=cp.float64)
        cx, cy = (cols + raw[:, 1]) * w / s, (rows + raw[:, 2]) * h / s
        hw, hh = raw[:, 3] * w / 2, raw[:, 4] * h / 2
        x0, x1 = cp.minimum(cp.maximum(cx - hw, 0), w), cp.minimum(cp.maximum(cx + hw, 0), w)
        y0, y1 = cp.minimum(cp.maximum(cy - hh, 0), h), cp.minimum(cp.maximum(cy + hh, 0), h)
        boxes = cp.stack((x0, y0, x1, y1), axis=-1).reshape(n, s*s, 4)[batch, order]
        valid = (boxes[..., 2] > boxes[..., 0]) & (boxes[..., 3] > boxes[..., 1])

        counts = np.array([len(sample['boxes']) for sample in samples], dtype=np.int32)
        g = max(1, int(counts.max()))
        truth = np.zeros((n, g, 4), dtype=np.float64)
        truth_labels = np.full((n, g), -1, dtype=np.int32)
        difficult = np.zeros((n, g), dtype=bool)
        for i, sample in enumerate(samples):
            count = counts[i]
            truth[i, :count] = np.asarray(sample['boxes']).reshape(-1, 4)
            truth_labels[i, :count] = sample['labels']
            difficult[i, :count] = sample.get('difficult', False)
            self.positives += np.bincount(truth_labels[i, :count][~difficult[i, :count]],
                                          minlength=len(VOC_CLASSES))
        matches = cp.full((n, s*s), -1, dtype=cp.int8)
        claimed = cp.zeros((n, g), dtype=cp.int32)
        _MATCH(((n * len(VOC_CLASSES) + 127) // 128,), (128,),
               (boxes, labels, valid, cp.asarray(truth), cp.asarray(truth_labels),
                cp.asarray(difficult), cp.asarray(counts), claimed, matches,
                n, s*s, g, len(VOC_CLASSES)))
        keep = valid & (matches >= 0)
        compact = cp.asnumpy(cp.stack((scores[keep], matches[keep], labels[keep]), axis=1))
        for label in np.unique(compact[:, 2]).astype(int):
            if label < len(VOC_CLASSES):
                self.results[label].append(compact[compact[:, 2] == label, :2])
