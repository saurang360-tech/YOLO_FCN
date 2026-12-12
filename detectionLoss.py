"""CPU-only YOLO-style loss for one image, using the existing (25,S,S) FCN.

No separate target-encoder class: VOC annotations are assigned to grid cells
inside DetectionLoss. Predictions are RAW logits for objectness/classes and
RAW normalized xywh values for boxes (linear final layer).

Box convention: (x,y) are offsets within the assigned cell in [0,1];
(width,height) are fractions of the entire image. VOC inputs are absolute
pixel xyxy for the *loaded/resized* image.
"""

import numpy as np


class DetectionLoss:
    def __init__(self, num_classes=20, box_weight=5.0, class_weight=1.0,
                 positive_weight=1.0, negative_weight=0.25,
                 collision='error'):
        """collision='error' rejects multiple box centers in a single grid cell;
        collision='largest' keeps the largest box (and reports dropped count).
        Difficult VOC objects are ignored: their cells receive no loss unless
        another non-difficult object is assigned to that cell.
        """
        if num_classes < 1 or min(box_weight, class_weight,
                                  positive_weight, negative_weight) < 0:
            raise ValueError('Invalid class count or loss weight')
        if collision not in ('error', 'largest'):
            raise ValueError("collision must be 'error' or 'largest'")
        self.num_classes = int(num_classes)
        self.box_weight = float(box_weight)
        self.class_weight = float(class_weight)
        self.positive_weight = float(positive_weight)
        self.negative_weight = float(negative_weight)
        self.collision = collision

    @staticmethod
    def _sigmoid(x):
        # logaddexp is stable for extreme logits.
        return np.exp(-np.logaddexp(0.0, -x))

    def __call__(self, predictions, sample):
        """Return (losses_dict, dL_d_predictions) for ONE image.

        sample is the dict returned by VOCDataset, with keys:
        image: (3,H,W), boxes: (N,4) xyxy in image pixels, labels: (N,),
        and optionally difficult: (N,) bool. Never modifies sample.
        """
        pred = np.asarray(predictions, dtype=np.float32)
        if pred.ndim != 3 or pred.shape[0] != 5 + self.num_classes or pred.shape[1] != pred.shape[2]:
            raise ValueError(f'Expected ({5+self.num_classes},S,S), got {pred.shape}')
        if not np.isfinite(pred).all():
            raise ValueError('Nonfinite predictions')
        s = pred.shape[1]
        image = sample['image']
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError('Expected RGB (3,H,W) sample')
        h, w = image.shape[1:]
        boxes = np.asarray(sample['boxes'], dtype=np.float32).reshape(-1, 4)
        labels = np.asarray(sample['labels'], dtype=np.int64).reshape(-1)
        difficult = np.asarray(sample.get('difficult', np.zeros(len(boxes), dtype=bool)), dtype=bool).reshape(-1)
        if len(boxes) != len(labels) or len(difficult) != len(boxes):
            raise ValueError('Boxes, labels, difficult must have equal length')
        if ((labels < 0) | (labels >= self.num_classes)).any():
            raise ValueError('Class label out of range')
        if not np.isfinite(boxes).all() or (boxes[:, 0] < 0).any() or (boxes[:, 1] < 0).any() or (boxes[:, 2] > w).any() or (boxes[:, 3] > h).any() or (boxes[:, 2] <= boxes[:, 0]).any() or (boxes[:, 3] <= boxes[:, 1]).any():
            raise ValueError('Invalid pixel bounding boxes')

        # Record one training object per cell and track difficult objects separately.
        assigned = np.full((s, s), -1, dtype=np.int64)
        ignore = np.zeros((s, s), dtype=bool)
        areas = np.zeros((s, s), dtype=np.float32)
        dropped = 0
        for idx, (x0, y0, x1, y1) in enumerate(boxes):
            cx = ((float(x0) + float(x1)) / 2) / w
            cy = ((float(y0) + float(y1)) / 2) / h
            col = min(int(cx * s), s - 1)
            row = min(int(cy * s), s - 1)
            if difficult[idx]:
                ignore[row, col] = True
                continue
            area = (x1-x0)*(y1-y0)
            if assigned[row, col] >= 0:
                if self.collision == 'error':
                    raise ValueError(f'Multiple object centers in grid cell (row={row}, col={col}) for S={s}; choose a larger grid or collision="largest"')
                dropped += 1
                if area <= areas[row, col]:
                    continue
            assigned[row, col] = idx
            areas[row, col] = area

        positive = assigned >= 0
        negative = ~positive & ~ignore
        npos = int(positive.sum())
        nneg = int(negative.sum())
        # Normalize objectness by the count of contributing cells, so S changes
        # don't automatically multiply the scale of the loss.
        nobj = max(npos + nneg, 1)
        grad = np.zeros_like(pred)
        obj_logits = pred[0]
        targets = positive.astype(np.float32)
        weights = np.where(positive, self.positive_weight, self.negative_weight).astype(np.float32)
        ignored = ~positive & ignore
        weights[ignored] = 0.0
        obj_loss = float((weights * (np.logaddexp(0.0, obj_logits) - targets * obj_logits)).sum() / nobj)
        grad[0] = weights * (self._sigmoid(obj_logits) - targets) / nobj

        box_loss = 0.0
        class_loss = 0.0
        if npos:
            scale = 1.0 / npos
            for row, col in zip(*np.nonzero(positive)):
                idx = assigned[row, col]
                x0, y0, x1, y1 = map(float, boxes[idx])
                target_xywh = np.array([
                    ((x0+x1)*0.5/w)*s - col,
                    ((y0+y1)*0.5/h)*s - row,
                    (x1-x0)/w,
                    (y1-y0)/h,
                ], dtype=np.float32)
                delta = pred[1:5, row, col] - target_xywh
                box_loss += 0.5 * float(np.dot(delta, delta)) * scale
                grad[1:5, row, col] = (self.box_weight * scale) * delta

                logits = pred[5:, row, col].astype(np.float64)
                shifted = logits - logits.max()
                exp = np.exp(shifted)
                probs = exp / exp.sum()
                label = labels[idx]
                class_loss += -float(np.log(max(probs[label], 1e-300))) * scale
                probs[label] -= 1
                grad[5:, row, col] = self.class_weight * scale * probs

        total = obj_loss + self.box_weight * box_loss + self.class_weight * class_loss
        metrics = {'total': float(total), 'objectness': obj_loss,
                   'box': float(box_loss), 'classification': float(class_loss),
                   'positives': npos, 'negatives': nneg,
                   'ignored_cells': int(ignored.sum()),
                   'dropped_collisions': dropped}
        return metrics, grad
