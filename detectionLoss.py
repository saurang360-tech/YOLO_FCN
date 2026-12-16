"""CPU-only YOLO-style loss for one image, using the existing (25,S,S) FCN.

No separate target-encoder class: VOC annotations are assigned to grid cells
inside DetectionLoss. Predictions are RAW logits for objectness/classes and
RAW normalized xywh values for boxes (linear final layer).

Box convention: (x,y) are offsets within the assigned cell in [0,1];
(width,height) are fractions of the entire image. VOC inputs are absolute
pixel xyxy for the *loaded/resized* image.
"""

import numpy as np

from array_backend import to_numpy


class DetectionLoss:
    def __init__(self, num_classes=20, box_weight=5.0, class_weight=1.0,
                 positive_weight=1.0, negative_weight=0.25,
                 collision='error', balance_objectness=False):
        """collision='error' rejects multiple box centers in a single grid cell;
        collision='largest' keeps the largest box (and reports dropped count).
        balance_objectness=True averages positive and negative objectness
        separately, so abundant background cannot dilute the object signal.
        positive_weight and negative_weight then weight the two group means.
        False preserves the legacy mean over all contributing cells.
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
        self.balance_objectness = bool(balance_objectness)

    @staticmethod
    def _sigmoid(x):
        # logaddexp is stable for extreme logits.
        return np.exp(-np.logaddexp(0.0, -x))

    def _assign(self, sample, s):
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
        return assigned, ignore, boxes, labels, dropped, h, w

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
        assigned, ignore, boxes, labels, dropped, h, w = self._assign(sample, s)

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
        if self.balance_objectness:
            weights = np.where(positive, self.positive_weight / max(npos, 1),
                               self.negative_weight / max(nneg, 1)).astype(np.float32)
            nobj = 1
        ignored = ~positive & ignore
        weights[ignored] = 0.0
        obj_loss = float((weights * (np.logaddexp(0.0, obj_logits) - targets * obj_logits)).sum() / nobj)
        grad[0] = weights * (self._sigmoid(obj_logits) - targets) / nobj

        box_loss = 0.0
        class_loss = 0.0
        class_errors = 0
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
                class_errors += int(np.argmax(logits) != labels[idx])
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
                   'class_errors': class_errors,
                   'positives': npos, 'negatives': nneg,
                   'ignored_cells': int(ignored.sum()),
                   'dropped_collisions': dropped}
        return metrics, grad

    def batch(self, predictions, samples, *, xp=np):
        """Compute all image losses and gradients on the model's array backend."""
        pred = xp.asarray(predictions, dtype=np.float32)
        if pred.ndim != 4 or pred.shape[0] != len(samples) or pred.shape[1] != 5 + self.num_classes or pred.shape[2] != pred.shape[3]:
            raise ValueError('Expected (N,5+classes,S,S) predictions and N samples')
        if not bool(xp.isfinite(pred).all()):
            raise ValueError('Nonfinite predictions')
        n, _, s, _ = pred.shape
        positive = np.zeros((n, s, s), dtype=bool)
        weights = np.zeros((n, s, s), dtype=np.float32)
        box_target = np.zeros((n, 4, s, s), dtype=np.float32)
        class_target = np.zeros((n, s, s), dtype=np.int32)
        npos = np.zeros(n, dtype=np.float32)
        nneg = np.zeros(n, dtype=np.float32)
        ignored_counts = np.zeros(n, dtype=np.float32)
        dropped_counts = np.zeros(n, dtype=np.float32)
        for i, sample in enumerate(samples):
            assigned, ignore, boxes, labels, dropped, h, w = self._assign(sample, s)
            pos = assigned >= 0
            neg = ~pos & ~ignore
            ignored = ~pos & ignore
            positive[i] = pos
            weights[i] = np.where(pos, self.positive_weight, self.negative_weight)
            if self.balance_objectness:
                weights[i] = np.where(pos, self.positive_weight / max(int(pos.sum()), 1),
                                      self.negative_weight / max(int(neg.sum()), 1))
            weights[i, ignored] = 0
            npos[i], nneg[i] = pos.sum(), neg.sum()
            ignored_counts[i], dropped_counts[i] = ignored.sum(), dropped
            for row, col in zip(*np.nonzero(pos)):
                idx = assigned[row, col]
                x0, y0, x1, y1 = map(float, boxes[idx])
                box_target[i, :, row, col] = (
                    ((x0+x1)*0.5/w)*s - col,
                    ((y0+y1)*0.5/h)*s - row,
                    (x1-x0)/w,
                    (y1-y0)/h,
                )
                class_target[i, row, col] = labels[idx]

        pos = xp.asarray(positive, dtype=np.float32)
        weight = xp.asarray(weights)
        target_box = xp.asarray(box_target)
        target_class = xp.asarray(class_target)
        pos_count = xp.asarray(np.maximum(npos, 1))
        obj_count = xp.asarray(np.maximum(npos + nneg, 1))
        if self.balance_objectness:
            obj_count = xp.ones_like(obj_count)
        obj_logits = pred[:, 0]
        obj_loss = (weight * (xp.logaddexp(0., obj_logits) - pos * obj_logits)).sum(axis=(1, 2)) / obj_count
        grad_obj = weight * (xp.exp(-xp.logaddexp(0., -obj_logits)) - pos) / obj_count[:, None, None]

        delta = pred[:, 1:5] - target_box
        box_loss = (0.5 * (delta * delta * pos[:, None]).sum(axis=(1, 2, 3))) / pos_count
        grad_box = self.box_weight * delta * pos[:, None] / pos_count[:, None, None, None]

        logits = pred[:, 5:]
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = xp.exp(shifted)
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        log_probabilities = shifted - xp.log(exp.sum(axis=1, keepdims=True))
        correct_log_probability = xp.take_along_axis(log_probabilities, target_class[:, None], axis=1)[:, 0]
        class_loss = -(correct_log_probability * pos).sum(axis=(1, 2)) / pos_count
        one_hot = (xp.arange(self.num_classes)[None, :, None, None] == target_class[:, None])
        grad_class = self.class_weight * (probabilities - one_hot) * pos[:, None] / pos_count[:, None, None, None]
        class_errors = ((logits.argmax(axis=1) != target_class) * pos).sum(axis=(1, 2))

        grad = xp.concatenate((grad_obj[:, None], grad_box, grad_class), axis=1)
        total = obj_loss + self.box_weight * box_loss + self.class_weight * class_loss
        columns = to_numpy(xp.stack((total, obj_loss, box_loss, class_loss, class_errors), axis=1))
        metrics = []
        for i in range(n):
            metrics.append({
                'total': float(columns[i, 0]), 'objectness': float(columns[i, 1]),
                'box': float(columns[i, 2]), 'classification': float(columns[i, 3]),
                'class_errors': int(columns[i, 4]), 'positives': int(npos[i]),
                'negatives': int(nneg[i]), 'ignored_cells': int(ignored_counts[i]),
                'dropped_collisions': int(dropped_counts[i]),
            })
        return metrics, grad
