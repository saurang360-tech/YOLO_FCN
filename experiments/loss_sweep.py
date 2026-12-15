"""Isolated small-network loss comparison. Never changes the main run.

Run each case as a separate process for concurrent GPU experiments:
    python -m experiments.loss_sweep --case baseline
    python -m experiments.loss_sweep --case focal_25
    python -m experiments.loss_sweep --case focal_50
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from array_backend import to_numpy
from detectionLoss import DetectionLoss
from detection_metrics import VOCDetectionMetrics, average_precision
from experiment_config import ExperimentConfig
from experiments.focal_objectness import FocalObjectnessLoss
from prediction_decoding import sigmoid
from trainer import make_network, save_checkpoint, split_indices
from vocDataset import VOCDataset


class SweepConfig:
    ROOT = ExperimentConfig.ROOT
    OUTPUT = ExperimentConfig.OUTPUT / 'small_loss_sweep'
    MODEL = ROOT / 'model_config_6layer.json'
    SEED = 42
    TRAIN_IMAGES = 1024
    VALIDATION_IMAGES = 512
    MEMORIZATION_IMAGES = 32
    MEMORIZATION_EPOCHS = 1000
    TRAIN_EPOCHS = 150
    MEMORIZATION_BATCH = 8
    TRAIN_BATCH = 16
    LEARNING_RATE = .001
    EVALUATE_EVERY = 10
    GPU_POOL_MIB = 768
    LOSS = dict(box_weight=5., class_weight=1., positive_weight=1.,
                negative_weight=.25, collision='largest')
    CASES = {'baseline': None, 'focal_25': .25, 'focal_50': .50}


def write_json(path, contents):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(contents, indent=2))
    temporary.replace(path)


def evaluate(model, samples, loss, detection_evaluator=None):
    """No augmentation; compute common reference loss as well as actual loss.

    Cell precision/recall is not end-to-end detection precision/recall. The
    latter is summarized separately by standard all-points VOC mAP@0.5.
    """
    evaluator = VOCDetectionMetrics() if detection_evaluator is None else detection_evaluator
    reference = DetectionLoss(**SweepConfig.LOSS)
    totals = {k: 0. for k in ['total', 'objectness', 'box', 'classification', 'reference_total']}
    positives, negatives, ious = [], [], []
    correct = assigned_count = 0
    for start in range(0, len(samples), SweepConfig.TRAIN_BATCH):
        batch = samples[start:start + SweepConfig.TRAIN_BATCH]
        prediction = model.forward(model.xp.asarray(np.stack([s['image'] for s in batch])), cache=False)
        if hasattr(evaluator, 'update_batch'):
            evaluator.update_batch(prediction, batch)
        raw = to_numpy(prediction)
        values, _ = loss.batch(raw, batch)
        grid = raw.shape[-1]
        for pred, sample, metrics in zip(raw, batch, values):
            if 'reference_total' not in metrics:
                metrics['reference_total'] = metrics['total']
            for key in totals:
                totals[key] += metrics[key] / len(samples)
            if not hasattr(evaluator, 'update_batch'):
                evaluator.update(pred, sample)
            cells, ignore, truth, labels, *_ = reference._assign(sample, grid)
            pos = cells >= 0
            rows, cols = np.where(pos)
            indices = cells[rows, cols]
            assigned_count += len(indices)
            correct += int((pred[5:, rows, cols].argmax(axis=0) == labels[indices]).sum())
            confidence = sigmoid(pred[0])
            positives.extend(confidence[pos])
            negatives.extend(confidence[~pos & ~ignore])
            h, w = sample['image'].shape[1:]
            x, y, width, height = pred[1:5, rows, cols]
            cx, cy = (cols + x) * w / grid, (rows + y) * h / grid
            boxes = np.stack([cx - width*w/2, cy - height*h/2,
                              cx + width*w/2, cy + height*h/2], axis=1)
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
            target = truth[indices]
            intersection = np.maximum(np.minimum(boxes[:, 2:], target[:, 2:]) -
                                      np.maximum(boxes[:, :2], target[:, :2]), 0).prod(axis=1)
            area = (np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1) +
                    (target[:, 2:] - target[:, :2]).prod(axis=1))
            ious.extend(intersection / np.maximum(area - intersection, 1e-12))
    pos, neg = np.asarray(positives), np.asarray(negatives)
    sorted_neg = np.sort(neg)
    auc = ((np.searchsorted(sorted_neg, pos, side='left') +
            np.searchsorted(sorted_neg, pos, side='right')) / 2).mean() / len(neg)
    object_ap = average_precision(np.column_stack([np.r_[pos, neg],
                                 np.r_[np.ones(len(pos)), np.zeros(len(neg))]]), len(pos))
    predictions = np.r_[pos >= .05, neg >= .05]
    tp = int((pos >= .05).sum())
    return dict(**totals, map50=evaluator.summarize()['map50'],
                class_accuracy=correct / assigned_count,
                box_mean_iou=float(np.mean(ious)),
                box_ge_05=float(np.mean(np.asarray(ious) >= .5)),
                objectness_auc=float(auc), objectness_ap=object_ap,
                objectness_positive_median=float(np.median(pos)),
                objectness_background_median=float(np.median(neg)),
                objectness_precision_05=tp / max(int(predictions.sum()), 1),
                objectness_recall_05=tp / len(pos))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=SweepConfig.CASES, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    import cupy as cp
    cp.get_default_memory_pool().set_limit(size=SweepConfig.GPU_POOL_MIB * 1024**2)
    config = json.loads(SweepConfig.MODEL.read_text())
    config.pop('augmentation', None)
    output = SweepConfig.OUTPUT / args.case
    output.mkdir(parents=True, exist_ok=True)
    dataset = VOCDataset(ExperimentConfig.DATASET, split='trainval',
                         image_size=tuple(config['input_shape'][1:]))
    train_ids, val_ids = split_indices(len(dataset), ExperimentConfig.TRAIN_FRACTION, SweepConfig.SEED)
    train_ids = train_ids[:SweepConfig.TRAIN_IMAGES]
    val_ids = val_ids[:SweepConfig.VALIDATION_IMAGES]
    if args.smoke:
        train_ids, val_ids = train_ids[:8], val_ids[:8]
    train = [dataset[int(i)] for i in train_ids]
    validation = [dataset[int(i)] for i in val_ids]
    alpha = SweepConfig.CASES[args.case]
    loss = (DetectionLoss(**SweepConfig.LOSS) if alpha is None else
            FocalObjectnessLoss(alpha=alpha, gamma=2, **SweepConfig.LOSS))
    report = dict(case=args.case, alpha=alpha, gamma=None if alpha is None else 2,
                  model_config=config, seed=SweepConfig.SEED,
                  learning_rate=SweepConfig.LEARNING_RATE,
                  augmentation=False, weight_decay=0, rollback=False,
                  train_indices=train_ids.tolist(), validation_indices=val_ids.tolist(),
                  smoke=args.smoke, stages={})
    started = time.monotonic()
    for stage in ['memorization', 'holdout']:
        # Reset to identical fresh weights for each stage and every case.
        model = make_network(config, SweepConfig.SEED, device='cuda')
        training = train[:SweepConfig.MEMORIZATION_IMAGES] if stage == 'memorization' else train
        evaluation = training if stage == 'memorization' else validation
        batch_size = SweepConfig.MEMORIZATION_BATCH if stage == 'memorization' else SweepConfig.TRAIN_BATCH
        epochs = SweepConfig.MEMORIZATION_EPOCHS if stage == 'memorization' else SweepConfig.TRAIN_EPOCHS
        if args.smoke:
            epochs = 2
        images = cp.asarray(np.stack([sample['image'] for sample in training]))
        rng = np.random.default_rng(SweepConfig.SEED)
        records = []
        report['stages'][stage] = records
        best_map = -1.
        for epoch in range(epochs + 1):
            if epoch == 0 or epoch == epochs or epoch % (100 if stage == 'memorization' else SweepConfig.EVALUATE_EVERY) == 0:
                result = dict(epoch=epoch, elapsed_seconds=time.monotonic()-started,
                              **evaluate(model, evaluation, loss))
                records.append(result)
                report['gpu_pool_reserved_mib'] = cp.get_default_memory_pool().total_bytes() / 1024**2
                write_json(output / ('smoke.json' if args.smoke else 'results.json'), report)
                print(args.case, stage, json.dumps(result), flush=True)
                if stage == 'holdout' and not args.smoke and result['map50'] > best_map:
                    best_map = result['map50']
                    save_checkpoint(output/'best_map.npz', model, config, SweepConfig.LOSS,
                                    epoch, SweepConfig.SEED,
                                    training_options={'experimental_loss': args.case})
            if epoch == epochs:
                break
            order = rng.permutation(len(training))
            for start in range(0, len(training), batch_size):
                indices = order[start:start + batch_size]
                batch = [training[int(i)] for i in indices]
                model.zero_grad()
                raw = model.forward(images[indices])
                metrics, gradient = loss.batch(raw, batch, xp=cp)
                if not all(np.isfinite(m['total']) for m in metrics) or not bool(cp.isfinite(gradient).all()):
                    raise FloatingPointError('Nonfinite experimental loss/gradient')
                model.backward(gradient / len(batch), input_gradient=False)
                model.step(SweepConfig.LEARNING_RATE)
        del images, model
        cp.get_default_memory_pool().free_all_blocks()
    print('DONE', args.case, flush=True)


if __name__ == '__main__':
    main()
