"""VOC2012 object detector trainer with optional CUDA acceleration.

Epoch-based run with a seeded 60/40 trainval split and 25-image batches:
    python trainer.py --epochs 5 --train-limit 0 --val-limit 0

New run using previously learned filters:
    python trainer.py --init-weights runs/voc_cpu/latest.npz --epochs 5

Continue an interrupted run:
    python trainer.py --resume runs/voc_cpu/latest.npz --epochs 5

Short smoke test:
    python trainer.py --epochs 1 --train-limit 4 --val-limit 2

`--epochs` is the number of additional *complete* epochs to attempt from the
saved epoch counter. Training stops only after the requested epochs finish.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

from augmentation import augment_sample, validate_augmentation
from array_backend import to_numpy
from detectionLoss import DetectionLoss
from experiment_config import ExperimentConfig as Experiment
from detection_metrics import DETECTION_COLUMNS, VOCDetectionMetrics
from layerStack import LayerStack
from rollback_training import RollbackState, compact_progress, kept_epoch, perturb_filters, write_events
from vocDataset import VOCDataset

DEFAULT_CONFIG = {
    "input_shape": [3, 128, 128], "grid_size": 14, "num_classes": 20,
    "architecture": [
        {"filter_groups": [{"count": 16, "kernel": 3, "stride": 1}],
         "activation": "relu", "pool": {"kernel": 2, "stride": 2}},
        {"filter_groups": [{"count": 32, "kernel": 3, "stride": 1}],
         "activation": "relu", "pool": {"kernel": 2, "stride": 2}},
        {"filter_groups": [{"count": 64, "kernel": 3, "stride": 2}],
         "activation": "relu", "pool": None},
        {"filter_groups": [{"count": 25, "kernel": 1, "stride": 1}],
         "activation": "linear", "pool": None},
    ],
}
LOSS_DEFAULTS = Experiment.LOSS

METRICS = ["total", "objectness", "box", "classification", "class_errors", "positives", "negatives",
           "ignored_cells", "dropped_collisions"]


def summarize_metrics(sums, count):
    result = {key: sums.get(key, 0.) / count for key in METRICS}
    result["class_error_pct"] = 100. * sums.get("class_errors", 0.) / sums["positives"] if sums.get("positives", 0.) else 0.
    return result


def validate_config(config):
    validate_augmentation(config.get("augmentation"))
    shape = config["input_shape"]
    if len(shape) != 3 or shape[0] != 3 or any(not isinstance(n, int) or n <= 0 for n in shape):
        raise ValueError("input_shape must be [3, height, width] with positive integers")
    if (config.get("augmentation") or {}).get("rotation_prob", 0) and shape[1] != shape[2]:
        raise ValueError("90-degree rotation augmentation requires square input images")
    s, classes = config["grid_size"], config["num_classes"]
    if not isinstance(s, int) or s <= 0 or not isinstance(classes, int) or classes <= 0:
        raise ValueError("grid_size and num_classes must be positive integers")
    layers = config["architecture"]
    if not layers or sum(int(g["count"]) for g in layers[-1]["filter_groups"]) != classes + 5:
        raise ValueError("Final convolution must have exactly 5 + num_classes filters")
    if layers[-1].get("activation", "relu") not in ("linear", "identity", "none"):
        raise ValueError("Final layer must be linear")
    if layers[-1].get("pool") is not None:
        raise ValueError("No pooling after final convolution")
    return config


def make_network(config, seed, *, device="cpu"):
    validate_config(config)
    model = LayerStack(tuple(config["input_shape"]), config["architecture"],
                       grid_size=config["grid_size"], rng_seed=seed, device=device)
    if model.output_shape != (5 + config["num_classes"], config["grid_size"], config["grid_size"]):
        raise ValueError(f"Unexpected output shape: {model.output_shape}")
    return model


def filter_objects(model):
    return [f for layer in model.layers for f in getattr(layer, "filters", ())]


def save_checkpoint(path, model, config, loss_config, epoch, seed, progress=None, best_val=None,
                    training_options=None, training_state=None):
    """Atomically save weights + resumable in-epoch progress. Version 1 stays viewer-compatible."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    filters = filter_objects(model)
    arrays = {}
    for i, f in enumerate(filters):
        arrays[f"w_{i}"] = to_numpy(f.weights).copy()
        arrays[f"b_{i}"] = to_numpy(f.bias).astype(np.float32, copy=False)
    metadata = {
        "version": 1, "config": config, "loss_config": loss_config,
        "epoch": int(epoch), "seed": int(seed), "num_filters": len(filters),
        "progress": progress, "best_val": best_val,
        "training_options": training_options,
        "training_state": training_state,
    }
    arrays["metadata"] = np.array(json.dumps(metadata))
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    temp.replace(path)


def read_checkpoint(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
    if meta.get("version") != 1:
        raise ValueError("Unsupported checkpoint version")
    return meta


def load_checkpoint(path, model):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        if meta.get("version") != 1:
            raise ValueError("Unsupported checkpoint version")
        filters = filter_objects(model)
        if len(filters) != meta["num_filters"]:
            raise ValueError("Checkpoint filter count mismatch")
        for i, f in enumerate(filters):
            weights, bias = data[f"w_{i}"], data[f"b_{i}"]
            if weights.shape != f.weights.shape or bias.shape != ():
                raise ValueError(f"Filter {i} shape mismatch")
            if not np.isfinite(weights).all() or not np.isfinite(bias).all():
                raise ValueError(f"Filter {i} has nonfinite values")
            f.weights[...] = f.xp.asarray(weights, dtype=f.weights.dtype)
            f.bias = f.xp.asarray(bias, dtype=np.float32)[()]
    return meta


class CachedDataset:
    """Optional bounded in-RAM LRU caching of decoded/resized VOC samples."""
    def __init__(self, dataset, max_items=0):
        self.dataset = dataset
        self.max_items = int(max_items)
        if self.max_items < 0:
            raise ValueError("Cache size must be nonnegative")
        self.items = OrderedDict()
        self.hits = self.misses = 0

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        index = int(index)
        if self.max_items and index in self.items:
            self.hits += 1
            self.items.move_to_end(index)
            return self.items[index]
        self.misses += 1
        sample = self.dataset[index]
        if self.max_items:
            self.items[index] = sample
            if len(self.items) > self.max_items:
                self.items.popitem(last=False)
        return sample


class IndexedDataset:
    """A fixed, disjoint view of one VOC trainval dataset."""
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[int(self.indices[index])]


def split_indices(dataset_len, train_fraction, seed):
    if not 0 < train_fraction < 1:
        raise ValueError("Train fraction must be between zero and one")
    count = round(dataset_len * train_fraction)
    if not 0 < count < dataset_len:
        raise ValueError("Dataset is too small for both training and validation")
    indices = np.random.default_rng(seed).permutation(dataset_len)
    return indices[:count], indices[count:]


def sample_indices(dataset_len, limit, seed, epoch, fixed_subset):
    if dataset_len < 1:
        raise ValueError("Dataset is empty")
    idx = np.arange(dataset_len)
    if fixed_subset and limit:
        np.random.default_rng(seed).shuffle(idx)
        idx = idx[:limit]
        np.random.default_rng(seed + epoch).shuffle(idx)
    else:
        np.random.default_rng(seed + epoch).shuffle(idx)
        if limit:
            idx = idx[:limit]
    return idx


def append_metrics(path, epoch, phase, metrics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    columns = ["epoch", "phase", *METRICS, "class_error_pct", *DETECTION_COLUMNS]
    if not new:
        with path.open(newline="", encoding="utf-8") as handle:
            columns = next(csv.reader(handle))
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if new:
            writer.writeheader()
        values = {"epoch": epoch, "phase": phase, **metrics}
        writer.writerow({key: values.get(key, "" if key in DETECTION_COLUMNS else 0.) for key in columns})
        handle.flush()


def add_csv_columns(path, columns):
    """Extend older run logs so a resumed run can write new metrics safely."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        old_columns = reader.fieldnames or []
        missing = [column for column in columns if column not in old_columns]
        if not missing:
            return
        rows = list(reader)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*old_columns, *missing])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_batches(dataset, indices, batch_size, prefetch_batches):
    """Keep a bounded number of decoded batches ready on a loader thread."""
    chunks = (indices[i:i + batch_size] for i in range(0, len(indices), batch_size))

    def load(chunk):
        return [dataset[int(index)] for index in chunk]

    if not prefetch_batches:
        for chunk in chunks:
            yield load(chunk)
        return
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = deque()
        for _ in range(prefetch_batches + 1):
            chunk = next(chunks, None)
            if chunk is not None:
                pending.append(executor.submit(load, chunk))
        while pending:
            samples = pending.popleft().result()
            chunk = next(chunks, None)
            if chunk is not None:
                pending.append(executor.submit(load, chunk))
            yield samples


def train_epoch(model, ds, loss_fn, *, epoch, seed, limit, fixed_subset,
                learning_rate, batch_size, started, planned_last_epoch, log_every,
                checkpoint_every, checkpoint_seconds, checkpoint_callback,
                prefetch_batches=0, resume_progress=None, progress_callback=None,
                augmentation=None, weight_decay=0.0, display_epoch=None):
    display_epoch = epoch if display_epoch is None else display_epoch
    indices = sample_indices(len(ds), limit, seed, epoch, fixed_subset)
    total = len(indices)
    if resume_progress:
        if resume_progress.get("epoch") != epoch or resume_progress.get("total") != total:
            raise ValueError("Resume epoch or image count differs from checkpoint")
        seen = int(resume_progress["seen"])
        sums = {k: float(v) for k, v in resume_progress["sums"].items()}
        if not 0 <= seen <= total:
            raise ValueError("Invalid saved training position")
        if seen != total and seen % batch_size:
            raise ValueError("Checkpoint position is not at a completed batch")
    else:
        seen, sums = 0, {}
    phase_start = time.monotonic()
    session_seen_start = seen
    save_at = phase_start
    last_saved = seen
    for samples in load_batches(ds, indices[seen:], batch_size, prefetch_batches):
        if augmentation:
            samples = [augment_sample(sample, augmentation,
                                      np.random.default_rng(np.random.SeedSequence([seed, epoch, seen + offset])))
                       for offset, sample in enumerate(samples)]
        model.zero_grad()
        images = np.stack([sample["image"] for sample in samples])
        predictions = model.forward(images)
        batch_metrics, grad = loss_fn.batch(predictions, samples, xp=model.xp)
        if not all(np.isfinite(metric["total"]) for metric in batch_metrics) or not bool(model.xp.isfinite(grad).all()):
            raise FloatingPointError(f"Nonfinite loss/gradient near {samples[0]['image_id']}")
        model.backward(grad / len(samples), input_gradient=False)
        if weight_decay:
            model.step(learning_rate, weight_decay)
        else:
            model.step(learning_rate)
        now = time.monotonic()
        for metrics in batch_metrics:
            for k in METRICS:
                sums[k] = sums.get(k, 0.) + float(metrics.get(k, 0.))
            seen += 1
            if log_every and (seen % log_every == 0 or seen == total):
                elapsed = max(now-started, 1.e-6)
                speed = (seen-session_seen_start) / max(now-phase_start, 1.e-6)
                mean = sums["total"] / seen
                epoch_eta = ((total-seen)/speed) if speed > 0 else None
                eta = f"{epoch_eta/60:.1f}m" if epoch_eta is not None else "recalculating"
                remaining_images = (total-seen) + max(0, planned_last_epoch-display_epoch)*total
                total_eta = f"{remaining_images/speed/60:.1f}m" if speed > 0 else "recalculating"
                if progress_callback is not None:
                    progress_callback(epoch, seen, metrics, mean,
                                      100. * sums.get("class_errors", 0.) / sums["positives"] if sums.get("positives", 0.) else 0.,
                                      now - started)
                print(f"[TRAIN] epoch={display_epoch} attempt={epoch} image={seen}/{total} ({100*seen/total:.1f}%) "
                      f"loss={metrics['total']:.4f} avg={mean:.4f} "
                      f"obj={metrics['objectness']:.4f} box={metrics['box']:.4f} "
                      f"cls={metrics['classification']:.4f} "
                      f"elapsed={elapsed/60:.1f}m "
                      f"epoch_eta={eta} run_eta~{total_eta} (excl. validation) "
                      f"cache={ds.hits}/{ds.hits+ds.misses}", flush=True)
        if (checkpoint_every and seen-last_saved >= checkpoint_every) or (checkpoint_seconds and now-save_at >= checkpoint_seconds):
            checkpoint_callback(epoch-1, {"epoch":epoch,"seen":seen,"total":total,"sums":sums})
            save_at = now
            last_saved = seen
    return summarize_metrics(sums, total)


def validate_epoch(model, ds, loss_fn, *, epoch, limit, seed, log_every, batch_size=25,
                   prefetch_batches=0, display_epoch=None, detection_metrics=None):
    display_epoch = epoch if display_epoch is None else display_epoch
    indices = sample_indices(len(ds), limit, seed + 1_000_000, epoch, False)
    totals = {}
    started = time.monotonic()
    seen = 0
    for samples in load_batches(ds, indices, batch_size, prefetch_batches):
        images = np.stack([sample["image"] for sample in samples])
        predictions = model.forward(images, cache=False)
        batch_metrics, _ = loss_fn.batch(predictions, samples, xp=model.xp)
        if detection_metrics is not None:
            if hasattr(detection_metrics, 'update_batch'):
                detection_metrics.update_batch(predictions, samples)
            else:
                for prediction, sample in zip(to_numpy(predictions), samples, strict=True):
                    detection_metrics.update(prediction, sample)
        for metrics in batch_metrics:
            for k in METRICS:
                totals[k] = totals.get(k,0.) + float(metrics.get(k,0.))
            seen += 1
            if log_every and (seen % log_every == 0 or seen == len(indices)):
                print(f"[VAL] epoch={display_epoch} attempt={epoch} image={seen}/{len(indices)} "
                      f"loss={metrics['total']:.4f} avg={totals['total']/seen:.4f} "
                      f"elapsed={time.monotonic()-started:.1f}s", flush=True)
    metrics = summarize_metrics(totals, len(indices))
    if detection_metrics is not None:
        metrics.update(detection_metrics.summarize())
    return metrics


def make_detection_metrics(device):
    if device == 'cuda':
        from gpu_detection_metrics import CUDAVOCDetectionMetrics
        return CUDAVOCDetectionMetrics()
    return VOCDetectionMetrics()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Experiment.DATASET)
    parser.add_argument("--config", type=Path, help="JSON architecture configuration")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if Experiment.ENABLE_CUDA else "cpu",
                        help="Device for convolution, pooling, and model updates")
    parser.add_argument("--epochs", type=int, default=None, help="Additional effective epochs; omitted uses ExperimentConfig.TOTAL_EPOCHS target")
    parser.add_argument("--train-limit", type=int, default=Experiment.TRAIN_LIMIT, help="Training images/epoch; 0 means full split")
    parser.add_argument("--val-limit", type=int, default=Experiment.VALIDATION_LIMIT, help="Validation images/epoch; 0 means full split")
    parser.add_argument("--train-fraction", type=float, default=Experiment.TRAIN_FRACTION, help="Fraction of VOC trainval used for training")
    parser.add_argument("--batch-size", type=int, default=Experiment.BATCH_SIZE, help="Images per averaged gradient update")
    parser.add_argument("--validate-every", type=int, default=Experiment.VALIDATE_EVERY_EPOCHS, help="Run validation every N epochs, and at the last epoch")
    parser.add_argument("--prefetch-batches", type=int, default=Experiment.PREFETCH_BATCHES if Experiment.ENABLE_PREFETCH else 0, help="Decoded batches to prepare ahead on a loader thread; 0 disables")
    parser.add_argument("--no-disk-cache", action="store_true", default=not Experiment.ENABLE_DISK_CACHE, help="Disable reusable decoded-image and annotation cache")
    parser.add_argument("--learning-rate", type=float, default=Experiment.LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=None,
                        help="L2 decay on weights, not biases; default 0.0001 for new runs")
    parser.add_argument("--rollback-patience", type=int, default=None,
                        help="Validation misses before restoring the lowest of those checks; default 5, 0 disables")
    parser.add_argument("--rollback-lr-factor", type=float, default=None,
                        help="Legacy compatibility option; learning rate now follows epoch cosine decay")
    parser.add_argument("--rollback-noise", type=float, default=None,
                        help="Initial relative perturbation strength; default 0.01")
    parser.add_argument("--rollback-noise-factor", type=float, default=None,
                        help="Remaining fraction of gap to noise ceiling after rollback; default 0.8")
    parser.add_argument("--rollback-max-noise", type=float, default=None,
                        help="Ceiling for growing rollback perturbations; default 0.05")
    parser.add_argument("--rollback-min-lr", type=float, default=None,
                        help="Legacy compatibility option; epoch cosine decay approaches zero")
    parser.add_argument("--rollback-min-noise", type=float, default=None,
                        help="Legacy checkpoint setting; retained for compatibility")
    parser.add_argument("--rollback-max", type=int, default=None,
                        help="Maximum rollbacks; default 0 allows rollbacks until epoch budget ends")
    parser.add_argument("--seed", type=int, default=Experiment.SEED)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("weights", nargs="?", type=Path, help="Resume checkpoint filename (all other settings come from ExperimentConfig)")
    parser.add_argument("--resume", type=Path,
                        help="Continue interrupted training, including saved epoch position")
    parser.add_argument("--init-weights", type=Path,
                        help="START A NEW training run from existing checkpoint weights; reset epoch/progress")

    parser.add_argument("--no-validation", action="store_true", default=not Experiment.ENABLE_VALIDATION)
    parser.add_argument("--log-every", type=int, default=Experiment.LOG_EVERY_IMAGES, help="Progress frequency in images; 0 disables")
    parser.add_argument("--checkpoint-every", type=int, default=(Experiment.CHECKPOINT_EVERY_BATCHES * Experiment.BATCH_SIZE if Experiment.ENABLE_CHECKPOINTS else 0), help="Save every N images; 0 disables")
    parser.add_argument("--checkpoint-seconds", type=float, default=Experiment.CHECKPOINT_SECONDS if Experiment.ENABLE_CHECKPOINTS else 0., help="Checkpoint at least every N seconds between images; 0 disables")
    parser.add_argument("--cache-images", type=int, default=Experiment.CACHE_IMAGES, help="LRU sample cache size per split; 0 disables")
    parser.add_argument("--fixed-subset", action="store_true", default=Experiment.FIXED_SUBSET, help="Use identical training images each epoch when train-limit > 0")
    parser.add_argument("--dry-run", action="store_true", help="Validate architecture without loading dataset")
    args = parser.parse_args(argv)
    args.provided = {word.split('=')[0] for word in (sys.argv[1:] if argv is None else argv)
                     if word.startswith('--')}
    if args.weights and args.resume:
        parser.error('Specify a weights filename or --resume, not both')
    args.resume = args.weights or args.resume or Experiment.RESUME_WEIGHTS
    args.init_weights = args.init_weights or Experiment.INITIAL_WEIGHTS
    if args.resume:
        args.resume = Path(args.resume)
    if args.init_weights:
        args.init_weights = Path(args.init_weights)
    args.output = args.output or (args.resume.parent if args.resume else Experiment.OUTPUT)
    if not args.resume and not args.config:
        args.config = Experiment.MODEL_CONFIG
    return args


def main(argv=None):
    args = parse_args(argv)
    if (args.epochs is not None and args.epochs < 1) or args.batch_size < 1 or args.validate_every < 1 or min(args.train_limit,args.val_limit,args.log_every,args.checkpoint_every,args.cache_images,args.prefetch_batches) < 0:
        raise ValueError("Epochs must be positive and image counts nonnegative")
    if not np.isfinite(args.train_fraction) or not 0 < args.train_fraction < 1:
        raise ValueError("Train fraction must be between zero and one")
    if not np.isfinite(args.checkpoint_seconds) or args.checkpoint_seconds < 0:
        raise ValueError("Checkpoint interval must be finite and nonnegative")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite")
    if args.weight_decay is not None and (not np.isfinite(args.weight_decay) or args.weight_decay < 0):
        raise ValueError("Weight decay must be finite and nonnegative")
    if args.rollback_patience is not None and args.rollback_patience < 0:
        raise ValueError("Rollback patience must be nonnegative")
    if args.rollback_lr_factor is not None and (not np.isfinite(args.rollback_lr_factor)
                                                or not 0 < args.rollback_lr_factor <= 1):
        raise ValueError("Rollback learning-rate factor must be in (0, 1]")
    if args.rollback_max is not None and args.rollback_max < 0:
        raise ValueError("Maximum rollbacks must be nonnegative")
    if args.rollback_noise is not None and (not np.isfinite(args.rollback_noise) or not 0 <= args.rollback_noise <= 1):
        raise ValueError("Rollback noise must be in [0, 1]")
    if args.rollback_noise_factor is not None and (not np.isfinite(args.rollback_noise_factor)
                                                   or not 0 < args.rollback_noise_factor <= 1):
        raise ValueError("Rollback noise factor must be in (0, 1]")
    if args.rollback_max_noise is not None and (not np.isfinite(args.rollback_max_noise)
                                                or not 0 <= args.rollback_max_noise <= 1):
        raise ValueError("Rollback maximum noise must be in [0, 1]")
    if args.rollback_min_lr is not None and (not np.isfinite(args.rollback_min_lr) or args.rollback_min_lr < 0):
        raise ValueError("Minimum rollback learning rate must be finite and nonnegative")
    if args.rollback_min_noise is not None and (not np.isfinite(args.rollback_min_noise) or args.rollback_min_noise < 0):
        raise ValueError("Minimum rollback noise must be finite and nonnegative")
    if args.resume and args.init_weights:
        raise ValueError("Choose either --resume (continue run) OR --init-weights (new run)")
    if args.resume and args.config:
        raise ValueError("Resume uses architecture in checkpoint: omit --config")

    if args.init_weights:
        if not args.init_weights.is_file():
            raise FileNotFoundError(f"Weights checkpoint not found: {args.init_weights}")
        # Start a genuinely NEW training run. Prevent accidentally overwriting
        # the very checkpoint being used to initialize the model.
        if args.output == Path("runs/voc_cpu"):
            args.output = Path("runs/voc_cpu_finetune")
        source_meta = read_checkpoint(args.init_weights)
        if args.config:
            requested = json.loads(args.config.read_text(encoding="utf-8"))
            if requested != source_meta["config"]:
                raise ValueError(
                    "The supplied --config differs from the checkpoint architecture. "
                    "Use matching architecture or omit --config; transfer between "
                    "different shapes is not supported."
                )
        config = source_meta["config"]
        loss_config = dict(source_meta.get("loss_config") or LOSS_DEFAULTS)
        seed = int(source_meta["seed"])
        completed, progress, best_val, saved_state = 0, None, None, None
        print(f"[INIT] Starting a NEW training run from weights: {args.init_weights}", flush=True)
        print("[INIT] Epoch counter, partial-epoch progress, and best-validation score reset.", flush=True)
    elif args.resume:
        meta = read_checkpoint(args.resume)
        config, loss_config = meta["config"], meta["loss_config"]
        seed, completed = int(meta["seed"]), int(meta["epoch"])
        progress = meta.get("progress")
        best_val = meta.get("best_val")
        saved_state = meta.get("training_state")
        saved_options = meta.get("training_options") or {}
        if "train_fraction" not in saved_options or "batch_size" not in saved_options:
            raise ValueError("This checkpoint used the older split or per-image updates. Start a new run instead of resuming it.")
        for key in ("train_fraction", "batch_size", "train_limit", "fixed_subset", "val_limit"):
            if '--' + key.replace('_', '-') not in args.provided:
                setattr(args, key, saved_options[key])
            if saved_options.get(key) != getattr(args, key):
                raise ValueError(f"Resume requires the original {key}={saved_options.get(key)}")
        if '--validate-every' not in args.provided:
            args.validate_every = saved_options.get('validate_every', args.validate_every)
        # Exact in-epoch resume requires identical image ordering and subset.
        if progress:
            if progress["seen"] % args.batch_size and progress["seen"] != progress["total"]:
                raise ValueError("Checkpoint does not end at a batch boundary")
    else:
        config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else DEFAULT_CONFIG
        loss_config, seed, completed, progress, best_val, saved_state = dict(LOSS_DEFAULTS), args.seed, 0, None, None, None

    if args.weight_decay is None:
        args.weight_decay = Experiment.WEIGHT_DECAY if Experiment.ENABLE_WEIGHT_DECAY else 0.
    if not Experiment.ENABLE_WEIGHT_DECAY:
        args.weight_decay = 0.

    if saved_state:
        state = RollbackState(**saved_state)
        if "selection_version" not in saved_state:
            print("[ROLLBACK] Upgraded selection: collecting five new validation misses; "
                  "older candidate weights were not saved. Noise now grows toward its ceiling.", flush=True)
        if args.rollback_patience is not None:
            state.patience = args.rollback_patience
        if args.rollback_lr_factor is not None:
            state.lr_factor = args.rollback_lr_factor
        if args.rollback_max is not None:
            state.max_rollbacks = args.rollback_max
        if args.rollback_noise is not None:
            state.noise_strength = args.rollback_noise
        if args.rollback_noise_factor is not None:
            state.noise_factor = args.rollback_noise_factor
        if args.rollback_min_lr is not None:
            state.min_learning_rate = args.rollback_min_lr
        if args.rollback_min_noise is not None:
            state.min_noise_strength = args.rollback_min_noise
        if args.rollback_max_noise is not None:
            state.max_noise_strength = args.rollback_max_noise
    else:
        best_epoch = None
        best_path = args.output / "best.npz"
        if args.resume and best_val is not None and best_path.is_file():
            best_meta = read_checkpoint(best_path)
            if best_meta.get("best_val") == best_val:
                best_epoch = int(best_meta["epoch"])
        if args.resume and best_val is not None and best_epoch is None:
            print("[ROLLBACK] Best checkpoint unavailable; next validation establishes a new best.", flush=True)
            best_val = None
        state = RollbackState(
            learning_rate=args.learning_rate,
            patience=Experiment.ROLLBACK_PATIENCE if args.rollback_patience is None else args.rollback_patience,
            lr_factor=1. if args.rollback_lr_factor is None else args.rollback_lr_factor,
            max_rollbacks=Experiment.MAX_ROLLBACKS if args.rollback_max is None else args.rollback_max,
            noise_strength=Experiment.INITIAL_NOISE if args.rollback_noise is None else args.rollback_noise,
            noise_factor=Experiment.NOISE_GAP_REMAINDER if args.rollback_noise_factor is None else args.rollback_noise_factor,
            max_noise_strength=Experiment.MAX_NOISE if args.rollback_max_noise is None else args.rollback_max_noise,
            min_learning_rate=1.e-5 if args.rollback_min_lr is None else args.rollback_min_lr,
            min_noise_strength=0.001 if args.rollback_min_noise is None else args.rollback_min_noise,
            best_val=best_val, best_epoch=best_epoch,
            branch_start=(best_epoch + 1 if best_epoch is not None else completed + 1))
    # User-editable experiment settings take effect on resume as well. Keep
    # the saved current noise strength; its next boost uses the new settings.
    state.initial_learning_rate = args.learning_rate
    previous_patience = state.patience
    state.patience = (Experiment.ROLLBACK_PATIENCE if args.rollback_patience is None
                      else args.rollback_patience) if Experiment.ENABLE_ROLLBACK else 0
    if previous_patience != state.patience:
        state.reset_candidates()
    state.max_rollbacks = Experiment.MAX_ROLLBACKS if args.rollback_max is None else args.rollback_max
    state.noise_factor = Experiment.NOISE_GAP_REMAINDER if args.rollback_noise_factor is None else args.rollback_noise_factor
    state.max_noise_strength = Experiment.MAX_NOISE if args.rollback_max_noise is None else args.rollback_max_noise
    if saved_state and args.rollback_noise is None and Experiment.RESUME_NOISE is not None:
        state.noise_strength = float(Experiment.RESUME_NOISE)
    if not Experiment.ENABLE_ROLLBACK_NOISE:
        state.noise_strength = 0.
    if args.resume and state.best_val is not None and not (args.output / "best.npz").is_file():
        print("[ROLLBACK] Best checkpoint unavailable; next validation establishes a new best.", flush=True)
        state.best_val = None
        state.best_epoch = None
        state.misses = 0
        state.branch_start = completed + 1
        state.reference_val = None
        state.reset_candidates()

    if not np.isfinite(state.noise_strength) or not 0 <= state.noise_strength <= state.max_noise_strength:
        raise ValueError("Rollback noise strength must be finite and between zero and --rollback-max-noise")
    if state.logical_epoch is None:
        state.logical_epoch = kept_epoch(completed, state.events)
        # A migration must not rewind the already chosen decay progress.
        state.schedule_epoch = max(state.schedule_epoch, completed + 1)
    candidate_path = args.output / "rollback_candidate.npz"
    search_path = args.output / "retry_best.npz"
    if state.candidate_epoch is not None:
        candidate_meta = read_checkpoint(candidate_path) if candidate_path.is_file() else None
        candidate_state = (candidate_meta or {}).get("training_state") or {}
        if (candidate_meta is None or candidate_meta["epoch"] != state.candidate_epoch
                or candidate_state.get("candidate_val") != state.candidate_val):
            print("[ROLLBACK] Candidate checkpoint unavailable or inconsistent; "
                  "collecting a new validation window.", flush=True)
            state.reset_candidates()
    if state.search_best_epoch is not None and not state.retry_exhausted:
        search_meta = read_checkpoint(search_path) if search_path.is_file() else None
        search_state = (search_meta or {}).get('training_state') or {}
        if (search_meta is None or search_meta['epoch'] != state.search_best_epoch
                or search_state.get('search_best_val') != state.search_best_val):
            print('[ROLLBACK] Search checkpoint unavailable; starting a fresh retry search.', flush=True)
            state.reset_search()
            state.reset_candidates()

    config['augmentation'] = dict(Experiment.AUGMENTATION) if Experiment.ENABLE_AUGMENTATION else {}
    loss_config = dict(Experiment.LOSS)
    model = make_network(config, seed, device=args.device)
    if args.resume:
        load_checkpoint(args.resume, model)
    elif args.init_weights:
        load_checkpoint(args.init_weights, model)
    if args.device == "cuda":
        xp = model.xp
        try:
            output = model.forward(xp.zeros(model.input_shape, dtype=xp.float32))
            model.backward(xp.zeros_like(output))
            model.zero_grad()
            xp.cuda.get_current_stream().synchronize()
        except Exception as exc:
            raise ValueError(f"CUDA network check failed: {exc}") from exc
    print(f"Network device: {args.device} ({model.xp.__name__})", flush=True)
    print(f"Input {model.input_shape} -> output {model.output_shape}, "
          f"parameters={sum(f.weights.size+1 for f in filter_objects(model)):,}", flush=True)
    if args.dry_run:
        return model
    # A fresh run must not overwrite checkpoints or mix metrics with an older run.
    if args.init_weights:
        source = args.init_weights.resolve()
        if (args.output / "latest.npz").resolve() == source or (
                args.output / "best.npz").resolve() == source:
            raise ValueError(
                "Output would overwrite the initialization checkpoint. "
                "Use --output to select a different directory."
            )
    if not args.resume:
        for name in ("latest.npz", "best.npz", "rollback_candidate.npz", "retry_best.npz", "metrics.csv", "progress.csv", "rollback_events.csv"):
            if (args.output / name).exists():
                raise ValueError(
                    f"New training run output already contains {name}: {args.output}. "
                    "Choose a fresh --output directory to protect existing progress."
                )
    h,w = config["input_shape"][1:]
    cache_dir = None if args.no_disk_cache else args.output / "sample_cache"
    dataset = VOCDataset(args.dataset,split="trainval",image_size=(h,w),normalize=True,cache_dir=cache_dir)
    train_indices, val_indices = split_indices(len(dataset), args.train_fraction, seed)
    train = CachedDataset(IndexedDataset(dataset, train_indices),args.cache_images)
    val = None if args.no_validation else CachedDataset(IndexedDataset(dataset, val_indices),args.cache_images)
    loss_fn=DetectionLoss(num_classes=config["num_classes"],**loss_config)
    if '--checkpoint-every' not in args.provided:
        args.checkpoint_every = (Experiment.CHECKPOINT_EVERY_BATCHES * args.batch_size
                                 if Experiment.ENABLE_CHECKPOINTS else 0)
    args.output.mkdir(parents=True,exist_ok=True)
    add_csv_columns(args.output/"metrics.csv", [*METRICS, "class_error_pct", *DETECTION_COLUMNS])
    add_csv_columns(args.output/"progress.csv", ["class_error_pct", "total_images"])
    (args.output/"config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
    started = time.monotonic()
    options={"train_limit":args.train_limit,"fixed_subset":args.fixed_subset,
             "train_fraction":args.train_fraction,"batch_size":args.batch_size,
             "val_limit":args.val_limit,"no_validation":args.no_validation,
             "weight_decay":args.weight_decay, "validate_every":args.validate_every,
             "dataset":str(args.dataset.resolve())}
    latest=args.output/"latest.npz"
    progress_csv=args.output/"progress.csv"
    events_csv=args.output/"rollback_events.csv"
    write_events(events_csv, state.events)

    def log_progress(epoch, seen, metrics, mean, class_error_pct, elapsed):
        new=not progress_csv.exists() or progress_csv.stat().st_size == 0
        with progress_csv.open("a",newline="",encoding="utf-8") as handle:
            writer=csv.writer(handle)
            if new: writer.writerow(["epoch","image","elapsed_seconds","loss","mean_loss","objectness","box","classification","class_error_pct","total_images"])
            writer.writerow([epoch,seen,round(elapsed,2),metrics["total"],mean,
                             metrics["objectness"],metrics["box"],metrics["classification"],class_error_pct,
                             args.train_limit or len(train)])

    def checkpoint(epoch, in_epoch=None):
        save_checkpoint(latest,model,config,loss_config,epoch,seed,
                        progress=in_epoch,best_val=state.best_val,training_options=options,
                        training_state=state.to_dict())
        position=(f"effective epoch {state.logical_epoch + 1} attempt {in_epoch['epoch']} "
                  f"image {in_epoch['seen']}/{in_epoch['total']}" if in_epoch else
                  f"effective epoch {state.logical_epoch} completed (attempt {epoch})")
        print(f"[SAVE] {latest} ({position})",flush=True)

    epoch = progress["epoch"] if progress else completed+1
    stop_epoch = (state.logical_epoch + args.epochs if args.epochs is not None
                  else Experiment.TOTAL_EPOCHS)
    schedule = Experiment(args.train_limit or len(train), batch_size=args.batch_size,
                          total_epochs=stop_epoch)
    snapshot = {key: value for key, value in vars(Experiment).items() if key.isupper()}
    snapshot['derived'] = {key: value for key, value in vars(schedule).items()}
    (args.output / 'experiment.json').write_text(
        json.dumps(snapshot, indent=2, default=str) + '\n', encoding='utf-8')
    state.set_epoch(state.logical_epoch + 1, stop_epoch, schedule=schedule)
    print(f"Dataset: train={len(train)} val={len(val) if val else 0} "
          f"cache={args.cache_images} images | effective epoch target={stop_epoch}; "
          f"completed={state.logical_epoch}; retries extend wall time",flush=True)
    print(f"Started: batch size={args.batch_size}; validation every {args.validate_every} epochs; "
          f"prefetch={args.prefetch_batches} batches; disk cache={'off' if args.no_disk_cache else 'on'}; "
          f"checkpoint every {args.checkpoint_every} images / {args.checkpoint_seconds}s "
          f"(at completed batches); "
          f"validation={'on' if val else 'off'}; "
          f"augmentation={config.get('augmentation') or 'off'}; "
          f"rollback after {state.patience} validation misses "
          f"(noise {state.noise_strength:g}, "
          f"noise factor {state.noise_factor:g}, max {state.max_rollbacks or 'unlimited'}); "
          f"weight decay={state.weight_decay(args.weight_decay):g} "
          f"(base {args.weight_decay:g}, independent weight-decay schedule); "
          f"learning rate={state.learning_rate:g} "
          f"(schedule={'cosine' if Experiment.ENABLE_LEARNING_RATE_DECAY else 'constant'}, "
          f"initial {state.initial_learning_rate:g}, target {stop_epoch} epochs, "
          f"independent of rollback), noise ceiling={state.max_noise_strength:g}",flush=True)
    last_progress=progress
    interrupted = False
    try:
        while state.logical_epoch < stop_epoch:
            logical_epoch = state.logical_epoch + 1
            state.set_epoch(logical_epoch, stop_epoch, schedule=schedule)
            print(f"\n[EPOCH] {logical_epoch} started (attempt {epoch}) | "
                  f"training {args.train_limit or len(train)} images | "
                  f"learning rate={state.learning_rate:g} "
                  f"weight decay={state.weight_decay(args.weight_decay):g}",flush=True)
            metrics = train_epoch(model, train, loss_fn, epoch=epoch,seed=seed,
                                  limit=args.train_limit,fixed_subset=args.fixed_subset,
                                  learning_rate=state.learning_rate,batch_size=args.batch_size,
                                  started=started,planned_last_epoch=stop_epoch,
                                  log_every=args.log_every,checkpoint_every=args.checkpoint_every,
                                  checkpoint_seconds=args.checkpoint_seconds,
                                  checkpoint_callback=checkpoint,resume_progress=last_progress,
                                  progress_callback=log_progress,prefetch_batches=args.prefetch_batches,
                                  augmentation=config.get("augmentation"),
                                  weight_decay=state.weight_decay(args.weight_decay),
                                  display_epoch=logical_epoch)
            last_progress=None
            state.logical_epoch = logical_epoch
            append_metrics(args.output/"metrics.csv",epoch,"train",metrics)
            print(f"[EPOCH] {logical_epoch} (attempt {epoch}) training mean loss={metrics['total']:.5f}",flush=True)
            # Save at epoch boundary BEFORE validation: no completed training progress is lost.
            checkpoint(epoch)
            if val and (logical_epoch % args.validate_every == 0 or logical_epoch == stop_epoch):
                val_metrics=validate_epoch(model,val,loss_fn,epoch=epoch,
                                           limit=args.val_limit,seed=seed,log_every=args.log_every,
                                           batch_size=args.batch_size,prefetch_batches=args.prefetch_batches,
                                           display_epoch=logical_epoch,
                                           detection_metrics=(make_detection_metrics(args.device)
                                                              if Experiment.ENABLE_DETECTION_METRICS else None))
                if val_metrics is not None:
                    append_metrics(args.output/"metrics.csv",epoch,"val",val_metrics)
                    value=val_metrics["total"]
                    map50 = val_metrics.get("map50")
                    map_text = f"{map50:.4f}" if map50 is not None else "n/a"
                    print(f"[VAL] epoch={logical_epoch} attempt={epoch} mean total loss={value:.5f} "
                          f"mAP@0.5={map_text}", flush=True)
                    rolled_back = False
                    new_best, new_candidate, should_rollback = state.observe_validation(epoch, value)
                    if new_best:
                        save_checkpoint(args.output/"best.npz",model,config,loss_config,
                                        epoch,seed,best_val=state.best_val,training_options=options,
                                        training_state=state.to_dict())
                        print(f"[BEST] new lowest validation loss={value:.5f}",flush=True)
                    if new_candidate:
                        save_checkpoint(candidate_path,model,config,loss_config,
                                        epoch,seed,best_val=state.best_val,training_options=options,
                                        training_state=state.to_dict())
                    if state.search_best_changed and state.patience > 0:
                        save_checkpoint(search_path,model,config,loss_config,
                                        epoch,seed,best_val=state.best_val,training_options=options,
                                        training_state=state.to_dict())
                    if should_rollback:
                        give_up = state.will_give_up()
                        load_checkpoint(search_path if give_up else candidate_path, model)
                        event = state.rolled_back(epoch)
                        perturb_filters(filter_objects(model), event["noise_strength"], seed,
                                        state.rollbacks)
                        rolled_back = True
                        print(f"[{'GIVE_UP' if give_up else 'ROLLBACK'}] validation missed {state.patience} times; "
                              f"restored {'best of retry search' if give_up else 'lowest of those checks'}: "
                              f"attempt {event['selected_epoch']} "
                              f"(validation {event['selected_val']:.5f}) at epoch {epoch}; "
                              f"effective epoch reset to {state.logical_epoch}; "
                              f"learning rate {event['learning_rate_before']:g} -> "
                              f"{event['learning_rate_after']:g}; "
                              f"weight decay {state.weight_decay(args.weight_decay):g}; "
                              f"weight/bias perturbation up to {100*event['noise_strength']:.3g}%", flush=True)
                        if give_up:
                            print('[GIVE_UP] Retry limit reached: committed the best search weights; '
                                  'continuing forward without rewinding or noise. '
                                  'Retries re-enable only after validation improves.', flush=True)
                    checkpoint(epoch)
                    if rolled_back:
                        write_events(events_csv, state.events)
            compact_progress(progress_csv, epoch)
            epoch+=1
    except KeyboardInterrupt:
        interrupted = True
        # Resume starts from the most recent saved position.
        print("\n[INTERRUPTED] Last periodic checkpoint remains available. "
              "Use --resume to recover it.",flush=True)
    outcome = '[PAUSED] training interrupted' if interrupted else '[DONE] completed requested effective epochs'
    print(f"{outcome}; elapsed={(time.monotonic()-started)/60:.2f} minutes; checkpoint={latest}",flush=True)
    return model


if __name__=="__main__":
    try:
        main()
    except (ValueError,FileNotFoundError,FloatingPointError) as e:
        print(f"ERROR: {e}",file=sys.stderr)
        sys.exit(1)
