"""VOC2012 object detector trainer with optional CUDA acceleration.

Epoch-based run:
    python trainer.py --epochs 5 --train-limit 0 --val-limit 50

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
from collections import OrderedDict
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

from array_backend import to_numpy
from detectionLoss import DetectionLoss
from layerStack import LayerStack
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
LOSS_DEFAULTS = {
    "box_weight": 5.0, "class_weight": 1.0, "positive_weight": 1.0,
    "negative_weight": 0.25, "collision": "largest",
}
METRICS = ["total", "objectness", "box", "classification", "positives", "negatives",
           "ignored_cells", "dropped_collisions"]


def validate_config(config):
    shape = config["input_shape"]
    if len(shape) != 3 or shape[0] != 3 or any(not isinstance(n, int) or n <= 0 for n in shape):
        raise ValueError("input_shape must be [3, height, width] with positive integers")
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
                    training_options=None):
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
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "phase", *METRICS])
        if new:
            writer.writeheader()
        writer.writerow({"epoch": epoch, "phase": phase,
                         **{key: metrics.get(key, 0.) for key in METRICS}})
        handle.flush()


def train_epoch(model, ds, loss_fn, *, epoch, seed, limit, fixed_subset,
                learning_rate, started, planned_last_epoch, log_every,
                checkpoint_every, checkpoint_seconds, checkpoint_callback,
                resume_progress=None, progress_callback=None):
    indices = sample_indices(len(ds), limit, seed, epoch, fixed_subset)
    total = len(indices)
    if resume_progress:
        if resume_progress.get("epoch") != epoch or resume_progress.get("total") != total:
            raise ValueError("Resume epoch or image count differs from checkpoint")
        seen = int(resume_progress["seen"])
        sums = {k: float(v) for k, v in resume_progress["sums"].items()}
        if not 0 <= seen <= total:
            raise ValueError("Invalid saved training position")
    else:
        seen, sums = 0, {}
    phase_start = time.monotonic()
    session_seen_start = seen
    save_at = phase_start
    while seen < total:
        sample = ds[int(indices[seen])]
        # The detector grid is small. Keep VOC target assignment and loss on CPU.
        predictions = to_numpy(model.forward(sample["image"]))
        metrics, grad = loss_fn(predictions, sample)
        if not np.isfinite(metrics["total"]) or not np.isfinite(grad).all():
            raise FloatingPointError(f"Nonfinite loss/gradient: {sample['image_id']}")
        model.zero_grad()
        model.backward(grad, input_gradient=False)
        model.step(learning_rate)
        for k in METRICS:
            sums[k] = sums.get(k, 0.) + float(metrics.get(k, 0.))
        seen += 1
        now = time.monotonic()
        if log_every and (seen % log_every == 0 or seen == total):
            elapsed = max(now-started, 1.e-6)
            speed = (seen-session_seen_start) / max(now-phase_start, 1.e-6)
            mean = sums["total"] / seen
            epoch_eta = ((total-seen)/speed) if speed > 0 else None
            eta = f"{epoch_eta/60:.1f}m" if epoch_eta is not None else "recalculating"
            remaining_images = (total-seen) + max(0, planned_last_epoch-epoch)*total
            total_eta = f"{remaining_images/speed/60:.1f}m" if speed > 0 else "recalculating"
            if progress_callback is not None:
                progress_callback(epoch, seen, metrics, mean, now - started)
            print(f"[TRAIN] epoch={epoch} image={seen}/{total} ({100*seen/total:.1f}%) "
                  f"loss={metrics['total']:.4f} avg={mean:.4f} "
                  f"obj={metrics['objectness']:.4f} box={metrics['box']:.4f} "
                  f"cls={metrics['classification']:.4f} "
                  f"elapsed={elapsed/60:.1f}m "
                  f"epoch_eta={eta} run_eta~{total_eta} (excl. validation) "
                  f"cache={ds.hits}/{ds.hits+ds.misses}", flush=True)
        if (checkpoint_every and seen % checkpoint_every == 0) or (checkpoint_seconds and now-save_at >= checkpoint_seconds):
            checkpoint_callback(epoch-1, {"epoch":epoch,"seen":seen,"total":total,"sums":sums})
            save_at = now
    return {k: sums.get(k,0.)/total for k in METRICS}


def validate_epoch(model, ds, loss_fn, *, epoch, limit, log_every):
    indices = np.arange(len(ds))[:(limit or None)]
    totals = {}
    started = time.monotonic()
    for seen, index in enumerate(indices, 1):
        sample = ds[int(index)]
        metrics, _ = loss_fn(to_numpy(model.forward(sample["image"], cache=False)), sample)
        for k in METRICS:
            totals[k] = totals.get(k,0.) + float(metrics.get(k,0.))
        if log_every and (seen % log_every == 0 or seen == len(indices)):
            print(f"[VAL] epoch={epoch} image={seen}/{len(indices)} "
                  f"loss={metrics['total']:.4f} avg={totals['total']/seen:.4f} "
                  f"elapsed={time.monotonic()-started:.1f}s", flush=True)
    return {k: totals.get(k,0.)/len(indices) for k in METRICS}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path("VOCdevkit"))
    parser.add_argument("--config", type=Path, help="JSON architecture configuration")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Device for convolution, pooling, and model updates")
    parser.add_argument("--epochs", type=int, default=1, help="Additional epochs to attempt")
    parser.add_argument("--train-limit", type=int, default=0, help="Training images/epoch; 0 means full split")
    parser.add_argument("--val-limit", type=int, default=50, help="Validation images/epoch; 0 means full split")
    parser.add_argument("--learning-rate", type=float, default=1.e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("runs/voc_cpu"))
    parser.add_argument("--resume", type=Path,
                        help="Continue interrupted training, including saved epoch position")
    parser.add_argument("--init-weights", type=Path,
                        help="START A NEW training run from existing checkpoint weights; reset epoch/progress")

    parser.add_argument("--no-validation", action="store_true")
    parser.add_argument("--log-every", type=int, default=1, help="Progress frequency in images; 0 disables")
    parser.add_argument("--checkpoint-every", type=int, default=25, help="Save every N images; 0 disables")
    parser.add_argument("--checkpoint-seconds", type=float, default=300., help="Checkpoint at least every N seconds between images; 0 disables")
    parser.add_argument("--cache-images", type=int, default=16, help="LRU sample cache size per split; 0 disables")
    parser.add_argument("--fixed-subset", action="store_true", help="Use identical training images each epoch when train-limit > 0")
    parser.add_argument("--dry-run", action="store_true", help="Validate architecture without loading dataset")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.epochs < 1 or min(args.train_limit,args.val_limit,args.log_every,args.checkpoint_every,args.cache_images) < 0:
        raise ValueError("Epochs must be positive and image counts nonnegative")
    if not np.isfinite(args.checkpoint_seconds) or args.checkpoint_seconds < 0:
        raise ValueError("Checkpoint interval must be finite and nonnegative")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite")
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
        completed, progress, best_val = 0, None, None
        print(f"[INIT] Starting a NEW training run from weights: {args.init_weights}", flush=True)
        print("[INIT] Epoch counter, partial-epoch progress, and best-validation score reset.", flush=True)
    elif args.resume:
        meta = read_checkpoint(args.resume)
        config, loss_config = meta["config"], meta["loss_config"]
        seed, completed = int(meta["seed"]), int(meta["epoch"])
        progress = meta.get("progress")
        best_val = meta.get("best_val")
        saved_options = meta.get("training_options") or {}
        # Exact in-epoch resume requires identical image ordering and subset.
        if progress:
            for key, value in (("train_limit", args.train_limit), ("fixed_subset", args.fixed_subset)):
                if key in saved_options and saved_options[key] != value:
                    raise ValueError(f"Resume changes {key}. Reuse --train-limit and --fixed-subset from original run")
    else:
        config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else DEFAULT_CONFIG
        loss_config, seed, completed, progress, best_val = dict(LOSS_DEFAULTS), args.seed, 0, None, None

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
    h,w = config["input_shape"][1:]
    train = CachedDataset(VOCDataset(args.dataset,split="train",image_size=(h,w),normalize=True),args.cache_images)
    val = None if args.no_validation else CachedDataset(
        VOCDataset(args.dataset,split="val",image_size=(h,w),normalize=True),args.cache_images)
    loss_fn=DetectionLoss(num_classes=config["num_classes"],**loss_config)
    # Training-from-weights must never overwrite the source checkpoint.
    # Avoid accidentally mixing this run's metrics with an older run.
    if args.init_weights:
        source = args.init_weights.resolve()
        if (args.output / "latest.npz").resolve() == source or (
                args.output / "best.npz").resolve() == source:
            raise ValueError(
                "Output would overwrite the initialization checkpoint. "
                "Use --output to select a different directory."
            )
        for name in ("latest.npz", "metrics.csv", "progress.csv"):
            if (args.output / name).exists():
                raise ValueError(
                    f"New training run output already contains {name}: {args.output}. "
                    "Choose a fresh --output directory to protect existing progress."
                )
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
    started = time.monotonic()
    options={"train_limit":args.train_limit,"fixed_subset":args.fixed_subset}
    latest=args.output/"latest.npz"
    progress_csv=args.output/"progress.csv"

    def log_progress(epoch, seen, metrics, mean, elapsed):
        new=not progress_csv.exists() or progress_csv.stat().st_size == 0
        with progress_csv.open("a",newline="",encoding="utf-8") as handle:
            writer=csv.writer(handle)
            if new: writer.writerow(["epoch","image","elapsed_seconds","loss","mean_loss","objectness","box","classification"])
            writer.writerow([epoch,seen,round(elapsed,2),metrics["total"],mean,
                             metrics["objectness"],metrics["box"],metrics["classification"]])

    def checkpoint(epoch, in_epoch=None):
        save_checkpoint(latest,model,config,loss_config,epoch,seed,
                        progress=in_epoch,best_val=best_val,training_options=options)
        position=f"epoch {in_epoch['epoch']} image {in_epoch['seen']}/{in_epoch['total']}" if in_epoch else f"epoch {epoch} completed"
        print(f"[SAVE] {latest} ({position})",flush=True)

    print(f"Dataset: train={len(train)} val={len(val) if val else 0} "
          f"cache={args.cache_images} images | stopping after {args.epochs} epoch(s)",flush=True)
    print(f"Started: checkpoint every {args.checkpoint_every} images / {args.checkpoint_seconds}s; "
          f"validation={'on' if val else 'off'}",flush=True)
    epoch = progress["epoch"] if progress else completed+1
    stop_epoch = completed+args.epochs
    last_progress=progress
    try:
        while epoch <= stop_epoch:
            print(f"\n[EPOCH] {epoch} started | training {args.train_limit or len(train)} images",flush=True)
            metrics = train_epoch(model, train, loss_fn, epoch=epoch,seed=seed,
                                  limit=args.train_limit,fixed_subset=args.fixed_subset,
                                  learning_rate=args.learning_rate,
                                  started=started,planned_last_epoch=stop_epoch,
                                  log_every=args.log_every,checkpoint_every=args.checkpoint_every,
                                  checkpoint_seconds=args.checkpoint_seconds,
                                  checkpoint_callback=checkpoint,resume_progress=last_progress,
                                  progress_callback=log_progress)
            last_progress=None
            append_metrics(args.output/"metrics.csv",epoch,"train",metrics)
            print(f"[EPOCH] {epoch} training mean loss={metrics['total']:.5f}",flush=True)
            # Save at epoch boundary BEFORE validation: no completed training progress is lost.
            checkpoint(epoch)
            if val:
                val_metrics=validate_epoch(model,val,loss_fn,epoch=epoch,
                                           limit=args.val_limit,log_every=args.log_every)
                if val_metrics is not None:
                    append_metrics(args.output/"metrics.csv",epoch,"val",val_metrics)
                    value=val_metrics["total"]
                    print(f"[VAL] epoch={epoch} mean total loss={value:.5f}",flush=True)
                    if best_val is None or value < best_val:
                        best_val=value
                        save_checkpoint(args.output/"best.npz",model,config,loss_config,
                                        epoch,seed,best_val=best_val,training_options=options)
                        print(f"[BEST] new lowest validation loss={value:.5f}",flush=True)
                    checkpoint(epoch)
            epoch+=1
    except KeyboardInterrupt:
        # Resume starts from the most recent saved position.
        print("\n[INTERRUPTED] Last periodic checkpoint remains available. "
              "Use --resume to recover it.",flush=True)
    print(f"[DONE] completed requested epochs; elapsed={(time.monotonic()-started)/60:.2f} minutes; checkpoint={latest}",flush=True)
    return model


if __name__=="__main__":
    try:
        main()
    except (ValueError,FileNotFoundError,FloatingPointError) as e:
        print(f"ERROR: {e}",file=sys.stderr)
        sys.exit(1)
