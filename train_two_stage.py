"""Experimental VOC trainer: alternate grid-classification and full-detection phases.

One cycle has N objectness+class epochs followed by N joint epochs. Validation
uses the full detection loss after the second complete cycle and every cycle
thereafter. The ordinary trainer and any running process are unaffected.
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

from detectionLoss import DetectionLoss
from rollback_training import compact_progress
from trainer import (CachedDataset, IndexedDataset, LOSS_DEFAULTS, VOCDataset,
                     append_metrics, filter_objects, load_checkpoint, make_network,
                     read_checkpoint, save_checkpoint, split_indices, train_epoch,
                     validate_epoch)


def phase_for_epoch(epoch, stage_epochs, two_stage):
    if not two_stage:
        return "joint"
    return "grid_class" if ((epoch - 1) // stage_epochs) % 2 == 0 else "joint"


def should_validate(epoch, stage_epochs, two_stage, validate_every, final_epoch):
    if not two_stage:
        return epoch % validate_every == 0 or epoch == final_epoch
    cycle_epochs = 2 * stage_epochs
    return epoch >= 2 * cycle_epochs and epoch % cycle_epochs == 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--two-stage", action="store_true", help="Alternate grid/class and joint phases")
    p.add_argument("--stage-epochs", type=int, default=None, help="Epochs in each phase (default: 2)")
    p.add_argument("--epochs", type=int, default=None, help="Total epochs in this experiment (default: 12)")
    p.add_argument("--validate-every", type=int, default=5, help="Joint-mode validation frequency")
    p.add_argument("--dataset", type=Path, default=Path("VOCdevkit/VOC0712"))
    p.add_argument("--config", type=Path, default=Path("model_config_6layer.json"))
    p.add_argument("--init-weights", type=Path, help="Copy starting weights from an existing checkpoint")
    p.add_argument("--resume", type=Path, help="Resume this experiment from latest.npz")
    p.add_argument("--output", type=Path, default=Path("runs/two_stage_experiment"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--train-fraction", type=float, default=0.9)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--checkpoint-every", type=int, default=32)
    p.add_argument("--checkpoint-seconds", type=float, default=300)
    p.add_argument("--dry-run", action="store_true", help="Validate setup without loading images or training")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.resume and args.init_weights:
        raise ValueError("Choose --resume or --init-weights, not both")
    if args.resume:
        meta = read_checkpoint(args.resume)
        state = meta.get("training_state") or {}
        if state.get("experiment") != "two_stage_v1":
            raise ValueError("Resume checkpoint was not made by this experimental trainer")
        two_stage = bool(state["two_stage"])
        stage_epochs = int(state["stage_epochs"])
        target_epochs = int(state["target_epochs"])
        if args.two_stage and not two_stage:
            raise ValueError("Resume mode differs from checkpoint")
        if args.stage_epochs is not None and args.stage_epochs != stage_epochs:
            raise ValueError("Resume stage length differs from checkpoint")
        if args.epochs is not None and args.epochs != target_epochs:
            raise ValueError("Resume epoch target differs from checkpoint")
        config = meta["config"]
        full_loss_config = meta["loss_config"]
        seed = int(meta["seed"])
        completed = int(meta["epoch"])
        partial = meta.get("progress")
        best_val = meta.get("best_val")
        saved_options = meta.get("training_options") or {}
        for name in ("train_fraction", "batch_size", "train_limit", "val_limit"):
            if saved_options.get(name) != getattr(args, name):
                raise ValueError(f"Resume requires original {name}={saved_options.get(name)}")
        if saved_options.get("learning_rate") != args.learning_rate:
            raise ValueError("Resume requires original learning rate")
    else:
        two_stage = args.two_stage
        stage_epochs = 2 if args.stage_epochs is None else args.stage_epochs
        target_epochs = 12 if args.epochs is None else args.epochs
        if args.init_weights:
            meta = read_checkpoint(args.init_weights)
            config = meta["config"]
            full_loss_config = dict(meta.get("loss_config") or LOSS_DEFAULTS)
            seed = int(meta["seed"])
            if args.config != Path("model_config_6layer.json"):
                requested = json.loads(args.config.read_text(encoding="utf-8"))
                if requested != config:
                    raise ValueError("--config must match initialization checkpoint")
        else:
            config = json.loads(args.config.read_text(encoding="utf-8"))
            full_loss_config = dict(LOSS_DEFAULTS)
            seed = args.seed
        completed, partial, best_val = 0, None, None

    if target_epochs < 1 or stage_epochs < 1 or args.validate_every < 1:
        raise ValueError("Epoch counts must be positive")
    if two_stage and (target_epochs < 4 * stage_epochs or target_epochs % (2 * stage_epochs)):
        raise ValueError("Two-stage epochs must cover at least two full cycles and end on a cycle boundary")
    if min(args.batch_size, args.checkpoint_every, args.log_every, args.train_limit, args.val_limit) < 0 or args.batch_size == 0:
        raise ValueError("Batch size must be positive and image counts nonnegative")
    if not 0 < args.train_fraction < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Train fraction or learning rate invalid")
    if not np.isfinite(args.checkpoint_seconds) or args.checkpoint_seconds < 0:
        raise ValueError("Checkpoint interval invalid")
    if completed >= target_epochs and not partial:
        raise ValueError("Experiment already reached its target epoch")
    if args.init_weights and args.output.resolve() == args.init_weights.resolve().parent:
        raise ValueError("Choose a separate output directory to protect starting weights")
    if args.resume and args.resume.resolve() != (args.output / "latest.npz").resolve():
        raise ValueError("Resume from latest.npz inside the chosen output directory")
    if not args.resume and any((args.output / name).exists() for name in ("latest.npz", "best.npz", "metrics.csv", "progress.csv")):
        raise ValueError("Output directory already has training results; choose a fresh one")

    model = make_network(config, seed, device=args.device)
    if args.resume or args.init_weights:
        load_checkpoint(args.resume or args.init_weights, model)
    print(f"[SETUP] {model.input_shape} -> {model.output_shape}; "
          f"{sum(f.weights.size + 1 for f in filter_objects(model)):,} parameters; "
          f"two_stage={two_stage}; stage_epochs={stage_epochs}; epochs={target_epochs}", flush=True)
    if args.dry_run:
        return model

    h, w = config["input_shape"][1:]
    dataset = VOCDataset(args.dataset, split="trainval", image_size=(h, w), normalize=True,
                         cache_dir=args.output / "sample_cache")
    train_idx, val_idx = split_indices(len(dataset), args.train_fraction, seed)
    train = CachedDataset(IndexedDataset(dataset, train_idx), 16)
    val = CachedDataset(IndexedDataset(dataset, val_idx), 16)
    full_loss = DetectionLoss(num_classes=config["num_classes"], **full_loss_config)
    grid_loss = DetectionLoss(num_classes=config["num_classes"],
                              **{**full_loss_config, "box_weight": 0.0})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    options = {"train_fraction": args.train_fraction, "batch_size": args.batch_size,
               "train_limit": args.train_limit, "val_limit": args.val_limit,
               "learning_rate": args.learning_rate}
    experiment = {"experiment": "two_stage_v1", "two_stage": two_stage,
                  "stage_epochs": stage_epochs, "target_epochs": target_epochs}
    latest = args.output / "latest.npz"
    progress_csv = args.output / "progress.csv"
    started = time.monotonic()

    def checkpoint(epoch, in_epoch=None):
        save_checkpoint(latest, model, config, full_loss_config, epoch, seed,
                        progress=in_epoch, best_val=best_val, training_options=options,
                        training_state=experiment)
        where = f"epoch {in_epoch['epoch']} image {in_epoch['seen']}" if in_epoch else f"epoch {epoch} completed"
        print(f"[SAVE] {latest} ({where})", flush=True)

    def log_progress(epoch, seen, metrics, mean, error, elapsed):
        new = not progress_csv.exists() or progress_csv.stat().st_size == 0
        with progress_csv.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if new:
                writer.writerow(["epoch", "image", "elapsed_seconds", "loss", "mean_loss",
                                 "objectness", "box", "classification", "class_error_pct"])
            writer.writerow([epoch, seen, round(elapsed, 2), metrics["total"], mean,
                             metrics["objectness"], metrics["box"], metrics["classification"], error])

    epoch = int(partial["epoch"]) if partial else completed + 1
    print(f"[DATA] train={len(train)} val={len(val)}; first validation="
          f"{4 * stage_epochs if two_stage else min(args.validate_every, target_epochs)}", flush=True)
    try:
        while epoch <= target_epochs:
            phase = phase_for_epoch(epoch, stage_epochs, two_stage)
            print(f"[EPOCH] {epoch}/{target_epochs} phase={phase}", flush=True)
            result = train_epoch(model, train, grid_loss if phase == "grid_class" else full_loss,
                                 epoch=epoch, seed=seed, limit=args.train_limit,
                                 fixed_subset=False, learning_rate=args.learning_rate,
                                 batch_size=args.batch_size, started=started,
                                 planned_last_epoch=target_epochs, log_every=args.log_every,
                                 checkpoint_every=args.checkpoint_every,
                                 checkpoint_seconds=args.checkpoint_seconds,
                                 checkpoint_callback=checkpoint, prefetch_batches=2,
                                 resume_progress=partial, progress_callback=log_progress,
                                 augmentation=config.get("augmentation"))
            partial = None
            append_metrics(args.output / "metrics.csv", epoch, "train", result)
            print(f"[TRAIN] epoch={epoch} phase={phase} loss={result['total']:.5f} "
                  f"class_error={result['class_error_pct']:.2f}%", flush=True)
            if should_validate(epoch, stage_epochs, two_stage, args.validate_every, target_epochs):
                measured = validate_epoch(model, val, full_loss, epoch=epoch,
                                          limit=args.val_limit, seed=seed, log_every=args.log_every,
                                          batch_size=args.batch_size, prefetch_batches=2)
                append_metrics(args.output / "metrics.csv", epoch, "val", measured)
                print(f"[VAL] epoch={epoch} full_loss={measured['total']:.5f} "
                      f"class_error={measured['class_error_pct']:.2f}%", flush=True)
                if best_val is None or measured["total"] < best_val:
                    best_val = measured["total"]
                    save_checkpoint(args.output / "best.npz", model, config, full_loss_config,
                                    epoch, seed, best_val=best_val, training_options=options,
                                    training_state=experiment)
                    print(f"[BEST] epoch={epoch} full_loss={best_val:.5f}", flush=True)
            checkpoint(epoch)
            compact_progress(progress_csv, epoch)
            epoch += 1
    except KeyboardInterrupt:
        print("[INTERRUPTED] Resume from latest.npz in this output directory.", flush=True)
        return model
    print(f"[DONE] {target_epochs} epochs; best validation loss={best_val}; "
          f"elapsed={(time.monotonic() - started) / 60:.1f}m", flush=True)
    return model


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FloatingPointError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
