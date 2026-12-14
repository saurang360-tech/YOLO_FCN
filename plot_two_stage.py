"""Live two-stage plot with one phase-independent full detection loss.

    python plot_two_stage.py --output runs/two_stage_hour

The training line always uses objectness + box_weight*box + class_weight*class.
The grid/class phase still optimizes its box-free objective; this plot never
switches its measurement. The active point comes from the latest checkpoint's
exact cumulative sums, so it updates at checkpoint frequency.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from plot_traning import ProgressTail, read_csv
from trainer import read_checkpoint


def full_loss(parts, box_weight, class_weight):
    return (float(parts["objectness"]) + box_weight * float(parts["box"])
            + class_weight * float(parts["classification"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/two_stage_experiment"))
    parser.add_argument("--refresh-seconds", type=float, default=5)
    args = parser.parse_args(argv)
    if not 0 < args.refresh_seconds <= 3600:
        parser.error("--refresh-seconds must be in (0, 3600]")

    fig, (ax, ax_error) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.canvas.manager.set_window_title(f"Two-stage full loss — {args.output}")
    fig.subplots_adjust(bottom=.12, hspace=.28)
    ax.set_title("Full detection loss (same measure in both training phases)")
    ax.set_ylabel("Objectness + weighted box + weighted class loss")
    train_line, = ax.plot([], [], color="tab:blue", label="Training full loss")
    live_point, = ax.plot([], [], "o", color="tab:blue", label="Current checkpoint")
    val_points, = ax.plot([], [], "o", color="tab:orange", label="Validation full loss")
    ax.legend()
    ax_error.set_xlabel("Elapsed minutes")
    ax_error.set_ylabel("Wrong class (%)")
    ax_error.set_ylim(0, 100)
    train_error, = ax_error.plot([], [], color="tab:blue", label="Training class error")
    val_error, = ax_error.plot([], [], "o", color="tab:orange", label="Validation class error")
    ax_error.legend()
    status = fig.text(.1, .025, "Waiting for first checkpoint...", fontsize=9)

    progress = ProgressTail()
    metrics_stamp = checkpoint_stamp = None
    metrics = []
    checkpoint = None

    def update(_):
        nonlocal metrics_stamp, checkpoint_stamp, metrics, checkpoint
        progress.read(args.output / "progress.csv")
        metrics_path = args.output / "metrics.csv"
        try:
            stat = metrics_path.stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            stamp = None
        if stamp != metrics_stamp:
            metrics = read_csv(metrics_path)
            metrics_stamp = stamp

        latest = args.output / "latest.npz"
        try:
            stat = latest.stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            stamp = None
        if stamp != checkpoint_stamp:
            try:
                checkpoint = read_checkpoint(latest)
                checkpoint_stamp = stamp
            except (OSError, ValueError, KeyError):
                pass
        if checkpoint is None or not progress.epoch_end:
            return train_line, live_point, val_points, train_error, val_error, status
        if (checkpoint.get("training_state") or {}).get("experiment") != "two_stage_v1":
            status.set_text("This plot requires a two-stage experiment checkpoint")
            return train_line, live_point, val_points, train_error, val_error, status

        weights = checkpoint["loss_config"]
        box_weight = float(weights["box_weight"])
        class_weight = float(weights["class_weight"])
        training = []
        validation = []
        train_errors = []
        val_errors = []
        completed = set()
        for row in metrics:
            try:
                epoch = int(row["epoch"])
                minute = progress.epoch_end[epoch]
                value = full_loss(row, box_weight, class_weight)
                error = float(row["class_error_pct"])
            except (KeyError, ValueError):
                continue
            if row["phase"] == "train":
                completed.add(epoch)
                training.append((minute, value))
                train_errors.append((minute, error))
            elif row["phase"] == "val":
                validation.append((minute, value))
                val_errors.append((minute, error))

        for artist, pairs in ((train_line, training), (val_points, validation),
                              (train_error, train_errors), (val_error, val_errors)):
            artist.set_data(*zip(*pairs)) if pairs else artist.set_data([], [])

        partial = checkpoint.get("progress")
        if partial and int(partial["epoch"]) not in completed:
            epoch = int(partial["epoch"])
            if epoch in progress.epoch_end and partial["seen"]:
                minute = progress.epoch_end[epoch]
                sums = partial["sums"]
                live_point.set_data([minute],
                                    [full_loss(sums, box_weight, class_weight) / partial["seen"]])
            else:
                live_point.set_data([], [])
        else:
            live_point.set_data([], [])
        ax.relim()
        ax.autoscale_view()
        status.set_text(f"{len(training)} completed epochs, {len(validation)} validations; "
                        f"latest epoch {progress.latest_epoch}; refresh {args.refresh_seconds:g}s")
        return train_line, live_point, val_points, train_error, val_error, status

    animation = FuncAnimation(fig, update, interval=int(args.refresh_seconds * 1000),
                              blit=False, cache_frame_data=False)
    update(None)
    plt.show()
    return animation


if __name__ == "__main__":
    main()
