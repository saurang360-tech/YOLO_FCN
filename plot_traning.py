"""Watch training and validation loss/class error while trainer.py runs.

    python plot_traning.py --output runs/voc0712_6layer_aug_rot
    python plot_traning.py --output runs/voc0712_6layer_aug_rot --refresh-seconds 1
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def read_csv(path):
    if not path.is_file():
        return []
    try:
        with path.open(newline='', encoding='utf-8') as handle:
            return list(csv.DictReader(handle))
    except (OSError, ValueError, csv.Error):
        return []


class ProgressTail:
    """Read appended CSV rows once and keep a bounded set of plotting points."""

    def __init__(self, max_points=4000):
        self.max_points = max_points
        self.reset()

    def reset(self):
        self.identity = None
        self.offset = 0
        self.header = None
        self.points = []
        self.epoch_end = {}
        self.count = 0
        self.latest_epoch = None
        self.elapsed_offset = 0.0
        self.last_elapsed = None

    def read(self, path):
        try:
            stat = path.stat()
        except OSError:
            return False
        identity = (stat.st_dev, stat.st_ino)
        if self.identity != identity or stat.st_size < self.offset:
            self.reset()
            self.identity = identity
        if stat.st_size == self.offset:
            return False
        changed = False
        with path.open('rb') as handle:
            handle.seek(self.offset)
            if self.header is None:
                header = handle.readline()
                if not header.endswith(b'\n'):
                    return False
                self.header = next(csv.reader([header.decode('utf-8-sig')]))
                self.offset = handle.tell()
            while True:
                row_start = handle.tell()
                line = handle.readline()
                if not line or not line.endswith(b'\n'):
                    self.offset = row_start  # Retry an incomplete row next refresh.
                    break
                self.offset = handle.tell()
                try:
                    values = next(csv.reader([line.decode('utf-8')]))
                    if len(values) != len(self.header):
                        continue
                    record = dict(zip(self.header, values))
                    elapsed = float(record['elapsed_seconds'])
                    epoch = int(record['epoch'])
                    loss = float(record['mean_loss'])
                    error = float(record['class_error_pct']) if record.get('class_error_pct') else None
                except (UnicodeDecodeError, csv.Error, KeyError, ValueError):
                    continue
                if self.last_elapsed is not None and elapsed + self.elapsed_offset < self.last_elapsed:
                    # A resumed trainer starts its elapsed timer at zero.
                    self.elapsed_offset = self.last_elapsed
                display_elapsed = elapsed + self.elapsed_offset
                self.last_elapsed = display_elapsed
                minutes = display_elapsed / 60
                self.points.append((minutes, loss, error))
                self.epoch_end[epoch] = minutes
                self.count += 1
                self.latest_epoch = epoch
                changed = True
                if len(self.points) > 2 * self.max_points:
                    last = self.points[-1]
                    self.points = self.points[::2]
                    if self.points[-1] != last:
                        self.points.append(last)
        return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/voc_cpu'),
                        help='Training run directory containing progress.csv and metrics.csv')
    parser.add_argument('--refresh-seconds', type=float, default=5,
                        help='Seconds between checks for new log rows (default: 5)')
    args = parser.parse_args()
    if not 0 < args.refresh_seconds <= 3600:
        parser.error('--refresh-seconds must be greater than 0 and at most 3600')

    fig, (ax, ax_error) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.canvas.manager.set_window_title(f'YOLO_FCN live training — {args.output}')
    fig.subplots_adjust(bottom=.12, hspace=.28)
    ax.set_title('YOLO_FCN training — live loss and class error')
    ax.set_ylabel('Loss')
    line, = ax.plot([], [], label='Training mean loss')
    val_markers, = ax.plot([], [], 'o', label='Validation loss (epoch end)')
    ax.legend()
    ax_error.set_xlabel('Elapsed minutes')
    ax_error.set_ylabel('Wrong class (%)')
    ax_error.set_ylim(0, 100)
    error_line, = ax_error.plot([], [], label='Training class error')
    val_error_markers, = ax_error.plot([], [], 'o', label='Validation class error (epoch end)')
    ax_error.legend()
    status = fig.text(.10, .025, 'Waiting for progress.csv...', fontsize=9)
    progress = ProgressTail()
    metrics_stamp = None
    metrics = []

    def update(_):
        nonlocal metrics_stamp, metrics
        progress.read(args.output / 'progress.csv')
        metrics_path = args.output / 'metrics.csv'
        try:
            stat = metrics_path.stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            stamp = None
        if stamp != metrics_stamp:
            metrics = read_csv(metrics_path)
            metrics_stamp = stamp

        if not progress.points:
            return line, val_markers, error_line, val_error_markers, status
        line.set_data([p[0] for p in progress.points], [p[1] for p in progress.points])
        error_points = [(p[0], p[2]) for p in progress.points if p[2] is not None]
        if error_points:
            error_line.set_data(*zip(*error_points))
        validation = []
        validation_error = []
        for record in metrics:
            if record.get('phase') != 'val':
                continue
            try:
                minutes = progress.epoch_end[int(record['epoch'])]
                validation.append((minutes, float(record['total'])))
                if record.get('class_error_pct'):
                    validation_error.append((minutes, float(record['class_error_pct'])))
            except (KeyError, ValueError):
                continue
        if validation:
            val_markers.set_data(*zip(*validation))
        else:
            val_markers.set_data([], [])
        if validation_error:
            val_error_markers.set_data(*zip(*validation_error))
        else:
            val_error_markers.set_data([], [])
        ax.relim()
        ax.autoscale_view()
        status.set_text(
            f'{progress.count} log points ({len(progress.points)} displayed); '
            f'latest epoch {progress.latest_epoch} | '
            f'refresh every {args.refresh_seconds:g}s'
        )
        return line, val_markers, error_line, val_error_markers, status

    animation = FuncAnimation(fig, update, interval=int(args.refresh_seconds * 1000),
                              blit=False, cache_frame_data=False)
    update(None)  # Draw existing training history immediately.
    plt.show()
    return animation


if __name__ == '__main__':
    main()
