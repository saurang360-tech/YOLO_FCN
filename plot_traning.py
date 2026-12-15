"""Watch training and validation loss/detection mAP while trainer.py runs.

    python plot_traning.py --output runs/voc0712_6layer_aug_rot
    python plot_traning.py --output runs/voc0712_6layer_aug_rot --refresh-seconds 1
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from experiment_config import ExperimentConfig


def read_csv(path):
    if not path.is_file():
        return []
    try:
        with path.open(newline='', encoding='utf-8') as handle:
            return list(csv.DictReader(handle))
    except (OSError, ValueError, csv.Error):
        return []


def plot_population(output, refresh_seconds):
    """Give each swarm member its own loss and validation-mAP graphs."""
    config = output / 'population_config.json'
    count = json.loads(config.read_text()).get('POPULATION_SIZE', 6) if config.exists() else 6
    fig, axes = plt.subplots(count + 2, 2, figsize=(13, 9.5), squeeze=False)
    fig.canvas.manager.set_window_title(f'YOLO_FCN swarm — {output}')
    fig.suptitle('Swarm training and GPU hardware monitor', fontsize=14)
    for member, (loss_ax, map_ax) in enumerate(axes[:count]):
        loss_ax.set_title(f'Member {member}: loss'); loss_ax.set_ylabel('Loss')
        loss_ax.set_xlabel('Epoch'); loss_ax.grid(alpha=.2)
        map_ax.set_title(f'Member {member}: validation mAP@0.5')
        map_ax.set_ylabel('mAP (%)'); map_ax.set_xlabel('Epoch'); map_ax.grid(alpha=.2)
    hardware_axes = axes[count:]
    hardware_titles = (
        ('GPU temperature', 'Temperature (°C)'),
        ('GPU utilization', 'Utilization (%)'),
        ('GPU memory', 'Memory (MiB)'),
        ('Swarm workers', 'Workers'),
    )
    for (ax, (title, ylabel)) in zip((axis for row in hardware_axes for axis in row), hardware_titles):
        ax.set_title(title); ax.set_ylabel(ylabel); ax.set_xlabel('Elapsed minutes'); ax.grid(alpha=.2)
    fig.tight_layout(rect=(0, 0, 1, .99))

    def update(_):
        for member, (loss_ax, map_ax) in enumerate(axes[:count]):
            rows = read_csv(output / f'member_{member:02d}' / 'metrics.csv')
            training = [(int(r['epoch']), float(r['total'])) for r in rows
                        if r.get('phase') == 'train' and r.get('total')]
            validation = [(int(r['epoch']), float(r['total'])) for r in rows
                          if r.get('phase') == 'val' and r.get('total')]
            maps = [(int(r['epoch']), 100 * float(r['map50'])) for r in rows
                    if r.get('phase') == 'val' and r.get('map50') not in ('', None)]
            loss_ax.clear(); map_ax.clear()
            loss_ax.set_title(f'Member {member}: loss'); loss_ax.set_ylabel('Loss')
            loss_ax.set_xlabel('Epoch'); loss_ax.grid(alpha=.2)
            map_ax.set_title(f'Member {member}: validation mAP@0.5')
            map_ax.set_ylabel('mAP (%)'); map_ax.set_xlabel('Epoch'); map_ax.grid(alpha=.2)
            if training: loss_ax.plot(*zip(*training), label='Train')
            if validation: loss_ax.plot(*zip(*validation), 'o-', label='Validation')
            if training or validation: loss_ax.legend(loc='best')
            if maps: map_ax.plot(*zip(*maps), 'o-', color='tab:green')
            map_ax.set_ylim(0, max(.01, max((value for _, value in maps), default=0.) * 1.15))
        resource_rows = read_csv(output / 'population_resources.csv')
        resource_elapsed = []
        resource_offset = 0.0
        resource_last = None
        for row in resource_rows:
            try:
                elapsed = float(row['elapsed_seconds'])
            except (KeyError, TypeError, ValueError):
                continue
            if resource_last is not None and elapsed < resource_last:
                resource_offset += resource_last
            resource_elapsed.append(resource_offset + elapsed)
            resource_last = elapsed
        resource_columns = (
            ('temperature_c', 'tab:red'), ('utilization_pct', 'tab:blue'),
            ('memory_used_mib', 'tab:purple'), ('busy', 'tab:orange'),
        )
        for ax, (title, ylabel), (column, color) in zip(
                (axis for row in hardware_axes for axis in row), hardware_titles, resource_columns):
            ax.clear(); ax.set_title(title); ax.set_ylabel(ylabel)
            ax.set_xlabel('Elapsed minutes'); ax.grid(alpha=.2)
            pairs = [(elapsed / 60, float(row[column]))
                     for elapsed, row in zip(resource_elapsed, resource_rows)
                     if row.get(column) not in ('', None)]
            if pairs: ax.plot(*zip(*pairs), color=color)
            if column == 'temperature_c':
                ax.axhline(74, color='orange', linestyle='--', linewidth=1, label='Pause 74°C')
                ax.axhline(80, color='red', linestyle=':', linewidth=1, label='Emergency 80°C')
                ax.legend(loc='best')
            elif column == 'utilization_pct':
                ax.axhline(75, color='gray', linestyle='--', linewidth=1, label='Target 75%')
                ax.legend(loc='best')
            elif column == 'busy':
                ax.set_ylim(0, max(3, count))
        fig.canvas.draw_idle()

    animation = FuncAnimation(fig, update, interval=int(refresh_seconds * 1000),
                              blit=False, cache_frame_data=False)
    update(None)
    plt.show()
    return animation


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
        self.max_images = 1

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
                    seen = int(record['image'])
                    total = int(record.get('total_images') or 0)
                except (UnicodeDecodeError, csv.Error, KeyError, ValueError):
                    continue
                if self.last_elapsed is not None and elapsed + self.elapsed_offset < self.last_elapsed:
                    # A resumed trainer starts its elapsed timer at zero.
                    self.elapsed_offset = self.last_elapsed
                display_elapsed = elapsed + self.elapsed_offset
                self.last_elapsed = display_elapsed
                minutes = display_elapsed / 60
                self.max_images = max(self.max_images, seen, total)
                self.points.append((minutes, loss, error, epoch, seen, total))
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
    parser.add_argument('--output', type=Path, default=ExperimentConfig.OUTPUT,
                        help='Training run directory containing progress.csv and metrics.csv')
    parser.add_argument('--refresh-seconds', type=float, default=ExperimentConfig.PLOT_REFRESH_SECONDS,
                        help='Seconds between checks for new log rows (default: 5)')
    args = parser.parse_args()
    if not 0 < args.refresh_seconds <= 3600:
        parser.error('--refresh-seconds must be greater than 0 and at most 3600')

    if (args.output / 'population.sqlite').is_file():
        return plot_population(args.output, args.refresh_seconds)

    fig, (ax, ax_error) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.canvas.manager.set_window_title(f'YOLO_FCN live training — {args.output}')
    fig.subplots_adjust(bottom=.12, hspace=.28)
    ax.set_title('YOLO_FCN training — live loss and validation mAP')
    ax.set_ylabel('Loss')
    line, = ax.plot([], [], label='Training mean loss')
    live_line, = ax.plot([], [], color=line.get_color(), alpha=.65, linewidth=1)
    val_markers, = ax.plot([], [], 'o-', color='tab:green', label='Validation loss')
    ax.legend()
    ax_error.set_xlabel('Epoch')
    ax_error.set_ylabel('mAP@0.5 (%) ↑')
    ax_error.set_ylim(0, 1)
    ax_error.ticklabel_format(axis='y', style='plain', useOffset=False)
    val_error_markers, = ax_error.plot([], [], 'o-', color='tab:green',
                                      label='Validation mAP@0.5')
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
            return (line, live_line, val_markers, val_error_markers, status)
        line.set_data([p[3] - 1 + p[4] / (p[5] or progress.max_images)
                       for p in progress.points], [p[1] for p in progress.points])
        live_points = [p for p in progress.points if p[3] == progress.latest_epoch]
        live_line.set_data([p[3] - 1 + p[4] / (p[5] or progress.max_images)
                            for p in live_points], [p[1] for p in live_points])
        validation = []
        validation_map = []
        for record in metrics:
            if record.get('phase') != 'val':
                continue
            try:
                epoch = int(record['epoch'])
                validation.append((epoch, float(record['total'])))
                if record.get('map50') not in (None, ''):
                    validation_map.append((epoch, 100. * float(record['map50'])))
            except (KeyError, ValueError):
                continue
        for artist, pairs in ((val_markers, validation), (val_error_markers, validation_map)):
            artist.set_data(*zip(*pairs)) if pairs else artist.set_data([], [])
        ax_error.set_ylim(0, max(.001, max((y for _, y in validation_map), default=0.) * 1.15))
        latest_map = next((r['map50'] for r in reversed(metrics)
                           if r.get('phase') == 'val' and r.get('map50') not in (None, '')), None)
        ax_error.set_title(
            f'Latest validation mAP@0.5: {100. * float(latest_map):.5f}% — higher is better'
            if latest_map is not None else 'Waiting for validation mAP', fontsize=10)
        ax.relim()
        ax.autoscale_view()
        ax_error.relim()
        ax_error.autoscale_view(scalex=False, scaley=False)
        status.set_text(
            f'{progress.count} log points ({len(progress.points)} displayed); '
            f'epoch {progress.latest_epoch} | refresh every {args.refresh_seconds:g}s'
        )
        return (line, live_line, val_markers, val_error_markers, status)

    animation = FuncAnimation(fig, update, interval=int(args.refresh_seconds * 1000),
                              blit=False, cache_frame_data=False)
    update(None)  # Draw existing training history immediately.
    plt.show()
    return animation


if __name__ == '__main__':
    main()
