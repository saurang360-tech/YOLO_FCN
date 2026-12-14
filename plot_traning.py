"""Watch training and validation loss/class error while trainer.py runs.

    python plot_traning.py --output runs/voc0712_6layer_aug_rot
    python plot_traning.py --output runs/voc0712_6layer_aug_rot --refresh-seconds 1
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from rollback_training import epoch_coordinates, kept_epoch
from experiment_config import ExperimentConfig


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

    fig, (ax, ax_error) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.canvas.manager.set_window_title(f'YOLO_FCN live training — {args.output}')
    fig.subplots_adjust(bottom=.12, hspace=.28)
    ax.set_title('YOLO_FCN training — live loss and class error')
    ax.set_ylabel('Loss')
    line, = ax.plot([], [], label='Training mean loss')
    pruned_line, = ax.plot([], [], color='red', alpha=.3, linewidth=1,
                           label='Discarded training attempt')
    live_line, = ax.plot([], [], color=line.get_color(), alpha=.65, linewidth=1)
    val_markers, = ax.plot([], [], 'o', color='tab:green', label='Validation loss (epoch end)')
    pruned_val, = ax.plot([], [], 'o', color='red', alpha=.5, markersize=4,
                          label='Discarded validation')
    selected_val, = ax.plot([], [], 'o', color='orange', markersize=6,
                            label='Selected retry checkpoint', zorder=5)
    committed_val, = ax.plot([], [], 'o', color='black', markersize=6,
                             label='Retry limit: best committed', zorder=6)
    ax.legend()
    ax_error.set_xlabel('Effective epoch (rewinds to selected checkpoint on rollback)')
    ax_error.set_ylabel('Wrong class (%)')
    ax_error.set_ylim(0, 100)
    error_line, = ax_error.plot([], [], label='Training class error')
    pruned_error_line, = ax_error.plot([], [], color='red', alpha=.3, linewidth=1)
    live_error_line, = ax_error.plot([], [], color=error_line.get_color(), alpha=.65, linewidth=1)
    val_error_markers, = ax_error.plot([], [], 'o', color='tab:green', label='Validation class error (epoch end)')
    pruned_val_error, = ax_error.plot([], [], 'o', color='red', alpha=.5, markersize=4)
    selected_val_error, = ax_error.plot([], [], 'o', color='orange', markersize=6,
                                      label='Selected retry checkpoint', zorder=5)
    committed_val_error, = ax_error.plot([], [], 'o', color='black', markersize=6,
                                        label='Retry limit: best committed', zorder=6)
    ax_error.legend()
    status = fig.text(.10, .025, 'Waiting for progress.csv...', fontsize=9)
    progress = ProgressTail()
    metrics_stamp = None
    metrics = []
    events_stamp = None
    events = []

    def update(_):
        nonlocal metrics_stamp, metrics, events_stamp, events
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
        events_path = args.output / 'rollback_events.csv'
        try:
            stat = events_path.stat()
            event_stamp = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            event_stamp = None
        if event_stamp != events_stamp:
            events = read_csv(events_path)
            events_stamp = event_stamp

        if not progress.points:
            return (line, pruned_line, live_line, val_markers, pruned_val,
                    error_line, pruned_error_line, live_error_line,
                    val_error_markers, pruned_val_error, selected_val, selected_val_error, status)
        pruned_epochs = set()
        selected_epochs = set()
        for event in events:
            try:
                pruned_epochs.update(range(int(event['start_epoch']), int(event['end_epoch']) + 1))
                if event.get('kind') != 'give_up':
                    selected_epochs.add(int(event.get('selected_epoch') or event['best_epoch']))
            except (KeyError, ValueError):
                continue
        compact_mode = events_path.is_file()
        coordinates = epoch_coordinates(progress.latest_epoch, events)
        if compact_mode:
            train_rows = []
            completed_epochs = set()
            for record in metrics:
                if record.get('phase') != 'train':
                    continue
                try:
                    epoch = int(record['epoch'])
                    train_rows.append((coordinates[epoch], float(record['total']),
                                       float(record['class_error_pct']) if record.get('class_error_pct') else None,
                                       epoch))
                    completed_epochs.add(epoch)
                except (KeyError, ValueError):
                    continue
            # Reconnect every new blue branch to its actual restored checkpoint.
            by_epoch = {row[3]: row for row in train_rows}
            roots = {int(event['trigger_epoch']) + 1:
                     by_epoch.get(int(event.get('selected_epoch') or event['best_epoch']))
                     for event in events}
            for event in events:
                if event.get('kind') == 'give_up':
                    root = roots.get(int(event['trigger_epoch']) + 1)
                    if root is not None:
                        roots[int(event['trigger_epoch']) + 1] = (
                            coordinates[int(event['trigger_epoch'])], *root[1:])
            anchored = []
            for row in train_rows:
                root = roots.get(row[3])
                if root is not None:
                    anchored.append(root)
                anchored.append(row)
            train_rows = anchored
            line.set_data([p[0] for p in train_rows],
                          [p[1] if p[3] not in pruned_epochs else float('nan') for p in train_rows])
            pruned_line.set_data([p[0] for p in train_rows],
                                 [p[1] if p[3] in pruned_epochs else float('nan') for p in train_rows])
            error_line.set_data([p[0] for p in train_rows],
                                [p[2] if p[3] not in pruned_epochs and p[2] is not None
                                 else float('nan') for p in train_rows])
            pruned_error_line.set_data([p[0] for p in train_rows],
                                       [p[2] if p[3] in pruned_epochs and p[2] is not None
                                        else float('nan') for p in train_rows])
            active = [p for p in progress.points
                      if p[3] == progress.latest_epoch and p[3] not in completed_epochs]
            if active:
                root_epoch = roots.get(progress.latest_epoch) or by_epoch.get(progress.latest_epoch - 1)
                live_line.set_data(
                    ([root_epoch[0]] if root_epoch else []) +
                    [coordinates[p[3]] - 1 + p[4] / (p[5] or progress.max_images) for p in active],
                    ([root_epoch[1]] if root_epoch else []) + [p[1] for p in active])
            else:
                live_line.set_data([], [])
            live_error = [p for p in active if p[2] is not None]
            live_error_line.set_data(
                [coordinates[p[3]] - 1 + p[4] / (p[5] or progress.max_images) for p in live_error],
                [p[2] for p in live_error])
        else:
            line.set_data([coordinates[p[3]] for p in progress.points], [p[1] for p in progress.points])
            error_points = [p for p in progress.points if p[2] is not None]
            error_line.set_data([coordinates[p[3]] for p in error_points], [p[2] for p in error_points])

        validation = []
        validation_error = []
        discarded_validation = []
        discarded_error = []
        selected_validation = []
        selected_error = []
        committed_validation = []
        committed_error = []
        for record in metrics:
            if record.get('phase') != 'val':
                continue
            try:
                epoch = int(record['epoch'])
                position = coordinates[epoch]
                target = (discarded_validation if epoch in pruned_epochs else
                          selected_validation if epoch in selected_epochs else validation)
                target.append((position, float(record['total'])))
                if record.get('class_error_pct'):
                    error_target = (discarded_error if epoch in pruned_epochs else
                                    selected_error if epoch in selected_epochs else validation_error)
                    error_target.append((position, float(record['class_error_pct'])))
            except (KeyError, ValueError):
                continue
        val_by_epoch = {int(record['epoch']): record for record in metrics
                        if record.get('phase') == 'val'}
        for event in events:
            if event.get('kind') == 'give_up':
                position = coordinates.get(int(event['trigger_epoch']))
                if position is None:
                    continue
                committed_validation.append((position, float(event['selected_val'])))
                selected_record = val_by_epoch.get(int(event['selected_epoch']), {})
                if selected_record.get('class_error_pct'):
                    committed_error.append((position, float(selected_record['class_error_pct'])))
        for artist, pairs in ((val_markers, validation), (pruned_val, discarded_validation),
                              (val_error_markers, validation_error), (pruned_val_error, discarded_error),
                              (selected_val, selected_validation), (selected_val_error, selected_error),
                              (committed_val, committed_validation), (committed_val_error, committed_error)):
            artist.set_data(*zip(*pairs)) if pairs else artist.set_data([], [])
        ax.relim()
        ax.autoscale_view()
        status.set_text(
            f'{progress.count} log points ({len(progress.points)} displayed); '
            f'effective epoch {kept_epoch(progress.latest_epoch, events)} '
            f'(attempt {progress.latest_epoch}) | {len(events)} rollbacks | '
            f'refresh every {args.refresh_seconds:g}s'
        )
        return (line, pruned_line, live_line, val_markers, pruned_val,
                error_line, pruned_error_line, live_error_line,
                val_error_markers, pruned_val_error, selected_val, selected_val_error, status)

    animation = FuncAnimation(fig, update, interval=int(args.refresh_seconds * 1000),
                              blit=False, cache_frame_data=False)
    update(None)  # Draw existing training history immediately.
    plt.show()
    return animation


if __name__ == '__main__':
    main()
