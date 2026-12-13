"""Watch training loss and classification error in a separate Matplotlib window.

Run while trainer.py is active:
    python plot_traning.py
    python plot_traning.py --output runs/voc_cpu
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
        with path.open(newline='', encoding='utf-8') as f:
            return list(csv.DictReader(f))
    except (OSError, ValueError):
        return []


def read_progress(path, max_points=4000):
    """Read small logs normally; sample large logs without scanning every row."""
    try:
        size = path.stat().st_size
    except OSError:
        return []
    if size <= 5_000_000:
        return read_csv(path)
    records = []
    with path.open('rb') as handle:
        header = next(csv.reader([handle.readline().decode('utf-8')]))
        start = handle.tell()
        if start >= size:
            return []
        for offset in range(max_points):
            position = start + (size - start - 1) * offset // max(1, max_points - 1)
            handle.seek(position)
            if position > start:
                handle.readline()  # Discard a possibly partial row.
            line = handle.readline()
            if not line:
                continue
            try:
                values = next(csv.reader([line.decode('utf-8')]))
            except (UnicodeDecodeError, csv.Error):
                continue
            if len(values) == len(header):
                records.append(dict(zip(header, values)))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('runs/voc_cpu'))
    args=parser.parse_args()
    fig,(ax,ax_error)=plt.subplots(2,1,figsize=(10,7),sharex=True)
    fig.subplots_adjust(bottom=.12,hspace=.28)
    ax.set_title('YOLO_FCN training — live loss and class error')
    ax.set_ylabel('Loss')
    line,=ax.plot([],[],label='Training mean loss')
    val_markers,=ax.plot([],[], 'o', label='Validation loss (epoch end)')
    ax.legend()
    ax_error.set_xlabel('Elapsed minutes')
    ax_error.set_ylabel('Wrong class (%)')
    ax_error.set_ylim(0,100)
    error_line,=ax_error.plot([],[],label='Training class error')
    val_error_markers,=ax_error.plot([],[],'o',label='Validation class error (epoch end)')
    ax_error.legend()
    status=fig.text(.10,.025,'Waiting for progress.csv...',fontsize=9)
    progress_cache = {'stamp': None, 'records': []}
    metrics_cache = {'stamp': None, 'records': []}

    def cached_rows(path, cache, reader):
        try:
            stat = path.stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            stamp = None
        if stamp != cache['stamp']:
            cache['records'] = reader(path)
            cache['stamp'] = stamp
        return cache['records']

    def update(_):
        points = []
        error_points = []
        epoch_end = {}
        for record in cached_rows(args.output / 'progress.csv', progress_cache, read_progress):
            try:
                minutes = float(record['elapsed_seconds']) / 60
                loss = float(record['mean_loss'])
                epoch = int(record['epoch'])
            except (KeyError,ValueError):
                continue
            points.append((minutes, loss))
            try:
                error_points.append((minutes, float(record['class_error_pct'])))
            except (KeyError, ValueError):
                pass  # Older CSV logs cannot recover classification error.
            # Resumed runs restart the elapsed timer. Keep the maximum per epoch.
            epoch_end[epoch] = max(epoch_end.get(epoch, minutes), minutes)
            latest_epoch = epoch
        if points:
            line.set_data(*zip(*points))
            if error_points:
                error_line.set_data(*zip(*error_points))
            validation_times, validation_losses = [], []
            validation_error_times, validation_errors = [], []
            for record in cached_rows(args.output / 'metrics.csv', metrics_cache, read_csv):
                if record.get('phase') != 'val':
                    continue
                try:
                    minutes = epoch_end[int(record['epoch'])]
                    loss = float(record['total'])
                except (KeyError, ValueError):
                    continue
                validation_times.append(minutes)
                validation_losses.append(loss)
                try:
                    validation_errors.append(float(record['class_error_pct']))
                    validation_error_times.append(minutes)
                except (KeyError, ValueError):
                    pass
            val_markers.set_data(validation_times, validation_losses)
            val_error_markers.set_data(validation_error_times, validation_errors)
            ax.relim()
            ax.autoscale_view()
            status.set_text(
                f"{len(points)} plotted points; latest epoch {latest_epoch} | "
                + ("Class error unavailable in older log entries | " if not error_points else "")
                + "refreshed every 3 seconds"
            )
        return line,val_markers,error_line,val_error_markers,status

    animation=FuncAnimation(fig,update,interval=3000,blit=False,cache_frame_data=False)
    plt.show()
    return animation

if __name__=='__main__':
    main()
