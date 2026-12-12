"""Watch CPU training loss in a separate Matplotlib window (live CSV reader).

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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('runs/voc_cpu'))
    args=parser.parse_args()
    fig,ax=plt.subplots(figsize=(10,5.5))
    fig.subplots_adjust(bottom=.16)
    ax.set_title('YOLO_FCN CPU training — live loss')
    ax.set_xlabel('Elapsed minutes')
    ax.set_ylabel('Loss')
    line,=ax.plot([],[],label='Training mean loss')
    val_markers,=ax.plot([],[], 'o', label='Validation loss (epoch end)')
    ax.legend()
    status=fig.text(.10,.05,'Waiting for progress.csv...',fontsize=9)

    def update(_):
        points = []
        epoch_end = {}
        for record in read_csv(args.output / 'progress.csv'):
            try:
                minutes = float(record['elapsed_seconds']) / 60
                loss = float(record['mean_loss'])
                epoch = int(record['epoch'])
            except (KeyError,ValueError):
                continue
            points.append((minutes, loss))
            # Resumed runs restart the elapsed timer. Keep the maximum per epoch.
            epoch_end[epoch] = max(epoch_end.get(epoch, minutes), minutes)
            latest_epoch = epoch
        if points:
            line.set_data(*zip(*points))
            validation_times, validation_losses = [], []
            for record in read_csv(args.output / 'metrics.csv'):
                if record.get('phase') != 'val':
                    continue
                try:
                    minutes = epoch_end[int(record['epoch'])]
                    loss = float(record['total'])
                except (KeyError, ValueError):
                    continue
                validation_times.append(minutes)
                validation_losses.append(loss)
            val_markers.set_data(validation_times, validation_losses)
            ax.relim()
            ax.autoscale_view()
            status.set_text(
                f"{len(points)} log points; latest epoch {latest_epoch} | refreshed every 3 seconds"
            )
        return line,val_markers,status

    animation=FuncAnimation(fig,update,interval=3000,blit=False,cache_frame_data=False)
    plt.show()
    return animation

if __name__=='__main__':
    main()
