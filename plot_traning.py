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

    def update(_):
        points = []
        error_points = []
        epoch_end = {}
        for record in read_csv(args.output / 'progress.csv'):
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
                f"{len(points)} log points; latest epoch {latest_epoch} | "
                + ("Class error unavailable in older log entries | " if not error_points else "")
                + "refreshed every 3 seconds"
            )
        return line,val_markers,error_line,val_error_markers,status

    animation=FuncAnimation(fig,update,interval=3000,blit=False,cache_frame_data=False)
    plt.show()
    return animation

if __name__=='__main__':
    main()
