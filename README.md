# YOLO_FCN

A CPU-only NumPy object detector for Pascal VOC 2012. It trains a configurable
convolutional network with SGD and predicts one box per grid cell.

## Setup and training

Install the dependencies, then point the trainer at a local `VOCdevkit` or
`VOC2012` directory. The dataset should contain `JPEGImages`, `Annotations`,
and `ImageSets/Main`.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python trainer.py --config model_config.json --dry-run
python trainer.py --dataset VOCdevkit --epochs 1 --train-limit 4 --val-limit 2
```

The trainer writes metrics, progress, and checkpoints under `runs/voc_cpu` by
default. Use `--resume` to continue from a saved training position or
`--init-weights` to start a new run using saved weights. When resuming a partial
epoch, reuse the original `--train-limit` and `--fixed-subset` settings.

## Visualization

```bash
python dataset_visuliser.py --dataset VOCdevkit
python plot_traning.py --output runs/voc_cpu
python prediction_viewer.py --dataset VOCdevkit --checkpoint runs/voc_cpu/latest.npz
```

The dataset browser displays VOC annotations. The live plot reads training
and validation CSV files. The prediction viewer compares checkpoint predictions
with annotations and applies class-aware non-maximum suppression.

## Model layout

The network takes an RGB tensor in `(3, H, W)` order and returns a
`(5 + num_classes, S, S)` grid. Each cell contains an objectness logit,
four linear box values, and class logits. The box center uses offsets
relative to the cell, and width and height are fractions of the image.

The architecture must produce the configured grid size using valid
convolutions and optional max pooling. Filter groups within a layer share
kernel dimensions and stride. `DetectionLoss` assigns VOC boxes to grid
cells and ignores difficult objects unless a trainable object occupies
the same cell.
