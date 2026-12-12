# YOLO_FCN

A NumPy object detector for Pascal VOC 2012 with optional NVIDIA CUDA
acceleration through CuPy. It trains a configurable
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
The trainer caches up to 16 decoded images per split by default. Use
`--cache-images 0` to disable caching when minimizing RAM use.

## NVIDIA CUDA on Fedora

The default device is CPU. On a system with a working NVIDIA driver, run
`nvidia-smi` and install the CuPy wheel for your driver and CUDA version in
the same Python environment as the trainer. For CUDA 12, use the same setup as
[natural-images-cnn](https://github.com/saurang360-tech/natural-images-cnn#optional-nvidia-gpu-training).

```bash
nvidia-smi
python -m pip install 'cupy-cuda12x[ctk]'
python trainer.py --device cuda --dry-run
python trainer.py --device cuda --epochs 1 --train-limit 4 --val-limit 2 --output runs/voc_cuda
python prediction_viewer.py --device cuda --checkpoint runs/voc_cuda/latest.npz
```

CUDA runs convolutions, activation functions, max pooling, backpropagation, and
parameter updates on the GPU. Dataset loading, target assignment, and detection
loss run on the CPU. The same `.npz` checkpoints work on either device.
See the [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html)
for driver and wheel requirements.

## Visualization

```bash
python dataset_visuliser.py --dataset VOCdevkit
python plot_traning.py --output runs/voc_cpu
python prediction_viewer.py --dataset VOCdevkit --checkpoint runs/voc_cpu/latest.npz
```

The dataset browser displays VOC annotations. The live plot reads training
and validation CSV files. The prediction viewer compares checkpoint predictions
with annotations. Adjust the confidence cutoff and the overlap threshold used
by non-maximum suppression (NMS), or click a displayed prediction to inspect
its scores. The two image panels share their zoom.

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

To change a hidden layer's activation, edit its `activation` in
`model_config.json` and pass `--config model_config.json` when starting a new
run. Built-ins include `relu`, `leaky_relu`, and `linear`. To add one, register
its forward function and gradient in `activation.py`. Use the provided `xp`
argument for array operations on either device. Keep the detector output layer
linear for the existing loss and decoder.
