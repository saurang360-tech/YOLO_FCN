# YOLO_FCN

A Pascal VOC 2012 object detector with a configurable convolutional network,
averaged-gradient training, and optional NVIDIA CUDA acceleration through CuPy.
It predicts one box per grid cell.

## Setup

Run these commands from the repository root. Create a separate `.venv` on
each machine.

### Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q tests
```

If your installation uses the Windows Python Launcher, you can use
`py -3 -m venv .venv` to create the environment. If PowerShell blocks
activation, run the environment's Python directly.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q tests
```

Start a new shell or run `deactivate` to leave the active environment. In a
new shell, activate it again before running the training and viewer commands.

The viewers need a graphical desktop. The annotation and prediction viewers
use Tkinter for file dialogs. Run `python -m tkinter` to check that Tkinter is
available in your Python environment.

## Dataset and first run

This repository includes Pascal VOC 2012 under `VOCdevkit/VOC2012` (about
1.83 GiB). The trainer defaults to `VOCdevkit`. To use a copy on another drive,
point `--dataset` at either `VOCdevkit` or its `VOC2012` subdirectory.
See the [PASCAL VOC project](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/)
for attribution and the image-source terms.

```text
VOCdevkit/
  VOC2012/
    Annotations/
    JPEGImages/
    ImageSets/
      Main/
        train.txt
        val.txt
        trainval.txt
```

Training reads `trainval.txt` and makes a reproducible, disjoint 60% training / 40%
validation split using `--seed`. Images are shuffled within each split each
epoch. The default validation loss averages all images in the 40% split. The
prediction viewer defaults to this same `run-val` split when you open a new
checkpoint; its `--split run-train` option shows the corresponding training set.
The annotation browser continues to use the official VOC splits.

```bash
python trainer.py --config model_config.json --dry-run
python trainer.py --dataset VOCdevkit --epochs 1 --train-limit 4 --val-limit 2 --output runs/voc_smoke
python trainer.py --dataset VOCdevkit --epochs 5 --output runs/voc_cpu
```

The dry run checks the architecture without opening the dataset. The smoke run
trains on four images and validates on two. The last command trains on the
full 60% training split and validates on the full 40% validation split every
five epochs and at the end.
Weights update once per batch using the average gradient of 25 images by
default; the final shorter batch is averaged over its actual image count.

### Combined VOC2007 + VOC2012 detection data

For a larger 20-class training pool, download the official [VOC2007
train/validation archive](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/)
and build `VOCdevkit/VOC0712`:

```bash
curl -fL --retry 3 -o VOCtrainval_06-Nov-2007.tar \
  https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar
python prepare_voc0712.py --archive VOCtrainval_06-Nov-2007.tar
python trainer.py --device cuda --config model_config_6layer.json --dry-run
```

The builder reads the 5,011 VOC2007 and 11,540 VOC2012 **trainval** JPEGs,
removes exact duplicate photos, and keeps only their detection XML annotations
and the three split lists. The current result has **16,548 labeled photos**
after excluding three duplicate VOC2007 photos. It does not include
VOC2007 test images or segmentation masks. VOC2012 photos/annotations are
hard-linked where possible, so the combined set does not duplicate their data.
Delete the downloaded tar after the builder succeeds. The dataset is ignored by
Git and can be rebuilt on another computer with the same commands.

For a new six-layer run on this dataset, use a new output directory and
specify the split explicitly; the historical runs used a different dataset and
their losses should not be compared directly:

```bash
python trainer.py --device cuda --config model_config_6layer.json \
  --dataset VOCdevkit/VOC0712 --train-fraction 0.9 --batch-size 8 \
  --epochs 100 --output runs/voc0712_6layer_aug
```

The 10% holdout is selected reproducibly using `--seed`. See
[`TRAINING_IMPROVEMENTS.md`](TRAINING_IMPROVEMENTS.md) for what to test next and why.
On new trainer launches, five consecutive validation checks without a new
lowest loss restore the best weights. Epoch numbers continue forward, and
the shuffled batches give the restored weights a new attempt. The learning
rate stays unchanged by default; `--rollback-lr-factor 0.5` halves it on
each rollback. Use `--rollback-patience N` to change the five-check wait or
`--rollback-patience 0` to disable rollback. `--rollback-max N` limits the
number of retries (default 0 means no limit before the epoch budget ends).
Rollback state is saved in `latest.npz` for crash recovery. An already-running
trainer keeps the behavior it started with until it is restarted.
The six-layer config now enables box-aware training augmentation: independent
50% chances of a horizontal flip and a 90°, 180°, or 270° rotation, plus up to
15% brightness and contrast variation and 10% saturation variation. Bounding
boxes move with flipped and rotated images; validation images are never
augmented. The transform is reproducible from the run seed,
epoch, and image position, including after an in-epoch checkpoint resume.
Remove the `augmentation` object from a copied config to run a no-augmentation
comparison. Crops are not enabled. Quarter-turn rotations require square inputs.

### Experimental two-stage training

`train_two_stage.py` is a separate trainer. With `--two-stage`, it trains
objectness and grid-cell classes for two epochs, then trains objectness,
classes, and boxes together for two epochs. It repeats that cycle. The
first validation runs only after **two full cycles** (epoch 8 by default),
then after each complete cycle (epochs 12, 16, etc.). Validation always uses
the full detection loss. The default run has 12 total epochs, with
`--stage-epochs N` and `--epochs N` controlling phase length and total length;
the total must contain at least two whole cycles. Without `--two-stage`,
the file runs ordinary joint training for comparison. Its checkpoints and
logs have the same format as the main trainer, but it has no rollback policy.
The phase's optimization loss omits boxes during grid/class epochs. Use the
experiment-specific plot below for a consistent **full detection loss** in
both phases; it reconstructs completed epoch means from the logged components
and the active epoch mean from checkpoint sums. Validation uses that same full
loss, with its first point at epoch 8.

To start a **new** experiment from a saved checkpoint, use a fresh output
directory. This command is an example; it does not affect an existing run:

```bash
python train_two_stage.py --two-stage \
  --init-weights runs/voc0712_6layer_aug_rot/best.npz \
  --dataset VOCdevkit/VOC0712 --output runs/two_stage_experiment
```

Open its independent live plot with:

```bash
python plot_two_stage.py --output runs/two_stage_experiment
```

To resume this experiment after interruption, use
`python train_two_stage.py --resume runs/two_stage_experiment/latest.npz
--output runs/two_stage_experiment`. The mode, stage length, and total epoch
target are read from its checkpoint. Image order changes each epoch; an
in-epoch resume reproduces that epoch's order and position.

## NVIDIA CUDA on Fedora

Run `nvidia-smi` to check the GPU and driver. Install the CuPy wheel that
matches your CUDA setup in the same Python environment as the trainer.
The commands below use the CUDA 12 wheel, as in
[natural-images-cnn](https://github.com/saurang360-tech/natural-images-cnn#optional-nvidia-gpu-training).

```bash
nvidia-smi
python -m pip install "cupy-cuda12x[ctk]"
python trainer.py --device cuda --dry-run
python trainer.py --device cuda --dataset VOCdevkit --epochs 1 --train-limit 4 --val-limit 2 --output runs/voc_cuda
python prediction_viewer.py --device cuda --dataset VOCdevkit --checkpoint runs/voc_cuda/latest.npz
```

The CUDA dry run exercises forward and backward passes before opening the
dataset. The GPU handles batched model layers, detection loss, backpropagation,
and parameter updates. Dataset loading and target assignment run on the CPU,
with background prefetch and a reusable decoded-sample cache. Prediction
display runs on the CPU. The same checkpoints work on both devices. See the
[CuPy installation guide](https://docs.cupy.dev/en/stable/install.html) for
compatible driver and wheel versions.

## Trainer options

| Option | Default | Purpose |
| --- | --- | --- |
| `--dataset PATH` | `VOCdevkit` | Path to `VOCdevkit` or `VOC2012`. |
| `--config PATH` | Built-in architecture | Use a JSON model configuration. See `model_config.json`. |
| `--device {cpu,cuda}` | `cpu` | Select NumPy CPU execution or CuPy CUDA execution. |
| `--epochs N` | `1` | Number of additional completed epochs to attempt. |
| `--train-limit N` | `0` | Training images per epoch. Zero uses the full split. |
| `--val-limit N` | `0` | Validation images per epoch. Zero uses the full split. A limit samples a new shuffled subset each epoch. |
| `--train-fraction F` | `0.6` | Fraction of VOC `trainval` images used for training; the rest are validation. |
| `--batch-size N` | `25` | Images whose gradients are averaged before each weight update. |
| `--validate-every N` | `5` | Validate every N epochs and at the final epoch of this command. |
| `--prefetch-batches N` | `2` | Decoded batches prepared ahead on a loader thread. Zero disables prefetch. |
| `--no-disk-cache` | Off | Disable the reusable decoded-image and annotation cache under the output directory. |
| `--fixed-subset` | Off | Reuse the same limited training subset each epoch while reshuffling its order. |
| `--no-validation` | Off | Skip validation. Only the training split is required. |
| `--learning-rate RATE` | `0.001` | Averaged-gradient update step size. |
| `--seed N` | `42` | Weight initialization and training order for a fresh model. |
| `--output PATH` | `runs/voc_cpu` | Directory for checkpoints and CSV logs. |
| `--resume PATH` | None | Continue from the epoch or image position in a checkpoint. |
| `--init-weights PATH` | None | Start a fresh run using checkpoint weights. |
| `--log-every N` | `1` | Log progress every N images and at the end of the split. Zero disables per-image progress and the live training CSV. |
| `--checkpoint-every N` | `25` | Save after a completed batch once at least N images have passed since the last save. Zero disables this trigger. |
| `--checkpoint-seconds SECONDS` | `300` | Save after a completed batch once the interval has elapsed. Zero disables this trigger. |
| `--cache-images N` | `16` | Maximum decoded samples kept in memory per split. Zero disables caching. |
| `--dry-run` | Off | Build and validate the model without opening the dataset or writing run files. |

Use `--cache-images 0` to minimize RAM use. Increase `--log-every` to reduce
console and CSV writes. Periodic checkpoints are saved at completed batch
boundaries when either enabled trigger is reached. A crash during a batch can
lose work since the last checkpoint. The trainer also saves at epoch boundaries.
The disk cache is populated as images are first used and reused on later epochs
and after resuming a run. It stores resized RGB images and parsed annotations
under the run's `sample_cache` directory, which does not enter Git.

### Run files

| File | Contents |
| --- | --- |
| `config.json` | The architecture used by the run. |
| `latest.npz` | Most recent saved model and training position. |
| `best.npz` | Model with the lowest recorded validation loss. Produced when validation runs. |
| `metrics.csv` | Per-epoch training and validation loss, class error percentage, and grid assignment counts. |
| `progress.csv` | Training loss and class error progress at the configured logging interval. Read by the live plot. |

### Resume or train from saved weights

```bash
python trainer.py --resume runs/voc_cpu/latest.npz --output runs/voc_cpu --epochs 2
python trainer.py --init-weights runs/voc_cpu/best.npz --output runs/voc_finetune --epochs 2
```

When resuming, use the original dataset and output directory to continue the
same run and logs. Omit `--config` because the checkpoint supplies the model
configuration. Keep the original `--train-fraction`, `--batch-size`,
`--train-limit`, `--val-limit`, `--fixed-subset`, and `--no-validation` settings.
The partial epoch counts toward the requested
additional epochs. After Ctrl+C, work since the most recent save must be
repeated.

Initializing from weights resets the epoch counter, partial progress, and
best validation score. Choose a fresh output directory. When the output
would otherwise be `runs/voc_cpu`, the trainer uses `runs/voc_cpu_finetune`.
The checkpoint supplies the architecture and seed in both modes. Pass
`--learning-rate` again if you want to keep a custom rate.
Checkpoints from the earlier official train/val split cannot be resumed with
this trainer. Start a fresh run in a new output directory to evaluate the new
split fairly.

## Viewers

### YOLO prediction viewer

```bash
python prediction_viewer.py --dataset VOCdevkit --checkpoint runs/voc_cpu/latest.npz
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--checkpoint PATH` | File picker | Select a trainer `.npz` checkpoint. |
| `--dataset PATH` | Auto-detect or folder picker | Select the VOC root. |
| `--device {cpu,cuda}` | `cpu` | Select the inference device. |
| `--split {train,val,trainval,run-train,run-val}` | `run-val` for new checkpoints | Choose official VOC or this run's 60/40 split. |
| `--threshold VALUE` | `0.25` | Initial confidence cutoff from zero to one. |
| `--iou VALUE` | `0.5` | Initial overlap cutoff for non-maximum suppression, from zero to one. |
| `--max-detections N` | `30` | Maximum predictions displayed per image. |
| `--shuffle` | Off | Shuffle browse order at startup. |

- **Browse** with Previous, Next, Random, the Left and Right arrows, or R.
  Type a one-based position in Index and press Enter to jump.
- **Confidence** filters predictions by objectness times class probability.
  Lower it to see weaker predictions.
- **NMS overlap** controls how much two boxes of the same class can overlap
  before the weaker box is suppressed. Lower values remove more overlaps.
  Use the **NMS** checkbox to disable suppression.
- **Boxes** and **Labels** control the overlays. **Reset filters** restores
  the startup thresholds and enables all three checkboxes.
- **Inspect a prediction** by clicking its box to see its confidence,
  objectness, class probability, and grid position. The image panels share
  their zoom and pan.

### VOC annotation browser

```bash
python dataset_visuliser.py --dataset VOCdevkit --split train --size 128
```

Omit `--dataset` to auto-detect a local VOC root or choose a folder.
`--split` accepts `train` (default), `val`, or `trainval`.
`--size N` resizes to N × N. Omit it for native resolution.
`--shuffle` randomizes browse order.

Use Previous, Next, Random, the Left and Right arrows, or R to browse.
Enter a one-based index to jump. Toggle Boxes and Labels independently.
The annotation panel shows box coordinates and the difficult and truncated
flags from VOC.

### Live training loss

```bash
python plot_traning.py --output runs/voc0712_6layer_aug_rot
```

Open this in a second terminal while the trainer is running. Pass the same
`--output` directory used by the trainer; the default is `runs/voc_cpu`.
The plot reads `progress.csv` for training loss and `metrics.csv` for
validation markers. It refreshes every five seconds and reads only new
progress rows after startup. Use `--refresh-seconds 1` for faster updates.
New runs keep the first and last detailed progress point per completed epoch;
`metrics.csv` already holds the epoch mean. If a rollback happens, its
discarded epoch means appear as faint red training segments and its validation
checks as red dots. `rollback_events.csv` contains just the small reset log;
no additional weight files are created.
The lower panel shows class error percentage: the share of assigned,
non-difficult objects whose predicted class is wrong. This does not measure
bounding-box accuracy or false positives. Older logs do not contain historical
class error values; new training entries include them.
Keep `--log-every` above zero when you want live training points. Use the
Matplotlib toolbar to pan, zoom, or restore the full plot.

Run any script with `--help` to see its options in the terminal.

## Customize the model

Copy `model_config.json`, edit it, and pass it to a fresh run with
`--config PATH`. Use `--dry-run` to check the resulting shape first.
`model_config_6layer.json` is a deeper 6-convolution experiment that keeps
the same 128-pixel input and 14×14 output grid and enables training-only
augmentation. It must start from fresh weights because the old checkpoints
have a different architecture:

```bash
python trainer.py --device cuda --config model_config_6layer.json --dry-run
python trainer.py --device cuda --config model_config_6layer.json \
  --dataset VOCdevkit/VOC0712 --train-fraction 0.9 --batch-size 8 \
  --epochs 100 --output runs/voc0712_6layer_aug
```

`model_config_8layer_224.json` is an 8-stage experiment with 224×224 input,
three 2×2 max-pools, parallel 2×2 and 3×3 filters in the first seven stages,
and a 28×28 detection grid. Start it from fresh weights and reduce batch size
to fit GPU memory. Check it with `--dry-run` before training.

| Field | Meaning |
| --- | --- |
| `input_shape` | RGB input in `[3, height, width]` order. Images are resized to match. |
| `grid_size` | Expected width and height of the square output grid. The architecture must produce this size. |
| `num_classes` | Class channels. The bundled dataset and viewers use the 20 VOC classes in the order defined in `vocDataset.py`. |
| `architecture` | Ordered list of convolution stages, each with `filter_groups`, an `activation`, and optional `pool`. |
| `filter_groups` | Each group sets `count`, `kernel`, and optional `stride` (default `1`). Groups with different kernels run as parallel branches and must produce the same spatial size. |
| `pool` | `null` or an object with `kernel` and optional `stride`. Pool stride defaults to its kernel size. |
| `padding` | `valid` (default) or `same` for convolutions that preserve spatial size when stride is 1. |
| `augmentation` | Optional training-only horizontal flip and quarter-turn rotation probabilities, plus brightness, contrast, and saturation jitter amounts in `[0,1]`. Omit to disable. |

Kernel sizes and strides accept a single integer or a pair in height, width
order. The final stage needs
`5 + num_classes` filters, a linear activation, and `pool: null`.
Each output cell holds one objectness logit, four raw box values, and the
class logits. Box centers are offsets relative to the cell. Width and
height are fractions of the image dimensions. The trainer keeps the largest
object when several trainable objects share a cell and ignores cells with
only difficult objects.

To switch a hidden layer's activation, edit its `activation` field.
Built-ins are `relu`, `leaky_relu`, and `linear` (also named `identity` or
`none`). To add a custom activation, call
`register(name, forward, backward)` in `activation.py` after defining
both functions. The function signatures are `forward(z, xp)` and
`backward(z, gradient, xp)`. Use `xp` for array operations so the same
functions run on NumPy and CuPy. Register the name before constructing or
loading a model that uses it.
