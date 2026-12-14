# YOLO_FCN

A Pascal VOC 2012 object detector with a configurable convolutional network,
averaged-gradient training, and optional NVIDIA CUDA acceleration through CuPy.
It predicts one box per grid cell.

## Experiment settings

Edit **`ExperimentConfig` in [`experiment_config.py`](experiment_config.py)**.
The current preset uses eight convolution layers with mixed 2×2/3×3 filters,
224×224 inputs, a 28×28 grid, batch 32, and a target of 1700 effective epochs.
It contains the dataset/model/output paths, epoch target, batch size, loss and
augmentation strengths, learning-rate and weight-decay curves, retry selection,
noise growth, logging/checkpoint intervals, and enable switches. The schedule is
initialized from the training image count, batch size, and effective epoch
budget; changing the dataset does not change the schedule's relative duration.
`LEARNING_RATE_DECAY_POWER` below 1 retains more learning rate for longer; above
1 decays faster. `WEIGHT_DECAY_POWER` independently adjusts regularization.

```bash
python trainer.py
# Or resume an existing experiment using only its checkpoint filename:
python trainer.py runs/voc0712_gpu_accel_1700/latest.npz
```

The first command starts a fresh experiment in the configured output directory;
existing runs are protected from overwrites. Set `RESUME_WEIGHTS` in the class
if even the filename should be supplied there instead. For a fresh experiment
initialized from another model, set `INITIAL_WEIGHTS` and a fresh `OUTPUT`.
Resume reads the architecture, split, and batch size from the checkpoint;
editable strengths and switches come from the experiment class. Runtime settings
and derived update counts are recorded in `experiment.json` on launch. Existing
CLI overrides remain supported for scripts. Without `--epochs`, the configured
`TOTAL_EPOCHS` is the effective epoch target; an explicit `--epochs N` retains
its additional-epochs meaning.

## Population runner

`python population_train.py` starts the separate population runner. Edit
[`PopulationConfig`](population_config.py): the default is **six independent
members**, replacing the worst **two** with copies of the best two after every
**three validations**. Set `SELECT_EVERY_VALIDATIONS = 1` for every validation.
`RANK_BY = 'loss'` selects the lowest validation total loss; change it to
`'map50'` for highest validation detection mAP. Tied members are retained.
All members reach the same validation epoch before ranking and use the same
held-out images. The dataset split is shared; initialization, training order
and augmentation streams differ by member. A recipient keeps its seed,
epoch/schedule and history after copying, so it can diverge from its donor.

`MAX_ACTIVE_MEMBERS = 3` allows up to three **concurrent worker processes**.
Each worker has its own CUDA network, cuDNN workspace, loader and bounded RAM
cache. Idle workers take the next waiting member, cascading the six-member
population through the active workers. This overlaps CPU preparation and GPU
work rather than running one member at a time. Spawned processes keep CUDA
state isolated; only the coordinator writes population state. Set the cap to
1 for the serial fallback. Worker concurrency does not change gradient
averaging, loss, model architecture or the synchronized selection barrier.

Workers are admitted gradually after warming the real batch shape. Admission
requires the configured GPU allocation budget, context allowance and free-memory
reserve. The defaults cap each worker's CuPy pool at 3072 MiB, allow another
768 MiB for context/library overhead and reserve 768 MiB of free GPU memory.
On this 8 GB GPU the eight-layer model will generally admit fewer than the
three-worker cap; these are configurable limits, not a guaranteed memory-usage
prediction. The coordinator monitors total GPU utilization and temperature,
pauses its workers at 74°C until 65°C or below after at least 30 seconds, and
also takes cooling breaks after 120 seconds of work. Duty-cycle feedback targets
approximately 75% average utilization; instantaneous readings can be higher.
It pauses only its own workers. Runtime samples are saved in
`population_resources.csv`, and worker/job events in `population_workers.jsonl`.
Parallelism is verified, but no end-to-end speedup factor is claimed.

Training, loss, augmentation and decay settings inherit `ExperimentConfig`;
population settings can override them. This wrapper uses population replacement
in place of member-local rollback/noise, keeping members on a common epoch timeline.
The normal `trainer.py` behavior and CPU calculations are unchanged. Experimental
loss changes are not enabled by this addition; they can be applied to the shared
loss implementation or supplied through `PopulationRunner`'s loss factory.

```bash
# Inspect architecture/settings without loading data or starting training:
python population_train.py --dry-run
# Start from learned weights (each member has an independent shuffle stream):
python population_train.py path/to/checkpoint.npz
# Resume the entire population, including an interrupted saved batch:
python population_train.py runs/population_voc0712/population.sqlite
```

The default output is `runs/population_voc0712`. Existing nonempty output
folders are protected. `population.sqlite` is the authoritative resume state:
it stores member positions, scores, lineage, training settings, metrics and
atomic replacement events. Resume uses its saved settings and verifies the
image list/order. Immutable NPZ checkpoints are written before committing state;
obsolete private checkpoints are pruned only after commit. In-flight worker
checkpoints are protected until acknowledged; interruption stops workers before
removing uncommitted files. Exported
`member_00/metrics.csv`, `member_00/config.json` and `member_00/latest.npz`
(and corresponding folders for other members) refresh at validation barriers
and on a clean stop. These individual weight exports are for inference;
resume training with the population database. `best.npz` exports the best
validated model under the configured metric, and `population_events.json`
records donor/recipient scores. Weight exports use hard links where supported,
with atomic copies as a fallback. Single-model viewer/plotter tools can read the
per-member folders; no population training starts unless explicitly launched.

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

For NVIDIA CUDA 12 acceleration on Linux, install the GPU dependencies in the
same environment with `python -m pip install -r requirements-cuda.txt`.
The GPU convolution path uses cuDNN for forward and backward convolution, and
CUDA pooling uses dedicated kernels. This performance backend is entirely
AI-developed; the NumPy CPU implementation is the reference for learning
behavior. Automated CPU/CUDA parity tests and synthetic benchmarks validate
the backend without requiring the project owner to understand kernel internals.
The first GPU call builds cuDNN plans and compiles pooling kernels, so it may
be slower than later calls.

The human-readable NumPy CPU code remains available in `convLayer.py`,
`maxPoolLayer.py`, and `activation.py`. Its existing calculation statements
are unchanged; CUDA dispatch selects the separate acceleration code only when
using `--device cuda`. CPU execution requires no GPU packages. Select it with:

```bash
python trainer.py --device cpu --config model_config_6layer.json --dry-run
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
1.83 GiB). The configured experiment defaults to combined VOC2007+VOC2012 under `VOCdevkit/VOC0712`. To use a copy on another drive,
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

Training reads `trainval.txt` and makes a reproducible, disjoint 90% training / 10%
validation split by default, using the configured seed. Images are shuffled within each split each
epoch. The default validation loss averages all images in the configured holdout. The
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
configured training split and validates on the full holdout every
five epochs and at the end.
Weights update once per batch using the average gradient of 32 images by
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
  --dataset VOCdevkit/VOC0712 --train-fraction 0.9 --batch-size 32 \
  --epochs 1700 --checkpoint-every 256 --log-every 100 \
  --output runs/voc0712_batch32_1700
```

The 10% holdout is selected reproducibly using `--seed`. See
[`TRAINING_IMPROVEMENTS.md`](TRAINING_IMPROVEMENTS.md) for what to test next and why.
Five consecutive validation checks without improvement trigger a retry. The
trainer restores the lowest-loss checkpoint **among those five checks**, keeps
all progress through that point, and discards only the suffix after it. The
selected point becomes the next retry baseline; `best.npz` separately preserves
the all-time lowest validation loss. Selection uses validation loss only.
`rollback_candidate.npz` holds just the current window's best weights, so five
candidate checkpoints do not accumulate. Old runs start a fresh window on their
first restart because previous candidate weights were never stored.

The effective epoch count rewinds to the selected checkpoint. A separate attempt
ID keeps new image orders/augmentation seeds unique and logs unambiguous.
Retries consume wall time without advancing retained progress. After five
selections in one stalled stretch, the trainer restores the best checkpoint
found in that search and continues forward without noise or another rewind.
The plot marks that forced continuation black. Further retries are disabled
until validation improves beyond the selected baseline. `MAX_ROLLBACKS` controls
this per-stretch limit; zero retains the unlimited policy.

Learning rate and weight decay follow smooth cosine schedules over the highest
effective epoch reached, independent of rollback count. They weaken toward zero
near the configured epoch target; repeated retries at one point do not keep
reducing them. Random perturbations alone increase on rollback: their starting
strength is 1%, with each retry closing 20% of the remaining gap to the 5% cap.
Set the corresponding `ENABLE_*` switches or strengths in `ExperimentConfig`.
The restored model trains on newly shuffled batches. `best.npz` is never
perturbed. Checkpoint metadata preserves retry, schedule, and epoch state for
crash recovery. Running processes adopt edits only after restart.
The six-layer config now enables box-aware training augmentation: independent
50% chances of a horizontal flip and a 90°, 180°, or 270° rotation, plus up to
15% brightness and contrast variation and 10% saturation variation. Bounding
boxes move with flipped and rotated images; validation images are never
augmented. The transform is reproducible from the run seed,
epoch, and image position, including after an in-epoch checkpoint resume.
Remove the `augmentation` object from a copied config to run a no-augmentation
comparison. Crops are not enabled. Quarter-turn rotations require square inputs.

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
| `--device {cpu,cuda}` | `cuda` | Select NumPy CPU execution or CuPy CUDA execution. |
| `--epochs N` | `1` | Number of additional completed epochs to attempt. |
| `--train-limit N` | `0` | Training images per epoch. Zero uses the full split. |
| `--val-limit N` | `0` | Validation images per epoch. Zero uses the full split. A limit samples a new shuffled subset each epoch. |
| `--train-fraction F` | `0.9` | Fraction of VOC `trainval` images used for training; the rest are validation. |
| `--batch-size N` | `32` | Images whose gradients are averaged before each weight update. |
| `--validate-every N` | `5` | Validate every N epochs and at the final epoch of this command. |
| `--prefetch-batches N` | `2` | Decoded batches prepared ahead on a loader thread. Zero disables prefetch. |
| `--no-disk-cache` | Off | Disable the reusable decoded-image and annotation cache under the output directory. |
| `--fixed-subset` | Off | Reuse the same limited training subset each epoch while reshuffling its order. |
| `--no-validation` | Off | Skip validation. Only the training split is required. |
| `--learning-rate RATE` | `0.001` | Initial update step size; cosine decay follows effective progress. |
| `--weight-decay RATE` | `0.0001` | Initial weight shrinkage coefficient; its own cosine curve weakens it. |
| `--rollback-noise FRACTION` | `0.01` | Initial random strength; `0` disables perturbation. |
| `--rollback-max-noise FRACTION` | `0.05` | Ceiling for gradually increasing random strength. |
| `--rollback-noise-factor F` | `0.8` | Fraction of the remaining gap to the ceiling after a retry. |
| `--seed N` | `42` | Weight initialization and training order for a fresh model. |
| `--output PATH` | `runs/voc0712_experiment` | Directory for checkpoints and CSV logs. |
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
| `metrics.csv` | Per-epoch loss, class error, grid assignment counts, and validation `map50` and `ap50_<class>` scores. |
| `progress.csv` | Training loss and class error progress at the configured logging interval. Read by the live plot. |

### Detection mAP

Each validation pass reports **VOC-style mAP at IoU 0.5** and writes AP for
each class to `metrics.csv`. Values range from zero to one. AP integrates
the interpolated precision-recall curve over detections ranked by confidence.
Each detection can match one box of the same class, and duplicate matches
count as false positives. Difficult annotations are ignored, and classes
without non-difficult ground truth in the evaluated images have blank AP.

Evaluation uses all valid decoded boxes from the selected validation images,
before NMS or the viewer's confidence and display limits. It uses the
resized image's box coordinates and all its original annotations, including
objects that share a training grid cell. Use `--val-limit 0` to evaluate the
full holdout for comparisons across epochs. `best.npz` still tracks the lowest
validation loss.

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
python plot_traning.py --output runs/voc0712_batch32_1700
```

Open this in a second terminal while the trainer is running. Pass the same
`--output` directory used by the trainer; the default is `runs/voc_cpu`.
The plot reads `progress.csv` for training loss and `metrics.csv` for
validation markers. It refreshes every five seconds and reads only new
progress rows after startup. Use `--refresh-seconds 1` for faster updates.
New runs keep the first and last detailed progress point per completed epoch;
`metrics.csv` already holds the epoch mean. The x-axis shows effective epochs.
After rollback the discarded suffix stays visible in translucent red, the
selected validation point is orange, the five-retry forced continuation is black,
and the new blue branch starts from the
same effective epoch. Historical attempts retain their original values. `rollback_events.csv` contains just the small reset log;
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
