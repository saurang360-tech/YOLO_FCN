# YOLO_FCN experiment log

Updated 2026-12-13. This log records measured results separately from ideas for the next experiment. `runs/` is ignored by Git; older run CSV files were cleared to recover disk space. The retained 60/40 best checkpoint is local at `checkpoints/voc_60_40_best.npz` and is also ignored by Git.

**Metric warning:** “Class accuracy” below is `100 − class_error_pct` on ground-truth objects assigned to grid cells. It does **not** measure whether a predicted box has the right position, size, or confidence. Detection mAP and box IoU have not been measured for any run, so there is no defensible detection-accuracy comparison yet. Total loss is also affected by the architecture and grid and should only be compared within a run.

| Network | Input → grid | Parameters | Training evidence | Best/last validation loss | Highest recorded validation class accuracy |
| --- | --- | ---: | --- | --- | --- |
| Original 4-convolution baseline, official VOC split | 128×128 → 14×14 | 25,209 | 600 epochs; best checkpoint at epoch 381 | Unavailable: old CSV and checkpoint were cleared | Unavailable |
| Same 4-convolution network, seeded 60/40 split, batched CUDA | 128×128 → 14×14 | 25,209 | 1,300 epochs; 6,924 train / 4,616 validation images | **3.23604 at epoch 965**; 3.30615 at epoch 1,300 | **33.5% at epoch 1,300** among the reviewed records; the true run-wide maximum is unavailable after CSV cleanup |
| 6-convolution network, `model_config_6layer.json` | 128×128 → 14×14 | 221,161 | Only a 25-train / 25-validation image smoke test; no full run | 4.15742 on that tiny smoke validation subset; **not comparable** | Not recorded |
| 8-stage parallel-kernel network, `model_config_8layer_224.json` | 224×224 → 28×28 | 410,281 | 1,700-epoch run started manually with batch size 8; still running when this log was written | Pending first full validation | Pending |

For the 60/40 run, validation class accuracy at the lowest-loss checkpoint (epoch 965) was approximately **33.0%**. At epoch 1,300, train loss was 2.844 versus validation loss 3.306, and validation class accuracy was 33.5%. The continued train-loss improvement while validation loss rose after epoch 965 is evidence of overfitting. The best checkpoint is the useful one, not the last checkpoint.

## What we changed, and why

- **Six-layer experiment:** added two spatial convolutions with same padding. This increased capacity without changing the 128×128 image or 14×14 grid. It has only passed a smoke test; there is no evidence yet that it generalizes better.
- **Eight-stage experiment:** raised image resolution from 128 to 224, added a third max-pool while retaining a finer 28×28 output grid, and used parallel 2×2/3×3 filters in the first seven stages. The hypothesis is that more image detail and finer localization will help small objects; the cost is substantially slower training and more capacity to overfit.
- **Training/data work already in the repo:** seeded 60/40 split, shuffled examples, 25-image averaged gradients for the 4- and 6-layer runs, CUDA batching, disk cache, validation every five epochs, and frequent resumable checkpoints. The eight-stage run uses batch size 8 for GPU memory.

## What to check before another long run

1. Compare **best validation loss and class accuracy**, not training loss or the last checkpoint. Record the epoch and split for each result.
2. Add a detection metric such as VOC mAP at IoU 0.5 and inspect box IoU and a fixed set of predicted images. Current class accuracy can rise while boxes remain poor.
3. If the eight-stage model still overfits, test box-preserving augmentation and a learning-rate schedule before adding more layers. More capacity alone cannot fix limited training diversity. Consider a smaller validation fraction in a new, documented split; keep a fixed holdout for honest comparisons.
4. If training from scratch remains weak, compare against a pretrained detector on the same held-out images. Existing checkpoints cannot be loaded into a different architecture.

Do not compare smoke-test loss to a full validation loss. Do not treat a higher grid-cell class accuracy as proof of better object detection until mAP/IoU is measured.
