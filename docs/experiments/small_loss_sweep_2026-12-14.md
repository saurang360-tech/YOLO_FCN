# Small-network objectness-loss comparison — 2026-12-14

Three isolated experiments ran concurrently on the RTX 2070 SUPER while the
production eight-layer training process continued unchanged. This commit
contains only this report, plot captures, and measured results. Experimental
loss/runner code, their tests, and the live-plot modifications remain local.

## Why this was tested

The eight-layer model could memorize 32 images with very low total loss and
100% assigned-cell class accuracy, yet detection mAP remained low. Full-holdout
diagnostics also showed poor objectness ranking. This experiment tests whether
an established imbalance-aware objectness objective addresses that mismatch.
It does not test new network layers or claim that smaller models necessarily
learn better.

## Controlled setup

- Network: the existing six-layer preset, **221,161 parameters**, input
  **128×128**, detection grid **14×14**. All three cases use identical initial
  weights (seed 42), image subsets and shuffled image order.
- Stage 1: **32 fixed training images**, 1,000 epochs, batch 8 (4,000 updates).
  Metrics are measured on those same images: this is memorization, not validation.
- Stage 2: independently reset each network to the same fresh initial weights;
  train on **1,024 images**, validate on **512 disjoint images** from the existing
  fixed 90/10 VOC0712 split. Train 150 epochs, batch 16 (9,600 updates), evaluate
  every 10 epochs. These are sampled subsets, not the entire dataset.
- Learning rate **0.001**, plain existing gradient-descent updates. No
  augmentation, weight decay, learning-rate decay, rollback, or weight noise.
  No staged objectness-only training was used.
- Three worker processes were a conservative capacity choice, not a measured
  maximum. GPU memory was about 5.1 GiB in a spot check including the ongoing
  main run (not a measured peak);
  each experiment's CuPy pool was capped at 768 MiB. Concurrent timings are not
  single-model latency benchmarks.

## Exactly what changed

The baseline retains the existing objectness BCE: positive weight 1, background
weight 0.25, summed and divided by the number of contributing grid cells.

The other cases replace only objectness with binary focal loss:

`FL = -alpha_t * (1 - p_t)^gamma * log(p_t)`

Here `p_t` is the probability assigned to the correct binary target;
`alpha_t = alpha` for positive cells and `1-alpha` for background. Both use
`gamma=2`; their positive weights are `alpha=0.25` and `alpha=0.50`.
Per-image focal terms are summed and divided by `max(positive_cell_count, 1)`.
Difficult-only cells remain ignored. The derivative includes the derivative of
the focusing factor. Box weight remains **5** and class weight remains **1**.

This jointly changes focusing, positive/background weighting, and normalization;
it is not an ablation isolating those three changes. The loss uses the same
output channels and inference decoding; it adds **no model parameters**.

The focal formulation follows [Lin et al., ICCV 2017](https://arxiv.org/abs/1708.02002).
Positive-count normalization follows the [official Torchvision RetinaNet implementation](https://docs.pytorch.org/vision/main/_modules/torchvision/models/detection/retinanet.html).
The new implementation uses our NumPy/CuPy backend, not a PyTorch model rewrite.

## Smoke and regression checks

Before the three experiments, finite-difference checks verified objectness
logit gradients for both tested alpha settings and gamma=0. Tests also covered
unchanged box/class gradients, difficult-only ignored cells, empty annotations,
extreme logits, correct gradient signs, and NumPy/CUDA parity. A two-epoch
end-to-end CUDA smoke run completed both stages with finite losses/gradients.
The complete local suite then passed: **85 tests**.

## Memorization results

Values are at epoch 1,000 unless explicitly labeled best. Peaks are selected
only from the recorded evaluation epochs, not every gradient update.

| Case | Final mAP@0.5 | Best sampled mAP (epoch) | Objectness AUC | Class accuracy | Mean box IoU | Common reference loss |
|---|---:|---:|---:|---:|---:|---:|
| Current loss | 30.12% | 35.25% (700) | 0.604 | 100.0% | 0.491 | 0.235 |
| Focal α=0.25, γ=2 | 62.14% | 68.60% (900) | 0.920 | 99.0% | 0.630 | 0.212 |
| Focal α=0.50, γ=2 | 29.85% | 66.45% (800) | 0.975 | 99.0% | 0.168 | 0.624 |

![Captured small-set training comparison](../plots/small_loss_sweep_memorization_2026-12-14.png)

## Held-out results

Final values are at epoch 150. Best checkpoints are selected using validation
mAP, not the lowest training or validation loss. A single best-mAP checkpoint
per case is retained locally; experiment weights are not committed.

| Case | Final mAP@0.5 | Best sampled mAP (epoch) | Objectness AUC | Class accuracy | Mean box IoU | Common reference loss |
|---|---:|---:|---:|---:|---:|---:|
| Current loss | 0.076% | 0.081% (140) | 0.438 | 33.0% | 0.368 | 3.562 |
| Focal α=0.25, γ=2 | 0.254% | 0.270% (140) | 0.730 | 32.1% | 0.368 | 3.531 |
| Focal α=0.50, γ=2 | 0.282% | 0.430% (140) | 0.742 | 32.1% | 0.350 | 3.565 |

![Captured held-out training comparison](../plots/small_loss_sweep_holdout_2026-12-14.png)

The highest sampled validation mAP in this screening belongs to
**Focal α=0.50, γ=2**: **0.430%**, versus
**0.081%** for the baseline (5.32×).
This is selection on the validation set, not an independent test-set result.

The correction clearly improves objectness: final held-out AUC increases from
**0.438** to **0.730–0.742**, whereas assigned-cell class accuracy remains around
**32–33%** and mean box IoU around **0.35–0.37**. Thus the gain is not explained
by better class accuracy or box overlap at known object cells. The final
held-out objectness AP increases from **1.15%** to **2.62–2.99%**.

There is an important stability trade-off. Alpha 0.25 finishes the memorization
stage at **62.14% mAP**, versus the baseline's **30.12%**. Alpha 0.50 has the best
sampled held-out mAP, but its memorization mAP drops from **66.45%** at epoch 800
to **29.85%** at epoch 1,000 while mean IoU drops sharply. Its excellent
objectness ranking alone does not prevent bad boxes. Neither setting should be
promoted unchanged into a long production run solely on the peak score.

Even the best **0.430%** held-out detection mAP is low. This is evidence that
objectness training can be improved, not evidence of a useful finished detector.

## How to read these measurements

- mAP is the existing all-points VOC-style AP at IoU 0.5, averaged across the
  classes present in the evaluation annotations. Percentage conversion is
  applied once: 0.1 raw AP means 10%, not 0.1%.
- Class accuracy and box IoU are measured at assigned ground-truth object cells,
  independent of confidence. They do not measure complete detections.
- Objectness AUC compares assigned object cells with nonignored background
  cells; 0.5 means chance ranking. Objectness AP is binary grid-cell ranking AP,
  distinct from detection mAP. Fixed-threshold precision/recall in the raw data
  also refer to cells, not one-to-one matched detections.
- Actual focal totals have a different scale from the baseline. The plots and
  comparison tables therefore use **common reference loss**, the original
  objective evaluated on every model's predictions. Do not interpret a larger
  focal training loss as necessarily a worse detector.
- Curves show real measured values without smoothing. Box/class performance can
  fluctuate even while objectness improves; peak and final values are both
  reported to avoid selecting an attractive intermediate result silently.

## Limits and next decision

This is one seed, a small training/validation subset, no augmentation, and an
unchanged fixed learning rate. It can identify a promising correction but
cannot establish full-dataset accuracy or guarantee that the eight-layer model
will improve by the same amount. Selecting the best of multiple checkpoints and
cases adds validation selection bias. The old six-layer full-holdout result
(0.9787% mAP on 1,655 images) is not an equivalent benchmark for this subset.

Before promoting a winner, repeat it and the baseline with additional seeds,
check false-positive examples and recall, then run a controlled larger-data
comparison. Do not lower box priority merely to lower total loss: accurate boxes
are still required for mAP, and these curves expose box instability directly.

Raw curves, indices, configuration, local experimental-source hashes and pool
reservations are preserved in the [measurement JSON](../benchmarks/small_loss_sweep_2026-12-14.json).
No experimental code is included in this documentation commit.
