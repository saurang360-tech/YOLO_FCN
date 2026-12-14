# CUDA small-network hypothesis sweep — 2026-12-14

Nine of ten retained cases completed. Focal seed 43 failed from a CUDA memory allocation error during holdout setup; it is excluded from completed comparisons. No main-training progress was inspected for this report. Only documentation and measured artifacts are published; experimental code remains local.

## Controlled setup

Six-layer network, 128×128 input, 14×14 grid, 221,161 parameters, all 20 VOC classes. A fixed data seed of 42 selects the same disjoint 1,024 training / 512 validation images from the combined VOC07+12 seeded 90/10 split. Initialization and shuffle seeds vary for repeats; the dataset stays fixed.

Each case first trains on 32 images for 1,000 epochs, batch 8 (4,000 updates). It then starts a fresh model for 150 epochs on 1,024 images, batch 16 (9,600 updates), validating every 10 epochs. No augmentation, weight decay, noise, rollback or learning-rate decay. FP32 training; class weight 1, box weight 5 unchanged. Default fixed learning rate .001.

Baseline objectness uses the existing positive/background weighted BCE normalized over contributing cells. Focal uses alpha .5, gamma 2 and normalization by max(positive count, 1) per image. Positive-normalized BCE uses the same alpha and normalization but gamma 0, isolating focal focusing. Balanced BCE averages positive and background BCE separately, giving each group weight .5. Lower-LR cases use focal with .0003 or .0001 throughout.

mAP is the existing all-points VOC AP at IoU .5, averaged over classes present in ground truth, with all valid grid candidates and no NMS. All cases use the same evaluation. Class accuracy and box IoU below are measured at ground-truth assigned cells; neither is detection accuracy. Different objective scales must not be compared as if identical losses; plots include the unchanged common reference loss.

## Completed held-out results

| Case | Best sampled mAP@.5 | Final mAP@.5 | Final objectness AUC | Assigned-cell class accuracy | Assigned-cell box IoU |
|---|---:|---:|---:|---:|---:|
| baseline_s42 | 0.078% | 0.065% | 0.425 | 32.1% | 0.369 |
| baseline_s43 | 0.249% | 0.155% | 0.460 | 30.5% | 0.335 |
| baseline_s44 | 0.203% | 0.203% | 0.471 | 33.7% | 0.352 |
| focal50_s42 | 0.485% | 0.293% | 0.743 | 32.4% | 0.351 |
| focal50_s44 | 0.682% | 0.484% | 0.746 | 34.1% | 0.367 |
| balanced_bce | 0.402% | 0.402% | 0.744 | 32.2% | 0.357 |
| positive_norm_bce | 0.480% | 0.320% | 0.750 | 31.8% | 0.361 |
| focal50_lr3e4 | 0.113% | 0.082% | 0.738 | 32.1% | 0.373 |
| focal50_lr1e4 | 0.219% | 0.033% | 0.677 | 32.5% | 0.368 |

Normalization-only BCE nearly matches focal at seed 42 (0.480% versus 0.485% peak mAP), so focusing alone does not explain the gain. Balanced BCE has the strongest final seed-42 mAP (0.402% versus focal's 0.293%). Both available paired seeds favor focal over baseline, but the missing seed-43 focal result prevents a complete three-seed comparison. Normalization-only and balanced BCE have only one seed each. Lower fixed learning rates underperform within this update budget; this does not test late learning-rate decay.

Objectness AUC improves from below chance (~.43) to ~.74–.75, whereas assigned-cell classification (~32%) and IoU (~.35–.37) barely improve. Absolute detection mAP is still low. These subset results do not establish full-dataset or main-model accuracy, and peak selection on the same validation set can be optimistic.

## Plot captures

Measured curves, without smoothing except the explicitly labeled GPU moving average. No fabricated screenshot data.

![Normalization comparison on held-out images](../plots/hypothesis_normalization_holdout_2026-12-14.png)

![Normalization comparison on 32-image memorization](../plots/hypothesis_normalization_memorization_2026-12-14.png)

![Fixed learning-rate comparison](../plots/hypothesis_learning_rate_2026-12-14.png)

![Initialization and shuffle seed repeats; failed case labeled](../plots/hypothesis_seed_repeats_2026-12-14.png)

## CUDA throughput and resource limits

GPU-resident uint8 inputs, cached fixed targets, fused loss/gradient kernels and CUDA graph training steps remove repeated CPU work. A short contended batch-16 benchmark measured 6.11 ms versus 13.01 ms for the previous loop (~2.13×); this is not end-to-end epoch speed. Fixed target caching here relies on augmentation being disabled. All current comparisons use the same optimized engine; floating-point reduction differences mean older sweep curves should not be treated as identical controls.

Initial high concurrency produced allocation failures and capacity-interrupted trials; completed reports are fresh reruns, not partial trajectories spliced together. After the user's heat-limit request, at most two experiment workers ran, with duty-cycle control targeting ~75% average total GPU use and at least 30-second cooling breaks after 120 seconds of work (also triggered at 76°C). Optional focal25, focal gamma1, focal75 and balanced low-LR cases were cancelled. Instantaneous utilization can exceed the average target. Pauses and staggered scheduling make wall-time comparisons unfair; compare equal update budgets.

![GPU utilization, temperature and cooling breaks](../plots/hypothesis_gpu_cooling_2026-12-14.png)

Before these runs, eight CUDA sweep tests and seven focal/balanced loss tests passed, including CPU-reference gradients, graph/eager update agreement, finite checks and full-network update agreement; a two-stage smoke run also finished. The full repository suite was not rerun for this documentation update. CPU reference training code was unchanged.

## Few-class speed measurement

Person/car/dog were used for a speed-only benchmark, not an accuracy trial. At batch 16, six interleaved repeats of 30 full forward/backward/SGD steps were timed with other training temporarily paused and rests between bursts.

| Variant | Parameters | Median full training step |
|---|---:|---:|
| 20 classes, original small backbone | 221,161 | 4.195 ms |
| 3 classes, same backbone | 219,512 | 4.164 ms |
| 3 classes, half-width backbone | 55,328 | 2.194 ms |

Changing only class count gives negligible step-speed benefit (~0.75%, within noise). Half-width channels give ~1.91× step speed. Filtering to images containing a selected non-difficult object retains 7,759/14,893 training images and 875/1,655 validation images. Combining this image reduction with half-width channels gives ~3.7× less estimated training compute per epoch, excluding loading, validation, saves, augmentation and pacing. No few-class accuracy benefit was measured; no production class filter was implemented. Temporary excluded-class targets were ignored at their centers. Benchmark GPU average utilization was 28.1%, peak temperature 60°C.

## Proposed next combination (not implemented here)

Start with positive-normalized objectness BCE as the simple candidate and focal alpha .5/gamma 2 as its comparison; retain joint box/class training and existing box-aware augmentation. Do not stack balanced BCE and positive-count normalization as independent bonuses: they are alternative loss definitions. Keep the tested initial learning rate rather than reducing it globally. Select checkpoints using validation mAP, while retaining component losses, objectness AUC, class accuracy and IoU as diagnostics. Later learning-rate decay, augmentation interactions and full-dataset transfer still require controlled tests. Use small few-class networks to screen changes quickly, then confirm winners on all classes and the main architecture. Improving confidence ranking alone will not resolve the classification/localization plateau.

[Measured curves and settings](../benchmarks/hypothesis_sweep_2026-12-14.json) · [Raw speed samples and dataset counts](../benchmarks/class_subset_speed_2026-12-14.json)
