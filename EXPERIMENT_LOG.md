# YOLO_FCN experiment log

Updated 2026-12-13. This log records measured results separately from ideas for the next experiment. `runs/` is ignored by Git; older run CSV files were cleared to recover disk space. The retained 60/40 best checkpoint is local at `checkpoints/voc_60_40_best.npz` and is also ignored by Git.

**Metric warning:** “Class accuracy” below is `100 − class_error_pct` on ground-truth objects assigned to grid cells. It does **not** measure whether a predicted box has the right position, size, or confidence. Detection mAP and box IoU have not been measured for any run, so there is no defensible detection-accuracy comparison yet. Total loss is also affected by the architecture and grid and should only be compared within a run.

| Network | Input → grid | Parameters | Training evidence | Best/last validation loss | Recorded validation class accuracy |
| --- | --- | ---: | --- | --- | --- |
| Original 4-convolution baseline, official VOC split | 128×128 → 14×14 | 25,209 | 600 epochs; best checkpoint at epoch 381 | Unavailable: old CSV and checkpoint were cleared | Unavailable |
| Same 4-convolution network, seeded 60/40 split, batched CUDA | 128×128 → 14×14 | 25,209 | 1,300 epochs; 6,924 train / 4,616 validation images | **3.23604 at epoch 965**; 3.30615 at epoch 1,300 | **33.5% at epoch 1,300** among the reviewed records; the true run-wide maximum is unavailable after CSV cleanup |
| 6-convolution network, `model_config_6layer.json`, combined VOC07+12 | 128×128 → 14×14 | 221,161 | 14,893 train / 1,655 validation images, batch 8; reviewed through epoch 320 | **2.45911 at epoch 265**; 2.48144 at epoch 320 | **47.73% at the best-loss checkpoint**; run-wide maximum not calculated |
| Same six-layer network, alternating box-free / joint training from the epoch-265 best weights | 128×128 → 14×14 | 221,161 | 40 more epochs; two objectness+class epochs then two joint epochs per cycle; nine full-loss validations | **2.47978 at experiment epoch 20**; 2.53567 at epoch 40 | **46.04% at the best-loss checkpoint** |
| 8-stage parallel-kernel network, `model_config_8layer_224.json` | 224×224 → 28×28 | 410,281 | 1,700-epoch run, batch size 8; analyzed through epoch 350 while still running | **2.92269 at epoch 50**; 8.12898 at epoch 350 | **39.96% at epoch 45** through epoch 350; 32.54% at epoch 350 |

For the 60/40 run, validation class accuracy at the lowest-loss checkpoint (epoch 965) was approximately **33.0%**. At epoch 1,300, train loss was 2.844 versus validation loss 3.306, and validation class accuracy was 33.5%. The continued train-loss improvement while validation loss rose after epoch 965 is evidence of overfitting. The best checkpoint is the useful one, not the last checkpoint.

## Six-layer combined-VOC and two-stage result

The six-layer combined-VOC run reached its best validation loss of **2.45911 at epoch 265**. By epoch 320, its training loss had fallen from **2.38847 to 2.29962**, while validation loss was **2.48144**. The train/validation gap widened from **0.07064 to 0.18182**, with no new best across 11 validation checks. The run was stopped and its local `runs/voc0712_6layer_aug_rot/best.npz` retained; its other run files were deleted to recover space.

The two-stage experiment copied those epoch-265 weights and used the same 14,893/1,655 image split. It alternated two epochs with box loss disabled and two epochs of joint loss, for 40 epochs total. Validation always used the full loss and ran at epochs 8, 12, …, 40. Its best **2.47978** at experiment epoch 20 was worse than the source checkpoint's **2.45911**; epoch 40 reached **2.53567** while full training loss was **2.33311**. Thus this alternating schedule did not improve validation performance and also overfit. The experimental trainer and its ignored run files were removed. This result does not test a one-time class pretraining phase followed by uninterrupted joint fine-tuning.

## Eight-stage run: result through epoch 350

![Training and validation loss and class error through epoch 350](docs/plots/voc_8layer_224_through_epoch_350.png)

The 8-stage run's lowest **validation total loss** so far was **2.92269 at epoch 50**. From epoch 50 to 350, training loss fell **2.526 → 0.090**, while validation loss rose **2.923 → 8.129**. Training class error fell **58.4% → 0.08%** over that interval, but validation class error moved **60.8% → 67.5%**. Validation classification loss accounts for most of the increase (**2.064 → 6.556**); validation box loss also worsened (**0.168 → 0.311**). The lowest recorded validation class error was **60.04% at epoch 45**, equivalent to **39.96% class accuracy**. The snapshot uses all 70 validations through epoch 350, with validation every five epochs.

This widening train/validation gap is **strong evidence of overfitting**: the network is fitting its training examples increasingly well without generalizing to held-out images. The loss curve alone cannot prove the exact cause. The current pipeline shuffles images but does not apply image augmentation, and the larger model has more capacity; both make memorization plausible. The run was still active when this snapshot was taken. Its `best.npz` should remain the epoch-50 lowest-loss checkpoint; `latest.npz` represents much worse validation performance. Continuing the same 1,700-epoch schedule at the same settings is unlikely to improve held-out loss unless the trend reverses.

The 8-stage run's peak grid-cell class accuracy is higher than the reviewed 4-layer result, but the models use different grids and have no measured detection mAP/IoU. Therefore this does **not** establish that the new detector is better. Before another long run, evaluate boxes on a fixed holdout, then test box-preserving augmentation, regularization, and a learning-rate schedule; compare their best validation checkpoints rather than final epochs.

## What we changed, and why

- **Six-layer experiment:** added two spatial convolutions with same padding. This increased capacity without changing the 128×128 image or 14×14 grid. It has only passed a smoke test; there is no evidence yet that it generalizes better.
- **Eight-stage experiment:** raised image resolution from 128 to 224, added a third max-pool while retaining a finer 28×28 output grid, and used parallel 2×2/3×3 filters in the first seven stages. The hypothesis is that more image detail and finer localization will help small objects; the cost is substantially slower training and more capacity to overfit.
- **Training/data work already in the repo:** seeded 60/40 split, shuffled examples, 25-image averaged gradients for the 4- and 6-layer runs, CUDA batching, disk cache, validation every five epochs, and frequent resumable checkpoints. The eight-stage run uses batch size 8 for GPU memory.

## What to check before another long run

1. Compare **best validation loss and class accuracy**, not training loss or the last checkpoint. Record the epoch and split for each result.
2. Add a detection metric such as VOC mAP at IoU 0.5 and inspect box IoU and a fixed set of predicted images. Current class accuracy can rise while boxes remain poor.
3. If the eight-stage model still overfits, test box-preserving augmentation and a learning-rate schedule before adding more layers. More capacity alone cannot fix limited training diversity. Consider a smaller validation fraction in a new, documented split; keep a fixed holdout for honest comparisons.
4. If training from scratch remains weak, compare against a pretrained detector on the same held-out images. Existing checkpoints cannot be loaded into a different architecture.

## Chip deployment and pruning research priority

The eight-stage model has **410,281 parameters**. Its raw FP32 weights occupy **1,641,124 bytes (1.64 MB)**; the current `.npz` checkpoint is about **1.8 MB** because it also contains metadata. At one byte per parameter, int8 storage would be about **410,281 bytes (0.41 MB)**, before scales, wider biases, and packing overhead. One 224×224 image needs about **625 million multiply-accumulates** in the convolutions, or roughly **1.25 billion arithmetic operations** when a multiply and add count separately. These are model calculations, not a chip speed or power estimate.

Weights are only part of the chip's memory requirement. The first layer's full 224×224×24 activation is **4,816,896 bytes (4.82 MB) in FP32**, or **1,204,224 bytes (1.20 MB) in int8**. Holding *all* FP32 weights and that activation simultaneously would already need **6.46 MB**, before inputs, other activations, scratch buffers, and control state. A 2 MB on-chip memory therefore cannot hold this straightforward FP32 implementation. Int8 plus tiled/streamed execution could use much less working memory, but the actual peak must be measured with a specified execution schedule. The observed ~1.4 GB GPU allocation during batch-8 **training** is not an inference-chip requirement. Memory movement and reuse are central accelerator design problems; see [Eyeriss](https://research.nvidia.com/publication/2016-06_eyeriss-spatial-architecture-energy-efficient-dataflow-convolutional-neural) and [MCUNet](https://arxiv.org/abs/2007.10319).

**Physical chip area in mm² cannot be inferred from “2 MB of weights.”** It depends on fabrication process, SRAM/ROM choices, multiply-accumulate units, target images per second, power, and the activation-buffer/tiling design. We need those targets before estimating die area. Weight storage could be ROM/flash rather than all SRAM if the design permits it.

**Pruning needs a focused investigation before a chip design.** The promising first route is *structured* pruning of whole filters/channels in each 2×2 and 3×3 branch, followed by fine-tuning. This can actually make the dense convolutions narrower and reduce downstream compute and activation size. Merely setting individual weights to zero does not automatically speed up dense convolution hardware; unstructured sparsity needs a sparse representation and execution path. Filter pruning and channel slimming are established approaches, but their reported gains on other networks are **not** predictions for this model: [filter pruning](https://arxiv.org/abs/1608.08710), [network slimming](https://openaccess.thecvf.com/content_ICCV_2017/papers/Liu_Learning_Efficient_Convolutional_ICCV_2017_paper.pdf). Network slimming's batch-normalization scaling method is not directly available here because this model currently has no batch-normalization layers.

Before pruning, preserve a useful full-model checkpoint and measure mAP/IoU, one-image latency, parameter bytes, peak inference memory, and MACs. Then test several layer- and branch-specific channel-pruning levels, fine-tune each candidate, and compare those same metrics. Test int8 quantization separately and together with pruning; it reduces numeric storage independently of removing channels. Do not choose a pruning percentage from file size alone: this model is small and still has unproven detection quality, so aggressive pruning could destroy accuracy.

Do not compare smoke-test loss to a full validation loss. Do not treat a higher grid-cell class accuracy as proof of better object detection until mAP/IoU is measured.
