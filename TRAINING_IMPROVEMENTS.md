# Detector training improvements

## CUDA mAP handoff

**Status:** VOC mAP@0.5 and per-class AP are implemented. With
`--device cuda`, the model runs inference on the GPU and validation copies
the raw predictions to NumPy for decoding, matching, and AP.

- [ ] Profile a fixed validation subset from the same checkpoint on CPU and
  CUDA. Record validation time and peak GPU memory before making changes.
- [ ] Add a CuPy evaluation path in `cuda_detection_metrics.py` and select it
  from `trainer.py` when using CUDA. Keep the NumPy evaluator as the CPU
  reference and keep CuPy optional.
- [ ] Reuse the box and confidence conventions from `prediction_decoding.py`.
  Decode boxes and compute same-class IoU on the GPU in bounded batches.
  Transfer compact confidence and match results if global AP ranking stays
  on the CPU.
- [ ] Match the NumPy results for confidence ties, duplicate detections,
  difficult annotations, IoU exactly 0.5, and classes without eligible
  ground truth. Keep the current pre-NMS scoring and CSV columns.
- [ ] Add CPU/CUDA parity tests and run them on an NVIDIA system. Compare
  mAP, per-class AP, validation time, and peak GPU memory using the same
  checkpoint and validation images.

## Experiment priorities

The eight-stage run overfit: its best validation loss was at epoch 50, then training loss continued down while validation loss rose. The next experiments should use the six-layer model, a fixed held-out split, and one change at a time. A lower training loss alone is not a success criterion.

| Priority | Improvement | Purpose and what to check |
| --- | --- | --- |
| 1 | Evaluate VOC mAP@0.5 and per-class AP on the validation holdout | Implemented in validation. Use the scores to compare checkpoints. Standalone box IoU summaries remain a follow-up. |
| 2 | Train on the combined VOC2007+VOC2012 **trainval** photos with a fixed, smaller validation fraction (for example 10%) | Give the model more distinct labeled scenes while keeping a reproducible holdout. The old 60/40 split used only 6,924 of 11,540 VOC2012 images for training. Do not mix any validation images or their masks into training. |
| 3 | **Implemented for the six-layer config:** box-aware horizontal flips, 90°/180°/270° rotations, and mild brightness/contrast/saturation changes. Test crops/scaling separately later. | Increase variation without inventing labels; transformed boxes move with their images. This directly tests whether limited visual diversity caused memorization. Keep validation images unaugmented. |
| 4 | **Implemented:** after five validation misses, restore the best weights and retry with newly shuffled batches; optionally reduce the learning rate. | Test whether returning to the best checkpoint can find a better path while preserving it. This is a controlled experiment, not a proven fix for VOC detection; compare held-out quality against the current run. |
| 5 | **Implemented for the next run:** adjustable weight decay and shrinking weight/bias perturbations after rollbacks | Test whether regularization reduces memorization and whether retries from the best checkpoint find lower validation loss. This is experimental; compare against the same six-layer baseline and split. |
| 6 | Compare a pretrained compact backbone or pretrained detector | Test whether features learned from a larger image dataset help more than starting every convolution from random weights. This requires an architecture and weight-format change, so treat it as a separate experiment. |
| 7 | Revisit the one-box-per-grid-cell detection head after mAP is available | Current assignment drops colliding objects in a cell. Multiple boxes/scales may improve crowded and small-object recall, but adds complexity and compute. Measure the failure first. |
| 8 | Audit class counts, small-object performance, and difficult/truncated objects | Locate specific weak categories or image types before changing sampling or losses. More raw images may not help every class equally. |
| 9 | Prune and quantize **after** a useful detector exists | Reduce chip memory and compute while checking the impact on mAP. Shrinking an overfit detector is not a substitute for making it generalize. |

Run one controlled comparison at a time. The six-layer config now enables augmentation; make a copy without its `augmentation` object for a no-augmentation baseline with the same seed, split, epoch budget, and evaluation. The standard VOC2007 benchmark keeps its test images separate from training; this combined dataset contains only the VOC2007 and VOC2012 **trainval** lists. See the [VOC2007 data page](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/), [SSD's VOC07+12 setup](https://research.google.com/pubs/archive/44872.pdf), and [YOLOv2's training choices](https://openaccess.thecvf.com/content_cvpr_2017/papers/Redmon_YOLO9000_Better_Faster_CVPR_2017_paper.pdf).
