# YOLO_FCN experiment log

## 2026-12-16 — pretrained eight-layer solo run stopped and assessed

Stopped by user request during **epoch 235**, after **234 completed epochs**;
last full validation **epoch 230**. SIGINT confirmed safe interruption. Latest
checkpoint retains epoch 234 and partial epoch 235 through **11,264/14,893**
images. All source backbone weights, latest/best checkpoints, caches and run
data are preserved. No new training launched and no program code changed.

Setup: single `trainer.py` on CUDA, `model_config_8layer_224.json`, backbone
`checkpoints/natural_images_224_backbone.npz`, fresh random detection head,
224×224 RGB → 28×28 grid, 410,281 parameters; VOC0712 14,893/1,655 seeded
split, batch 32, configured target 1,700 epochs, momentum 0.9, LR 0.001 with
cosine power 1, weight decay 0.0001, augmentation and balanced objectness.
Validation every five epochs; checkpoints every 256 images or 300 seconds.
Continuous single-model training without swarm duty cycle or population
watchdog. Output: `runs/voc0712_8layer_224_pretrained_single_20261216`.

Results:
- Latest and highest validation **mAP@0.5 2.6343% at epoch 230**;
  validation total loss **2.87172**, objectness **0.40985**, box **0.13833**,
  classification **1.77021**.
- Lowest validation loss **2.84114 at epoch 210**, with mAP **2.4999%**;
  `best.npz` retains this loss-selected checkpoint, not the peak-mAP weights.
- Last completed training loss **2.70308 at epoch 234**. Latest validation
  exceeds this by about 0.169, but the epochs differ and training augmentation
  limits the comparison. Mild generalization gap; no clear severe overfitting.
- Elapsed trainer time at stop: **246.77 minutes**, including initialization,
  training, validation and I/O. Run was interrupted, not completed.

User interpretation: the CNN initialization was very poor, did not yield much
improvement, and the finer grid brought little gain. The measured practical
outcome supports disappointment: this larger pretrained model peaked below
the balanced six-layer swarm's **3.0294%** by **0.3951 percentage points
(13.0% relative)** despite more completed epochs. It did not approach the hoped-
for 10% mAP. However, poor classifier/backbone quality is a hypothesis: correct
loading was verified, but this comparison does not establish transfer quality.
There was no matched scratch single-model control, and architecture, LR,
momentum, loss and swarm selection differ across historical comparisons.
The grid's isolated effect therefore cannot be measured from these runs.

The previous eight-layer scratch swarm peaked at **1.2400%**, so this run
achieved **1.3943 percentage points more (112.4% relative)**, although that is
also confounded and cannot be credited solely to pretraining. Validation mAP
was still trending upward near the stop (epochs 220/225/230:
**2.5447% / 2.6079% / 2.6343%**). Thus this is a weak absolute detection result
and no demonstrated advantage over the smaller swarm, rather than evidence
that pretraining or the finer grid cannot help or that the final peak was reached.

[Archived configuration, metrics and checkpoint metadata](docs/benchmarks/pretrained_single_stopped_2026-12-16/)

![Final live loss and validation mAP screenshot](docs/plots/pretrained_single_stopped_2026-12-16.png)

## 2026-12-16 — pretrained eight-layer single-model CUDA run started

User requested `trainer.py --device cuda --config model_config_8layer_224.json
--init-backbone checkpoints/natural_images_224_backbone.npz --dataset
VOCdevkit/VOC0712 --output runs/voc0712_8layer_224_pretrained_single_20261216`.
Backbone import validated and the trainer confirmed loaded backbone weights,
preserved random detection head, and a fresh run. No population runner used.
224×224 RGB → 28×28 grid, 410,281 parameters; 14,893/1,655 seeded split,
batch 32, configured 1,700 epochs, momentum 0.9, LR 0.001 cosine power 1,
weight decay 0.0001, augmentation and balanced objectness enabled. Validation
and mAP every five epochs; checkpoints every 256 images or 300 seconds.

User preference: **all future single-model runs run continuously, without the
60-second work / 40-second cooldown cycle**. The single runner already has no
such duty cycle. GPU monitor remains open. The existing watchdog is population-
only and was not attached; single-model training has no automatic thermal pause.
GPU was idle at 30°C before launch. Training and live plot launched in separate
Kitty windows; confirmed epoch 1 training progress. Validation/best checkpoint
not yet available at startup. No program code changed for this launch.

Synthetic CUDA batch-32 benchmark, five samples after three warmups with
synchronization per stage: median forward 0.5234 ms/image; backward
1.0046 ms/image, amortized across batch; excludes loading, loss and updates.
Initial estimate 30–90 seconds/epoch excludes validation and proved optimistic
for cold-cache startup: first 200 images reported approximately 5–7 minutes
per epoch. Steady-state timing remains unmeasured.

## 2026-12-16 — balanced six-layer detector stopped for CNN pretraining

Stopped detector watchdog first, then sent SIGINT to its trainer at the user's
request to free resources for CNN pretraining. No CNN processes were signaled.
All three members completed **209 epochs**; epoch **210** was interrupted.
Trainer confirmed its last committed batch was safe. All member checkpoints
and the selected best checkpoint are retained. Plot and monitor windows remain.

Last full validation: **epoch 205**. Member 0/1/2 validation loss:
**2.96435 / 2.95874 / 3.09138**; mAP@0.5:
**2.8738% / 2.2854% / 2.8241%**. Run peak mAP@0.5 was
**3.0294%**, member 2 at epoch 190. Selected `best.npz` points to
member 0 at epoch 205, using delta-weighted selection; it does not represent
the all-time highest mAP. Late train loss was approximately 2.83. Validation
fluctuated with a modest gap; peak accuracy improved beyond the earlier
2.609% snapshot, so that earlier snapshot did not establish the final peak.
No stall was apparent. The run used plain SGD; locally implemented momentum
0.9 was not applied to its running processes. This run did not finish its
1,700-epoch target. Its fresh six-layer setup is recorded below.

[Preserved manifest and complete member metrics](docs/benchmarks/population_6layer_balanced_stopped_2026-12-16/)

![Final visible loss, mAP and hardware plots](docs/plots/population_6layer_balanced_stopped_2026-12-16.png)

## 2026-12-16 — SGD momentum implementation prepared

Explicitly requested SGD momentum 0.9 is now the default for new runs.
Classical velocity accumulation includes weight decay for weights only;
biases also use momentum. CPU, CUDA, mixed-kernel branches, serial population
and parallel workers share the update. Checkpoints retain velocities; loading
legacy weights clears velocities instead of inheriting another member's state.
Legacy population runs retain plain SGD on resume. The current six-layer run
was not stopped, restarted or changed; no momentum experiment has launched.

Validation: analytic two-step updates, mixed-branch checkpoint continuation,
legacy velocity reset, CPU/CUDA agreement, legacy population compatibility,
plus existing training, core, population, CUDA and configuration tests passed.
The prior population-config assertion was updated to the requested six-layer
preset. The proposed pretraining source was found at
`/home/Amus/Projects/natural-images-cnn-main`; its grayscale classification
architecture is incompatible with direct loading into the current RGB detector.
That repository was inspected only; pretraining work is not implemented.

## 2026-12-16 — proposed follow-up experiments (not launched)

Keep the current run unchanged. After it finishes, consider a fresh controlled
comparison reducing negative/background objectness weight from 0.25 to 0.125;
hold architecture, seed, split, LR, selection and training budget fixed. Check
held-out mAP and false positives, not loss alone. This is a hypothesis, not an
approved launch. Earlier runs differ in LR/selection, so the current improvement
cannot be attributed solely to balanced objectness from this comparison.

Paper reference: Long, Shelhamer and Darrell, CVPR 2015, *Fully Convolutional
Networks for Semantic Segmentation*:
https://www.cv-foundation.org/openaccess/content_cvpr_2015/papers/Long_Fully_Convolutional_Networks_2015_CVPR_paper.pdf

Ideas to investigate separately: pretrained classification features (section 4.1),
skip fusion of shallow detail and deeper semantics (4.2), and in-network
upsampling (3.3). Their task is pixel segmentation, not bounding-box detection;
benefits for this detector are hypotheses. These are larger changes requiring
support review and user authorization before code changes. Loss weighting and
sampling are discussed in 3.4, but sampling did not improve their convergence.
No training settings or program code changed for these notes.

## 2026-12-15 — fresh six-layer balanced-objectness swarm launched

Started after update `b66c8fb3`, with balanced objectness enabled. Fresh random
weights; six-layer 128×128 → 14×14 model (221,161 parameters), 20 classes,
VOC07+12 seeded 14,893/1,655 split, augmentation, batch 32, 1,700 epochs.
Three members use 1%/2.5%/5% perturbations and delta-weighted selection
(40% loss / 60% mAP); LR 0.005 with cosine power 0.5. Validation every five
epochs; checkpoints every eight batches or 300 seconds, retaining latest
member weights and the selected best. Output:
`runs/population_voc0712_6layer_swarm3_scratch_balanced_lr005_20261215`.

GPU controls retain 75% target utilization, 60/40-second work/cooldown,
74/65°C pause/resume, 80/25°C emergency pause/resume, 3,072 MiB worker pool
cap, 768 MiB context allowance per worker and 768 MiB reserve. GPU was 29°C
before launch. Training, plot and watchdog were launched in separate visible
Kitty windows; the existing GPU monitor remains running. Startup verified
three workers on epoch 1, fresh checkpoint files, correct architecture and
balanced-objectness setting. No validation result is available at startup.

Synthetic batch-32 GPU benchmark: ten samples after five warmups, synchronized
before/after each stage, median forward **2.465 ms/batch (0.0770 ms/image)**,
backward **6.441 ms/batch (0.2013 ms/image)**; excludes loading, loss and updates.
Initial epoch estimate was 30–90 seconds/member or 1–3 minutes/swarm round,
excluding validation. Cold-cache startup ETA was already about 2–3 minutes
per member, so the initial estimate is optimistic; steady-state timing remains
unmeasured. This is an active run, not a completed result. Only population
architecture/output settings were changed; program code was not edited.

## 2026-12-15 — eight-layer swarm stopped; weights cleared by request

Stopped by user request during epoch **172**, after all three members completed
**171 epochs**. The last full validation was **epoch 170**. The watchdog was
stopped first, then the trainer received SIGINT and confirmed that the last
committed batch was safe. Members 0 and 1 had committed 13,568/14,893 images
of epoch 172; member 2 had completed epoch 171. This is a stopped run, not a
completed 1,700-epoch experiment. No new training was started.

Setup: fresh eight-layer mixed 2×2/3×3 network, 224×224 input, 28×28 grid,
410,281 parameters; combined VOC07+12, seeded 14,893/1,655 train/validation
split, batch 32, augmentation enabled, three swarm members with 1%/2.5%/5%
perturbations. Initial LR 0.005, cosine decay power 0.5. Selection changed
from absolute weighted metrics to 40% loss-delta / 60% mAP-delta ranking after
epoch 20, as documented below. Validation every five epochs; batch checkpoints
every eight batches or 300 seconds. GPU limits: target 75% utilization,
60-second work / 40-second cooldown, pause/resume 74/65°C, emergency 80/25°C.

| Member | Last validation loss (epoch 170) | Last mAP@0.5 | Lowest validation loss | Highest mAP@0.5 |
| --- | ---: | ---: | --- | --- |
| 0 | 2.55922 | 0.7517% | 2.40516 at epoch 135 | 1.1720% at epoch 145 |
| 1 | 2.40621 | 0.9863% | 2.39698 at epoch 145 | 1.2400% at epoch 165 |
| 2 | 2.41756 | 1.0345% | 2.41756 at epoch 170 | 1.2034% at epoch 140 |

The saved `best.npz` manifest pointed to member 0 at epoch 170 (loss 2.55922,
mAP 0.7517%), selected by delta-weighted score. That designation does not mean
the lowest loss or highest mAP across the run. Late training loss was about
2.28 versus validation 2.41–2.56; mAP remained low and fluctuated after its
early improvement. There is a generalization gap and recent regression for
some members, but no consistent severe overfitting across all lanes. The plot
shows continued progress rather than a training stall.

At the user's subsequent explicit request, all **eight saved model-weight
paths** remaining in the repository were deleted, including best/latest
aliases and private population checkpoints. Metrics, SQLite records, plots,
configuration and image caches were retained. The historical manifest still
references deleted files and is retained as evidence; this run can no longer
resume from its checkpoints. A later training run is intended to start fresh.
No program code or experiment settings were changed for this stop/archive.

[Recorded manifest, configuration, summary and complete per-member metrics](docs/benchmarks/population_8layer_stopped_2026-12-15/)

![Final visible loss, mAP and GPU plots](docs/plots/population_8layer_stopped_2026-12-15_plot.png)

![Trainer confirmation of safe stop](docs/plots/population_8layer_stopped_2026-12-15_terminal.png)

## 2026-12-15 — scratch swarm result and fresh eight-layer run

The three-member six-layer scratch swarm started from random weights with
relative perturbations **1% / 2.5% / 5%**. It completed **678 epochs** before
being stopped; the last full validation was epoch **675**. The best validation
loss was **2.4583** (member 1, epoch 390). The best mAP@0.5 was **2.576%**
(member 0, epoch 640). At the last validation, losses were **2.5263 / 2.5508 /
2.5253**, and mAP@0.5 was **2.018% / 1.859% / 2.217%**. Training loss near the
end was about **2.06**, so the train/validation gap remained; mAP improved early
and then fluctuated at a low level. This is a plateau, not a strong accuracy
gain. The selection ran **135** times. The GPU plot stayed well below the 74°C
pause and 80°C emergency limits.

![Six-layer scratch swarm through epoch 678 with validation loss, mAP and hardware](docs/plots/population_scratch_swarm_1_2p5_5_stopped_2026-12-15.png)

The next run uses the original eight-layer mixed 2×2/3×3 architecture:
**224×224 input → 28×28 grid, 410,281 parameters**, combined VOC 2007+2012
data, batch **32**, three members, 1,700 epochs and validation every five
epochs. It starts from **fresh random weights**; no six-layer weights are
reused. Member perturbation strengths remain **1% / 2.5% / 5%**. The starting
learning rate is **0.005**. Its cosine decay uses power **0.5** instead of 1.0, retaining more
learning rate later in training (for example, about 70.7% of the initial rate
at halfway, versus 50% with power 1); it still reaches zero at the planned end.
The 60-second work / 40-second cooldown remains active, along with the 74°C
pause, **80°C emergency pause until the GPU reaches 25°C**, and watchdog.

Output: `runs/population_voc0712_8layer_224_swarm3_scratch_lr005_slowdecay`.

All older run checkpoint files and regenerable image-cache files under `runs/`
were cleared before launch, freeing **4.75 GiB**; recorded metrics and plots
were kept. The new population database confirms fresh initialization, the
8-layer 224×224 architecture, three members, LR **0.005**, decay power **0.5**,
and the requested **0.01 / 0.025 / 0.05** perturbation strengths. Training,
the watchdog, the five-second live plot, and the GPU monitor are open. At the
first resource check, two workers were active at about **50°C** and **5.3 GiB**
GPU memory used; the emergency pause remains set to **80°C**, with restart only
after cooling to **25°C**.

## 2026-12-15 — delta-based swarm selection

The eight-layer run first selected models using absolute validation metrics:
40% normalized loss quality and 60% normalized mAP@0.5. At epoch 20, member 1
was selected (loss **3.35154**, mAP **0.1137%**) over member 0 (loss **3.26753**,
mAP **0.0446%**) and member 2 (loss **3.03876**, mAP **0.0303%**). This showed
that absolute weighted selection could favor higher mAP even when loss was
worse, but did not measure which member had improved more since the prior
validation.

Beginning with the next validation, selection uses each member's change from
its previous validation:

- `loss_delta = current_loss - previous_loss`; a **negative** value is better.
- `map_delta = current_map50 - previous_map50`; a **positive** value is better.

The loss and mAP deltas are independently min-max normalized across the three
members at each validation barrier, then blended as **40% loss improvement /
60% mAP improvement**. The selected member is the highest combined score; the
worse exploration lane is refreshed from it as before. When a lane is replaced,
its next comparison baseline is set to the donor's last validation metrics,
avoiding comparison against the retired model's history. At the switch, the
run resumed from its existing population checkpoints with the delta baseline
migrated from epoch 20.

At epoch 25, member 0 won with a composite score of **0.60** and was copied into
member 2. Member 0's validation loss improved by **0.28461** (delta **−0.28461**)
and mAP@0.5 rose by **0.09277 percentage points** (delta **+0.00092774** in
fractional mAP). Member 1 had the largest loss reduction (**−0.36363**) but its
mAP fell (**−0.00046492**); member 2, compared against its donor's epoch-20
baseline, also had falling loss (**−0.34985**) and falling mAP (**−0.00041050**).
The 60% mAP-improvement share therefore selected member 0 despite its smaller
loss reduction. The run continued from epoch 26 after this selection.

![Previous run at epoch 280](docs/plots/population_voc0712_6layer_epoch280_desktop.png)

![Stopped seeded continuation and its validation plot](docs/plots/population_swarm_seeded_run_stopped_2026-12-15.png)

## 2026-12-14 — normalization, focal loss, learning rates and CUDA sweep

Nine completed small-network cases; one focal seed repeat failed GPU allocation. Seed-42 best validation mAP: baseline **0.078%**, balanced BCE **0.402%**, positive-normalized BCE **0.480%**, focal **0.485%**. Focal seed 44 reached **0.682%**. Normalization alone nearly matched focusing; objectness improved substantially, classification and box generalization barely moved. Lower fixed learning rates did not win within the tested budget. These are preliminary subset results, not main-model accuracy.

[Full methods, completed results, failure notes, plot captures and next steps](docs/experiments/hypothesis_sweep_2026-12-14.md)

![Held-out normalization and focal comparisons](docs/plots/hypothesis_normalization_holdout_2026-12-14.png)

Speed-only class filtering test: reducing just the output classes barely changed step time; half-width channels improved batch-16 training steps **4.195 → 2.194 ms**. No few-class accuracy claim. Documentation/artifacts only; experimental code remains unpublished.


## 2026-12-14 — small-network focal-objectness screening

Three six-layer 128×128 → 14×14 networks compared the current loss against
focal objectness with alpha 0.25 and 0.50 (gamma 2). The architecture, initial
weights, data, learning rate and update counts were identical across cases.
Each completed 1,000 epochs on 32 images, then independently restarted for
150 epochs on 1,024 training / 512 held-out images. No augmentation or
regularization was used. Highest sampled validation mAP: **0.430%**
with **Focal α=0.50, γ=2**, compared with **0.081%** for the
baseline. This is a preliminary single-seed subset result, not the full VOC
benchmark. Production training was left unchanged.

[Full setup, results, interpretation and plot captures](docs/experiments/small_loss_sweep_2026-12-14.md)

![Held-out comparison of all three small networks](docs/plots/small_loss_sweep_holdout_2026-12-14.png)

This update publishes documentation and measured artifacts only; experimental
code and live-plot modifications remain local pending review.


## 2026-12-14 — archived six-layer baseline; CUDA mAP and eight-layer restart

The completed six-layer baseline has 221,161 parameters, 128×128 input, and a
14×14 detection grid. It was paused during attempt 439, with its lowest
validation loss **2.61717 at attempt 360**. Re-evaluating that saved best model
on the same 1,655-image holdout now gives **mAP@0.5 = 0.009786525 (0.9787%)**.
This is detection AP, distinct from the much higher assigned-object class
accuracy reported by the older plots. Historical mAP values were not recorded
and cannot be added to the old curve retrospectively without those checkpoints.

![Six-layer loss and class-error plot through attempt 439](docs/plots/voc0712_6layer_accel_attempt439.png)

![Enlarged view of the six-layer validation plateau and retry branches](docs/plots/voc0712_6layer_accel_attempt439_zoom.png)

CUDA decoding and same-class matching now keep predictions on the GPU and
transfer compact scores/matches/class IDs for the unchanged CPU AP integration.
On identical saved-checkpoint predictions for all 1,655 validation images,
NumPy and CUDA produced **exactly identical mAP and per-class AP**. The metric
stage measured **0.728 s CPU vs 0.322 s CUDA (2.26× faster)**, excluding loading
and model inference. The complete cached-prediction benchmark reserved about
195 MiB in the CuPy memory pool; this is not a process-wide peak VRAM figure.
The complete [per-class AP and timing measurements](docs/benchmarks/voc0712_6layer_best_map_cpu_cuda.json)
are preserved alongside these plots.

The next preset is the original eight-layer mixed 2×2/3×3 architecture:
**224×224 input → 28×28 grid, 410,281 parameters, batch 32**, with the same
14,893/1,655 combined-VOC split and augmentation. It starts from fresh weights
because the six-layer checkpoint has a different architecture. The target is
**1700 effective epochs**, with validation every five epochs.

Pre-run testing exposed incorrect cuDNN gradients for some asymmetric 2×2
padding shapes. CUDA now explicitly pads those inputs and crops input gradients;
the CPU calculation code is unchanged. After the fix, full eight-layer 224×224
CPU/CUDA output and weight-gradient maximum differences were **1.29e-5** and
**7.80e-9**, respectively. A synthetic batch-32 forward/backward/reset measured
**50.7 ms**, with **2.36 GiB of CuPy pool reservation**. These are compute and
allocator measurements, not an epoch-time or convergence prediction.

Retries now stop after five selections within a stalled stretch. The final
selection restores the lowest-validation-loss checkpoint found across that
search, applies no noise, and continues forward without another epoch rewind.
The plot marks this forced continuation **black**; ordinary retry roots remain
orange and discarded suffixes remain translucent red. Further retries stay
disabled until validation improves beyond that selected baseline. LR and weight
decay remain independent of rollback count. One additional `retry_best.npz`
stores the search best; candidate files do not accumulate per attempt.

All checks use synthetic inputs or validation-only inference before launch.
New eight-layer training results will be recorded separately from this baseline.

The fresh run has now been launched from `main` using the central settings,
with its terminal and live plot open separately. Output is
`runs/voc0712_8layer_224_cuda_1700`. Initial training and periodic checkpoint
writes were verified; the checkpoint reports 224×224 input, grid 28, and the
five-selection retry limit. This confirms startup, not model quality. The
complete pre-launch suite passed **79 tests**.

## 2026-12-14 — validation retry selection and experiment controls

The accelerated six-layer run was paused during attempt 439. The latest saved
checkpoint retains attempt 438 plus partial attempt 439 (image 2560/14893).
Best validation loss remains **2.61717 at attempt 360**; the latest completed
validation at attempt 435 was **2.64429**, with **57.77% class error**. Recent
training loss was about 2.69 with augmentation. This suggests a validation
plateau with regressions; it does not establish a sustained widening
train/validation gap. These are loss/class-error measurements, not mAP.

The previous implementation restored the all-time best after five validation
misses and reduced both LR and noise per rollback. Five rollbacks reduced LR
from 0.001 to 0.00032768 and pending noise strength to 0.016384. It did not
retain the best of the five missed checks, so that choice cannot be reconstructed
from historical CSV rows alone: their weights were never saved.

The revised experiment selects the lowest validation loss among five consecutive
misses and keeps the prefix through that checkpoint. Only the suffix is
discarded. `best.npz` still preserves the all-time best, while one
`rollback_candidate.npz` stores the current window's best weights. The plot
marks selected checkpoints orange, keeps discarded suffixes faint red, and
starts blue retries from the same effective epoch coordinate. Effective epochs
rewind; unique attempt IDs continue increasing to give retries fresh shuffles.
An unlimited retry policy can therefore run indefinitely before the effective
1700-epoch target is reached.

LR and weight decay use separately adjustable cosine curves over the highest
effective epoch reached, independent of rollback count. Retries do not cause
additional decay. Random strength alone gets a small boost per rollback,
closing 20% of the remaining gap toward a 5% ceiling. All paths, strengths,
curve powers, epoch/batch settings, loss/augmentation settings, and enable
switches are declared in `ExperimentConfig` in `experiment_config.py`.
Initialization derives update counts and schedule spacing from the training
image count and batch size. A checkpoint filename is the only optional input
needed to resume; runtime settings are recorded in `experiment.json` on launch.

No training has been started with this revision. The old run remains paused
until the user asks to resume it. Selection, checkpoint recovery, schedule,
and plot tests use scripted/synthetic inputs; CPU and CUDA dry runs check
architecture and backend availability without dataset training.

Earlier results, recorded 2026-12-13. All older local run folders and model checkpoints were removed before the fresh batch-32 run; measured results below remain in this log and the committed plot image.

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

The six-layer combined-VOC run reached its best validation loss of **2.45911 at epoch 265**. By epoch 320, its training loss had fallen from **2.38847 to 2.29962**, while validation loss was **2.48144**. The train/validation gap widened from **0.07064 to 0.18182**, with no new best across 11 validation checks. The run was stopped; its checkpoint was later removed before restarting from random weights with batch size 32.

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
