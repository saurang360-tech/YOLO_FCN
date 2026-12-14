"""Edit ExperimentConfig's variables to configure an entire experiment.

    python trainer.py                    # fresh run with these settings
    python trainer.py runs/.../latest.npz # resume; no other flags required

Strengths are fractions, not percentages: .05 means 5%. Epoch counts refer to
retained progress; retries use extra attempts. Schedules use normalized progress
so changing the dataset or batch size automatically changes update counts.
"""

import math
from pathlib import Path


class ExperimentConfig:
    # Paths and architecture. Resume reads architecture/output from its file.
    ROOT = Path(__file__).resolve().parent
    MODEL_CONFIG = ROOT / 'model_config_8layer_224.json'
    DATASET = ROOT / 'VOCdevkit' / 'VOC0712'
    OUTPUT = ROOT / 'runs' / 'voc0712_8layer_224_cuda_1700'
    RESUME_WEIGHTS = None  # Or a Path; an optional positional filename overrides it.
    INITIAL_WEIGHTS = None  # For a fresh run initialized from another model.
    ENABLE_CUDA = True  # False selects the unchanged NumPy CPU implementation.

    # Data, epochs, and sampling.
    TOTAL_EPOCHS = 1700
    BATCH_SIZE = 32
    TRAIN_FRACTION = .9
    TRAIN_LIMIT = 0
    VALIDATION_LIMIT = 0
    SEED = 42
    FIXED_SUBSET = False
    ENABLE_VALIDATION = True
    ENABLE_DETECTION_METRICS = True  # Report VOC mAP alongside validation loss.
    VALIDATE_EVERY_EPOCHS = 5
    ENABLE_AUGMENTATION = True
    AUGMENTATION = {'horizontal_flip_prob': .5, 'rotation_prob': .5,
                    'brightness': .15, 'contrast': .15, 'saturation': .10}
    LOSS = {'box_weight': 5., 'class_weight': 1., 'positive_weight': 1.,
            'negative_weight': .25, 'collision': 'largest'}

    # Epoch-based schedules. Rollbacks do not change their progress or strength.
    LEARNING_RATE = .001
    ENABLE_LEARNING_RATE_DECAY = True
    LEARNING_RATE_DECAY_POWER = 1.  # <1 retains more LR; >1 decays faster.
    FINAL_LEARNING_RATE_FRACTION = 0.
    ENABLE_WEIGHT_DECAY = True
    WEIGHT_DECAY = .0001  # Initial coefficient; biases are excluded.
    ENABLE_WEIGHT_DECAY_SCHEDULE = True
    WEIGHT_DECAY_POWER = 1.

    # Validation-only retry selection and bounded exploration.
    ENABLE_ROLLBACK = True
    ROLLBACK_PATIENCE = 5
    MAX_ROLLBACKS = 5  # Per stalled stretch; then commit its best and move on.
    ENABLE_ROLLBACK_NOISE = True
    INITIAL_NOISE = .01
    RESUME_NOISE = None  # None preserves saved strength; a fraction overrides it.
    MAX_NOISE = .05
    NOISE_GAP_REMAINDER = .8  # Each rollback closes 20% of the remaining gap.

    # Throughput, progress, and crash recovery.
    ENABLE_PREFETCH = True
    PREFETCH_BATCHES = 2
    ENABLE_DISK_CACHE = True
    CACHE_IMAGES = 16
    LOG_EVERY_IMAGES = 100
    ENABLE_CHECKPOINTS = True
    CHECKPOINT_EVERY_BATCHES = 8
    CHECKPOINT_SECONDS = 300.
    PLOT_REFRESH_SECONDS = 5.

    def __init__(self, training_images, *, batch_size=None, total_epochs=None):
        self.training_images = int(training_images)
        self.batch_size = self.BATCH_SIZE if batch_size is None else int(batch_size)
        self.total_epochs = self.TOTAL_EPOCHS if total_epochs is None else int(total_epochs)
        if min(self.training_images, self.batch_size, self.total_epochs) <= 0:
            raise ValueError('Training images, batch size, and epoch budget must be positive')
        if (not math.isfinite(self.LEARNING_RATE_DECAY_POWER)
                or self.LEARNING_RATE_DECAY_POWER <= 0
                or not math.isfinite(self.WEIGHT_DECAY_POWER) or self.WEIGHT_DECAY_POWER <= 0
                or not 0 <= self.FINAL_LEARNING_RATE_FRACTION <= 1):
            raise ValueError('Decay powers must be positive and final LR fraction in [0, 1]')
        if (not 0 <= self.INITIAL_NOISE <= self.MAX_NOISE <= 1
                or not 0 < self.NOISE_GAP_REMAINDER <= 1
                or self.ROLLBACK_PATIENCE < 0 or self.MAX_ROLLBACKS < 0):
            raise ValueError('Noise bounds, boost fraction, and rollback counts are invalid')
        self.updates_per_epoch = math.ceil(self.training_images / self.batch_size)
        self.total_updates = self.updates_per_epoch * self.total_epochs
        self.radians_per_update = math.pi / self.total_updates
        self.checkpoint_images = self.CHECKPOINT_EVERY_BATCHES * self.batch_size

    def decay_at_epoch(self, epoch, *, power=1.):
        updates = max(0., epoch - 1) * self.updates_per_epoch
        angle = min(math.pi, updates * self.radians_per_update)
        return (.5 * (1. + math.cos(angle))) ** power

    def learning_rate_at_epoch(self, epoch, initial):
        if not self.ENABLE_LEARNING_RATE_DECAY:
            return float(initial)
        scale = self.decay_at_epoch(epoch, power=self.LEARNING_RATE_DECAY_POWER)
        floor = self.FINAL_LEARNING_RATE_FRACTION
        return float(initial) * (floor + (1. - floor) * scale)

    def weight_decay_at_epoch(self, epoch, initial):
        if not self.ENABLE_WEIGHT_DECAY:
            return 0.
        scale = (self.decay_at_epoch(epoch, power=self.WEIGHT_DECAY_POWER)
                 if self.ENABLE_WEIGHT_DECAY_SCHEDULE else 1.)
        return float(initial) * scale
