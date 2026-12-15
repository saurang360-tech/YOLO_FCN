"""Population settings. Run `python population_train.py` after editing these.

Training/model/loss/augmentation defaults inherit ExperimentConfig. Override any
of them here for this population; the single-model runner is unaffected.
"""
from experiment_config import ExperimentConfig


class PopulationConfig(ExperimentConfig):
    MODEL_CONFIG = ExperimentConfig.ROOT / 'model_config_8layer_224.json'
    OUTPUT = ExperimentConfig.OUTPUT.parent / 'population_voc0712_8layer_224_swarm3_scratch_lr005_slowdecay'
    TOTAL_EPOCHS = 1700
    BATCH_SIZE = 32
    LEARNING_RATE = .005
    LEARNING_RATE_DECAY_POWER = .5  # Slower cosine decay; keeps useful LR later into the run.
    POPULATION_SIZE = 3
    MAX_ACTIVE_MEMBERS = 3  # Parallel workers; 1 selects the serial fallback.
    GPU_MEMORY_PER_WORKER_MIB = 3072  # CuPy allocation-pool cap.
    GPU_CONTEXT_OVERHEAD_MIB = 768  # Additional admission allowance per CUDA process.
    GPU_MEMORY_RESERVE_MIB = 768
    TARGET_GPU_UTILIZATION = 75  # Approximate rolling target; bursts can exceed it.
    GPU_PAUSE_TEMPERATURE = 74
    GPU_RESUME_TEMPERATURE = 65
    GPU_EMERGENCY_TEMPERATURE = 80
    GPU_EMERGENCY_RESUME_TEMPERATURE = 25
    GPU_WORK_SECONDS = 60
    GPU_COOL_SECONDS = 40
    REPLACE_FRACTION = 1 / 3
    SELECT_EVERY_VALIDATIONS = 1  # Compare and refresh the swarm at every validation.
    RANK_BY = 'delta_weighted'  # 40% validation-loss improvement + 60% mAP improvement.
    LOSS_SELECTION_WEIGHT = 40
    MAP_SELECTION_WEIGHT = 60
    CONTROL_RANDOMNESS_STRENGTH = .01
    MEDIUM_RANDOMNESS_STRENGTH = .025
    MAX_RANDOMNESS_STRENGTH = .05
    MEMBER_RANDOMNESS_STRENGTHS = (
        CONTROL_RANDOMNESS_STRENGTH,
        MEDIUM_RANDOMNESS_STRENGTH,
        MAX_RANDOMNESS_STRENGTH,
    )
    INITIAL_WEIGHTS = None  # Fresh architecture initialization; do not seed from an old run.
    RESUME_WEIGHTS = None  # Population resumes from population.sqlite, not one model.
