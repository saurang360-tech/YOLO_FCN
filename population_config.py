"""Population settings. Run `python population_train.py` after editing these.

Training/model/loss/augmentation defaults inherit ExperimentConfig. Override any
of them here for this population; the single-model runner is unaffected.
"""
from experiment_config import ExperimentConfig


class PopulationConfig(ExperimentConfig):
    OUTPUT = ExperimentConfig.OUTPUT.parent / 'population_voc0712'
    POPULATION_SIZE = 6
    MAX_ACTIVE_MEMBERS = 3  # Parallel workers; 1 selects the serial fallback.
    GPU_MEMORY_PER_WORKER_MIB = 3072  # CuPy allocation-pool cap.
    GPU_CONTEXT_OVERHEAD_MIB = 768  # Additional admission allowance per CUDA process.
    GPU_MEMORY_RESERVE_MIB = 768
    TARGET_GPU_UTILIZATION = 75  # Approximate rolling target; bursts can exceed it.
    GPU_PAUSE_TEMPERATURE = 74
    GPU_RESUME_TEMPERATURE = 65
    GPU_WORK_SECONDS = 120
    GPU_COOL_SECONDS = 30
    REPLACE_FRACTION = 1 / 3
    SELECT_EVERY_VALIDATIONS = 3  # Set 1 to select after every validation.
    RANK_BY = 'loss'  # 'loss': lowest total; 'map50': highest detection mAP.
    # Selection is synchronized across members; no nested per-member rewind.
    ENABLE_ROLLBACK = False
    ENABLE_ROLLBACK_NOISE = False
    INITIAL_WEIGHTS = None  # Or use a positional checkpoint filename.
    RESUME_WEIGHTS = None  # Population resumes from population.sqlite, not one model.
