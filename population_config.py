"""Population settings. Run `python population_train.py` after editing these.

Training/model/loss/augmentation defaults inherit ExperimentConfig. Override any
of them here for this population; the single-model runner is unaffected.
"""
from experiment_config import ExperimentConfig


class PopulationConfig(ExperimentConfig):
    OUTPUT = ExperimentConfig.OUTPUT.parent / 'population_voc0712'
    POPULATION_SIZE = 6
    REPLACE_FRACTION = 1 / 3
    SELECT_EVERY_VALIDATIONS = 3  # Set 1 to select after every validation.
    RANK_BY = 'loss'  # 'loss': lowest total; 'map50': highest detection mAP.
    # Selection is synchronized across members; no nested per-member rewind.
    ENABLE_ROLLBACK = False
    ENABLE_ROLLBACK_NOISE = False
    INITIAL_WEIGHTS = None  # Or use a positional checkpoint filename.
    RESUME_WEIGHTS = None  # Population resumes from population.sqlite, not one model.
