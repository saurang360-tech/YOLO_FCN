import numpy as np
import pytest

from experiment_config import ExperimentConfig


def test_schedules_scale_with_dataset_size_and_batch_size():
    small = ExperimentConfig(101, batch_size=32, total_epochs=1700)
    large = ExperimentConfig(1001, batch_size=16, total_epochs=1700)
    assert small.updates_per_epoch == 4
    assert large.updates_per_epoch == 63
    assert small.total_updates == 6800
    assert small.radians_per_update > large.radians_per_update
    for epoch in (1, 440, 851, 1701):
        assert np.isclose(small.learning_rate_at_epoch(epoch, .001),
                          large.learning_rate_at_epoch(epoch, .001))
    assert small.learning_rate_at_epoch(1701, .001) == 0.


def test_powers_and_enable_switches_live_in_one_class(monkeypatch):
    schedule = ExperimentConfig(100)
    standard = schedule.learning_rate_at_epoch(851, .001)
    monkeypatch.setattr(ExperimentConfig, 'LEARNING_RATE_DECAY_POWER', .5)
    assert schedule.learning_rate_at_epoch(851, .001) > standard
    monkeypatch.setattr(ExperimentConfig, 'ENABLE_LEARNING_RATE_DECAY', False)
    assert schedule.learning_rate_at_epoch(1701, .001) == .001
    monkeypatch.setattr(ExperimentConfig, 'ENABLE_WEIGHT_DECAY', False)
    assert schedule.weight_decay_at_epoch(1, .0001) == 0.



def test_invalid_decay_parameters_fail_before_training(monkeypatch):
    monkeypatch.setattr(ExperimentConfig, 'LEARNING_RATE_DECAY_POWER', -1.)
    with pytest.raises(ValueError, match='Decay powers'):
        ExperimentConfig(100)
