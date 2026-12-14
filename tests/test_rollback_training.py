import csv

import numpy as np
import pytest

from rollback_training import (RollbackState, compact_progress, epoch_coordinates,
                               kept_epoch, perturb_filters, write_events)
from trainer import sample_indices
from filter import Filter


def test_five_misses_select_lowest_candidate_and_discard_only_suffix(tmp_path):
    state = RollbackState(learning_rate=.01, patience=5)
    assert state.observe_validation(10, 3.) == (True, False, False)
    for epoch, loss in [(15, 3.5), (20, 3.4), (25, 3.1), (30, 3.2)]:
        assert not state.observe_validation(epoch, loss)[2]
    assert state.observe_validation(35, 3.3)[2]
    event = state.rolled_back(35)
    assert (event['selected_epoch'], event['start_epoch'], event['end_epoch']) == (25, 26, 35)
    assert event['selected_val'] == 3.1
    assert state.best_epoch == 10 and state.best_val == 3.  # All-time best is separate.
    assert state.reference_val == 3.1
    assert state.misses == 0
    assert state.learning_rate == .01  # Rollback cannot change LR.
    assert state.branch_start == 36
    # Improvement against the retry baseline resets misses, even above global best.
    assert state.observe_validation(40, 3.05) == (False, False, False)
    assert state.reference_val == 3.05 and state.best_val == 3.
    assert RollbackState(**state.to_dict()).to_dict() == state.to_dict()
    path = tmp_path / 'rollback_events.csv'
    write_events(path, state.events)
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]['selected_epoch'] == '25'
    assert rows[0]['learning_rate_after'] == '0.01'


def test_selection_can_keep_last_point_and_ties_keep_first():
    state = RollbackState(learning_rate=.001, patience=2)
    state.observe_validation(1, 1.)
    state.observe_validation(2, 2.)
    state.observe_validation(3, 1.5)
    event = state.rolled_back(3)
    assert event['selected_epoch'] == 3
    assert event['start_epoch'] > event['end_epoch']  # No suffix to prune.
    state.observe_validation(4, 2.)
    state.observe_validation(5, 2.)
    assert state.rolled_back(5)['selected_epoch'] == 4


def test_legacy_state_starts_new_window_because_candidate_weights_are_unavailable():
    state = RollbackState(learning_rate=.00032, best_val=2., best_epoch=100,
                          misses=4, events=[{'learning_rate_before': .001}])
    assert state.misses == 0 and state.candidate_epoch is None
    assert state.initial_learning_rate == .001


def test_epoch_schedule_is_smooth_and_independent_of_rollbacks():
    state = RollbackState(learning_rate=.001, patience=1)
    values = []
    for epoch in range(1, 1702):
        state.set_epoch(epoch, 1700)
        values.append(state.learning_rate)
    assert values[0] == .001 and values[-1] == 0.
    assert .00084 < values[439] < .00085
    assert np.isclose(values[850], .0005)
    assert all(a >= b for a, b in zip(values, values[1:]))
    assert np.isclose(values[0] - values[1], values[-2] - values[-1])
    state = RollbackState(learning_rate=.001, patience=1)
    state.set_epoch(440, 1700)
    before = state.learning_rate
    decay_before = state.weight_decay(.0001)
    state.observe_validation(1, 1.)
    state.observe_validation(2, 2.)
    state.rolled_back(2)
    assert state.learning_rate == before
    assert state.weight_decay(.0001) == decay_before
    state.set_epoch(300, 1700)  # Rollback cannot alter decay progress either.
    assert state.learning_rate == before
    assert 0 < decay_before < .0001
    assert RollbackState(**state.to_dict()).to_dict() == state.to_dict()


def test_rollback_noise_grows_to_cap_and_changes_zero_bias_without_touching_source():
    state = RollbackState(learning_rate=.01, patience=1, noise_strength=.01,
                          noise_factor=.8, max_noise_strength=.05)
    state.observe_validation(1, 1.)
    strengths = []
    for epoch in range(2, 40):
        state.observe_validation(epoch, 2. + epoch)
        strengths.append(state.rolled_back(epoch)['noise_strength'])
    assert np.isclose(strengths[0], .018)
    assert all(a < b <= .05 for a, b in zip(strengths, strengths[1:]))
    increases = np.diff(strengths)
    assert all(a > b for a, b in zip(increases, increases[1:]))
    assert RollbackState(**state.to_dict()).to_dict() == state.to_dict()

    f = Filter(3, rng=np.random.default_rng(5))
    original = f.weights.copy()
    perturb_filters([f], .05, 42, 1)
    assert not np.array_equal(f.weights, original)
    assert np.all(np.abs(f.weights - original) <= .050001 * np.abs(original))
    assert f.bias != 0
    other = Filter(3, rng=np.random.default_rng(5))
    perturb_filters([other], .05, 42, 1)
    np.testing.assert_array_equal(other.weights, f.weights)
    assert other.bias == f.bias
    assert np.array_equal(original, Filter(3, rng=np.random.default_rng(5)).weights)


def test_zero_noise_and_disabled_rollback_stay_disabled():
    state = RollbackState(learning_rate=.001, patience=1, noise_strength=0.)
    state.observe_validation(1, 1.)
    state.observe_validation(2, 2.)
    assert state.rolled_back(2)['noise_strength'] == 0.
    state.patience = 0
    assert not state.observe_validation(3, 3.)[2]


@pytest.mark.parametrize('filename_only', [False, True])
def test_trainer_restores_actual_window_weights_after_resume(tmp_path, monkeypatch, filename_only):
    """Use tagged weights and scripted validation; no dataset training occurs."""
    import json
    import trainer
    monkeypatch.setattr(trainer.Experiment, 'ENABLE_CUDA', False)
    monkeypatch.setattr(trainer.Experiment, 'ENABLE_ROLLBACK_NOISE', False)
    monkeypatch.setattr(trainer.Experiment, 'TOTAL_EPOCHS', 6)

    config = {'input_shape': [3, 2, 2], 'grid_size': 2, 'num_classes': 1,
              'architecture': [{'filter_groups': [{'count': 6, 'kernel': 1}],
                                'activation': 'linear'}]}
    config_path = tmp_path / 'model.json'
    config_path.write_text(json.dumps(config))
    output = tmp_path / 'run'
    losses = {1: 1., 2: 2.5, 3: 2.1, 4: 2.4, 5: 2.3, 6: 2.2}
    interrupt = [5]

    def fake_train(model, dataset, loss, *, epoch, **kwargs):
        if epoch == interrupt[0]:
            raise KeyboardInterrupt
        for f in trainer.filter_objects(model):
            f.weights.fill(epoch)
        return {'total': 100. - epoch}  # Must never influence selection.

    monkeypatch.setattr(trainer, 'VOCDataset', lambda *a, **k: range(10))
    monkeypatch.setattr(trainer, 'train_epoch', fake_train)
    monkeypatch.setattr(trainer, 'validate_epoch',
                        lambda *a, epoch, **k: {'total': losses[epoch]})
    shared = ['--output', str(output), '--device', 'cpu',
              '--validate-every', '1', '--rollback-noise', '0']
    trainer.main(['--config', str(config_path), '--epochs', '6', *shared])
    assert trainer.read_checkpoint(output / 'latest.npz')['epoch'] == 4
    assert trainer.read_checkpoint(output / 'rollback_candidate.npz')['epoch'] == 3
    interrupt[0] = 7
    arguments = ([str(output / 'latest.npz')] if filename_only else
                 ['--resume', str(output / 'latest.npz'), '--epochs', '2', *shared])
    model = trainer.main(arguments)
    for f in trainer.filter_objects(model):
        np.testing.assert_array_equal(f.weights, 3.)
    restored = trainer.read_checkpoint(output / 'latest.npz')
    assert restored['training_state']['events'][-1]['selected_epoch'] == 3
    assert restored['training_state']['events'][-1]['start_epoch'] == 4
    assert restored['training_state']['schedule_end_epoch'] == 6
    assert restored['training_state']['logical_epoch'] == 3
    assert trainer.read_checkpoint(output / 'best.npz')['epoch'] == 1
    assert len(list(output.glob('rollback_candidate*.npz'))) == 1


def test_epoch_coordinates_rewind_and_preserve_branches_across_multiple_rollbacks():
    events = [dict(trigger_epoch=6, selected_epoch=3),
              dict(trigger_epoch=10, selected_epoch=8)]
    coordinates = epoch_coordinates(12, events)
    assert [coordinates[n] for n in range(1, 13)] == [1, 2, 3, 4, 5, 6, 4, 5, 6, 7, 6, 7]
    assert kept_epoch(6, events) == 3
    assert kept_epoch(10, events) == 5
    assert kept_epoch(12, events) == 7


def test_fifth_retry_commits_search_best_and_advances_until_improvement():
    state = RollbackState(learning_rate=.001, patience=2, max_rollbacks=5)
    state.observe_validation(1, 1.)
    for epoch in range(2, 12):
        _, _, ready = state.observe_validation(epoch, float(epoch))
        if ready:
            event = state.rolled_back(epoch)
    assert len(state.events) == 5
    assert [e['kind'] for e in state.events] == ['rollback'] * 4 + ['give_up']
    assert event['selected_epoch'] == 2 and event['selected_val'] == 2.
    assert event['noise_strength'] == 0.
    assert state.retry_exhausted
    assert kept_epoch(11, state.events) == epoch_coordinates(11, state.events)[11]
    assert epoch_coordinates(12, state.events)[12] == state.logical_epoch + 1
    # Further misses cannot rewind this stalled stretch again.
    for epoch in range(12, 25):
        assert state.observe_validation(epoch, 3.) == (False, False, False)
    assert state.observe_validation(25, 1.5) == (False, False, False)
    assert not state.retry_exhausted and state.retry_rollbacks == 0
    assert RollbackState(**state.to_dict()).to_dict() == state.to_dict()


def test_retry_limit_loads_search_weights_and_survives_resume(tmp_path, monkeypatch):
    import json
    import trainer

    monkeypatch.setattr(trainer.Experiment, 'ENABLE_CUDA', False)
    config = {'input_shape': [3, 2, 2], 'grid_size': 2, 'num_classes': 1,
              'architecture': [{'filter_groups': [{'count': 6, 'kernel': 1}], 'activation': 'linear'}]}
    config_path = tmp_path / 'model.json'
    config_path.write_text(json.dumps(config))
    output = tmp_path / 'run'
    interrupted = [True]
    entry_weights = []

    def fake_train(model, dataset, loss, *, epoch, **kwargs):
        if epoch == 4:
            if interrupted[0]:
                raise KeyboardInterrupt
            entry_weights.append(float(trainer.filter_objects(model)[0].weights.flat[0]))
        for f in trainer.filter_objects(model):
            f.weights.fill(epoch)
        return {'total': float(epoch)}

    monkeypatch.setattr(trainer, 'VOCDataset', lambda *a, **k: range(10))
    monkeypatch.setattr(trainer, 'train_epoch', fake_train)
    monkeypatch.setattr(trainer, 'validate_epoch', lambda *a, epoch, **k:
                        {'total': {1: 1., 2: 2., 3: 4., 4: 3., 5: 3.}[epoch]})
    shared = ['--output', str(output), '--validate-every', '1', '--rollback-patience', '1',
              '--rollback-max', '2', '--rollback-noise', '0']
    trainer.main(['--config', str(config_path), '--epochs', '5', *shared])
    meta = trainer.read_checkpoint(output / 'latest.npz')
    assert meta['training_state']['events'][-1]['kind'] == 'give_up'
    assert meta['training_state']['events'][-1]['selected_epoch'] == 2
    assert meta['training_state']['logical_epoch'] == 3
    interrupted[0] = False
    trainer.main(['--resume', str(output / 'latest.npz'), '--epochs', '2', *shared])
    assert entry_weights == [2.]  # Search best, not last window's epoch-3 weights.
    meta = trainer.read_checkpoint(output / 'latest.npz')
    assert meta['training_state']['logical_epoch'] == 5
    assert meta['training_state']['retry_exhausted']
    assert len(meta['training_state']['events']) == 2


def test_compaction_keeps_two_points_per_finished_epoch_and_active_rows(tmp_path):
    path = tmp_path / "progress.csv"
    path.write_text(
        "epoch,image,elapsed_seconds,mean_loss\n"
        "1,100,1,4.0\n1,200,2,3.9\n1,300,3,3.8\n"
        "2,100,4,3.7\n2,200,5,3.6\n"
        "3,100,6,3.5\n3,200,7,3.4\n3,300,8,3.3\n"
    )
    compact_progress(path, 2)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(int(r["epoch"]), int(r["image"])) for r in rows] == [
        (1, 100), (1, 300), (2, 100), (2, 200),
        (3, 100), (3, 200), (3, 300),
    ]
    compact_progress(path, 3)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(int(r["epoch"]), int(r["image"])) for r in rows][-2:] == [(3, 100), (3, 300)]


def test_rollback_retry_uses_a_new_epoch_image_order():
    state = RollbackState(learning_rate=.001, patience=1)
    assert state.observe_validation(5, 2.0)[0]
    assert state.observe_validation(6, 3.0)[2]
    state.rolled_back(6)
    assert state.branch_start == 7
    previous = sample_indices(100, 0, seed=42, epoch=6, fixed_subset=False)
    retry = sample_indices(100, 0, seed=42, epoch=7, fixed_subset=False)
    np.testing.assert_array_equal(retry, sample_indices(100, 0, 42, 7, False))
    assert not np.array_equal(previous, retry)
    np.testing.assert_array_equal(np.sort(retry), np.arange(100))

    for fixed_subset in (False, True):
        previous_limited = sample_indices(100, 25, 42, 6, fixed_subset)
        retry_limited = sample_indices(100, 25, 42, 7, fixed_subset)
        assert not np.array_equal(previous_limited, retry_limited)
        assert len(np.unique(retry_limited)) == 25
        if fixed_subset:
            np.testing.assert_array_equal(np.sort(previous_limited), np.sort(retry_limited))


def test_flag_free_arguments_and_filename_only_resume(tmp_path):
    from trainer import parse_args
    from experiment_config import ExperimentConfig

    args = parse_args([])
    assert args.device == 'cuda'
    assert args.config == ExperimentConfig.MODEL_CONFIG
    assert args.epochs is None  # Use the configured effective target.
    assert args.batch_size == ExperimentConfig.BATCH_SIZE
    checkpoint = tmp_path / 'latest.npz'
    args = parse_args([str(checkpoint)])
    assert args.resume == checkpoint and args.output == tmp_path
    assert args.config is None
