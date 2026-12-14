import csv

import numpy as np

from rollback_training import RollbackState, compact_progress, perturb_filters, write_events
from trainer import sample_indices
from filter import Filter


def test_five_misses_restore_from_best_and_track_discarded_branch(tmp_path):
    state = RollbackState(learning_rate=.01, patience=5, lr_factor=.5)
    assert state.improved(10, 3.0)
    for epoch in (15, 20, 25, 30):
        assert not state.missed()
    assert state.missed()
    event = state.rolled_back(35)
    assert (event["best_epoch"], event["start_epoch"], event["end_epoch"]) == (10, 11, 35)
    assert state.learning_rate == .005
    assert state.misses == 0
    assert state.branch_start == 36

    # A later retry must mark only its own discarded epochs.
    for _ in range(5):
        should_rollback = state.missed()
    assert should_rollback
    second = state.rolled_back(60)
    assert (second["start_epoch"], second["end_epoch"]) == (36, 60)
    assert not state.improved(65, 3.1)
    assert state.improved(70, 2.9)
    assert state.branch_start == 71
    assert RollbackState(**state.to_dict()).to_dict() == state.to_dict()

    path = tmp_path / "rollback_events.csv"
    write_events(path, state.events)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["learning_rate_after"] == "0.005"


def test_rollback_noise_anneals_and_changes_zero_bias_without_touching_source():
    state = RollbackState(learning_rate=.01, patience=1, lr_factor=.8,
                          noise_strength=.05, noise_factor=.5)
    state.improved(1, 2.0)
    assert state.missed()
    first = state.rolled_back(2)
    assert first["noise_strength"] == .05
    assert np.isclose(first["learning_rate_after"], .008)
    assert state.missed()
    second = state.rolled_back(3)
    assert second["noise_strength"] == .025
    assert np.isclose(second["learning_rate_after"], .0064)
    for epoch in range(4, 40):
        state.rolled_back(epoch)
    assert state.learning_rate == state.min_learning_rate
    assert state.noise_strength == state.min_noise_strength
    assert RollbackState(**state.to_dict()).to_dict() == state.to_dict()

    f = Filter(3, rng=np.random.default_rng(5))
    original = f.weights.copy()
    perturb_filters([f], .05, 42, 1)
    assert not np.array_equal(f.weights, original)
    assert np.any(f.weights != original)
    assert np.all(np.abs(f.weights - original) <= .050001 * np.abs(original))
    assert f.bias != 0
    other = Filter(3, rng=np.random.default_rng(5))
    perturb_filters([other], .05, 42, 1)
    np.testing.assert_array_equal(other.weights, f.weights)
    assert other.bias == f.bias
    assert np.array_equal(original, Filter(3, rng=np.random.default_rng(5)).weights)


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
    assert state.improved(5, 2.0)
    assert state.missed()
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
