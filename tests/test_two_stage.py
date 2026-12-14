import numpy as np
import matplotlib.pyplot as plt

from detectionLoss import DetectionLoss
from plot_two_stage import full_loss
from train_two_stage import phase_for_epoch, should_validate


def test_two_stage_alternates_equal_phases_and_waits_two_cycles_to_validate():
    assert [phase_for_epoch(epoch, 2, True) for epoch in range(1, 13)] == [
        "grid_class", "grid_class", "joint", "joint",
        "grid_class", "grid_class", "joint", "joint",
        "grid_class", "grid_class", "joint", "joint",
    ]
    assert [epoch for epoch in range(1, 13)
            if should_validate(epoch, 2, True, 5, 12)] == [8, 12]
    assert [epoch for epoch in range(1, 9)
            if should_validate(epoch, 2, False, 5, 8)] == [5, 8]


def test_grid_class_phase_has_zero_box_gradient_but_keeps_other_gradients():
    sample = {"image": np.zeros((3, 8, 8), dtype=np.float32),
              "boxes": np.array([[1, 1, 5, 5]], dtype=np.float32),
              "labels": np.array([1])}
    predictions = np.zeros((7, 2, 2), dtype=np.float32)
    metrics, gradient = DetectionLoss(num_classes=2, box_weight=0)(predictions, sample)
    assert metrics["box"] > 0  # Measured even when excluded from the objective.
    assert metrics["total"] == metrics["objectness"] + metrics["classification"]
    assert np.all(gradient[1:5] == 0)
    assert np.any(gradient[0] != 0)
    assert np.any(gradient[5:] != 0)


def test_full_plot_loss_is_independent_of_optimization_phase():
    components = {"objectness": .04, "box": .14, "classification": 1.65}
    assert np.isclose(full_loss(components, 5, 1), 2.39)
    assert np.isclose(full_loss({key: value * 10 for key, value in components.items()}, 5, 1) / 10,
                      2.39)


def test_live_two_stage_plot_uses_full_loss_for_both_phases(tmp_path, monkeypatch):
    import plot_two_stage

    plt.switch_backend("Agg")
    (tmp_path / "progress.csv").write_text(
        "epoch,image,elapsed_seconds,mean_loss,class_error_pct\n"
        "1,100,60,1.69,50\n2,100,120,2.39,49\n3,100,180,1.68,48\n"
    )
    (tmp_path / "metrics.csv").write_text(
        "epoch,phase,total,objectness,box,classification,class_error_pct\n"
        "1,train,1.69,0.04,0.14,1.65,50\n"
        "2,train,2.39,0.04,0.14,1.65,49\n"
    )
    (tmp_path / "latest.npz").write_bytes(b"placeholder")
    monkeypatch.setattr(plot_two_stage, "read_checkpoint", lambda path: {
        "training_state": {"experiment": "two_stage_v1"},
        "loss_config": {"box_weight": 5.0, "class_weight": 1.0},
        "progress": {"epoch": 3, "seen": 100,
                     "sums": {"objectness": 4, "box": 14, "classification": 165}},
    })
    monkeypatch.setattr(plt, "show", lambda: None)
    animation = plot_two_stage.main(["--output", str(tmp_path)])
    animation._draw_was_started = True
    ax = plt.gcf().axes[0]
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [2.39, 2.39])
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [2.39])
    plt.close("all")
