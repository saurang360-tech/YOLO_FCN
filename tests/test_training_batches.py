import numpy as np
import csv

from detectionLoss import DetectionLoss
from filter import Filter
from trainer import add_csv_columns, append_metrics, sample_indices, split_indices, summarize_metrics, train_epoch, validate_epoch


class TinyDataset:
    hits = 0

    def __init__(self, values):
        self.values = values
        self.misses = 0

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        self.misses += 1
        return {"value": self.values[index], "image": self.values[index], "image_id": str(index)}


class TinyModel:
    xp = np

    def __init__(self):
        self.weight = 0.0
        self.gradient = 0.0
        self.updates = []

    def forward(self, sample, cache=True):
        return np.full((len(sample), 1), self.weight, dtype=np.float32)

    def zero_grad(self):
        self.gradient = 0.0

    def backward(self, gradient, input_gradient=False):
        self.gradient += float(gradient.sum())

    def step(self, rate):
        self.updates.append(self.gradient)
        self.weight -= rate * self.gradient


class TinyLoss:
    def batch(self, prediction, samples, *, xp):
        return ([{"total": float(sample["value"])} for sample in samples],
                np.array([[sample["value"]] for sample in samples], dtype=np.float32))


def test_split_is_reproducible_and_disjoint():
    train, val = split_indices(11, 0.6, 42)
    assert len(train) == 7
    assert len(val) == 4
    assert set(train).isdisjoint(val)
    assert sorted([*train, *val]) == list(range(11))
    np.testing.assert_array_equal(train, split_indices(11, 0.6, 42)[0])


def test_training_applies_mean_gradient_per_complete_batch():
    dataset = TinyDataset([1, 2, 3, 4, 5])
    model = TinyModel()
    saves = []
    metrics = train_epoch(model, dataset, TinyLoss(), epoch=1, seed=42, limit=0,
                          fixed_subset=False, learning_rate=1, batch_size=2,
                          started=0, planned_last_epoch=1, log_every=0,
                          checkpoint_every=1, checkpoint_seconds=0,
                          checkpoint_callback=lambda epoch, progress: saves.append(progress["seen"]))
    values = [dataset.values[i] for i in sample_indices(5, 0, 42, 1, False)]
    np.testing.assert_allclose(model.updates, [np.mean(values[:2]), np.mean(values[2:4]), values[4]])
    assert saves == [2, 4, 5]
    assert metrics["total"] == 3


def test_weight_decay_shrinks_weights_but_not_biases():
    f = Filter(1, rng=np.random.default_rng(2))
    f.weights = np.ones_like(f.weights)
    f.bias = np.float32(2)
    f.zero_grad()
    f.step(.1, .2)
    np.testing.assert_allclose(f.weights, .98)
    assert f.bias == 2


def test_validation_shuffles_order_and_averages_all_images():
    dataset = TinyDataset([1, 2, 3, 4, 5])
    model = TinyModel()
    metrics = validate_epoch(model, dataset, TinyLoss(), epoch=1, limit=0, seed=42, log_every=0)
    assert metrics["total"] == 3
    assert dataset.misses == 5


def test_class_error_counts_wrong_assigned_classes():
    predictions = np.zeros((7, 2, 2), dtype=np.float32)
    sample = {
        "image": np.zeros((3, 4, 4), dtype=np.float32),
        "boxes": np.array([[0, 0, 2, 2], [2, 2, 4, 4]], dtype=np.float32),
        "labels": np.array([0, 1]),
    }
    metrics, _ = DetectionLoss(num_classes=2)(predictions, sample)
    assert metrics["positives"] == 2
    assert metrics["class_errors"] == 1
    assert summarize_metrics(metrics, 1)["class_error_pct"] == 50


def test_batched_loss_matches_single_image_loss_and_gradients():
    loss = DetectionLoss(num_classes=2, collision="largest")
    samples = [
        {"image": np.zeros((3, 4, 4), dtype=np.float32),
         "boxes": np.array([[0, 0, 2, 2], [2, 2, 4, 4]], dtype=np.float32),
         "labels": np.array([0, 1]), "difficult": np.array([False, False])},
        {"image": np.zeros((3, 4, 4), dtype=np.float32),
         "boxes": np.array([[0, 0, 2, 2]], dtype=np.float32),
         "labels": np.array([1]), "difficult": np.array([True])},
    ]
    predictions = np.random.default_rng(6).normal(size=(2, 7, 2, 2)).astype(np.float32)
    batch_metrics, batch_grad = loss.batch(predictions, samples)
    for i, sample in enumerate(samples):
        metrics, grad = loss(predictions[i], sample)
        for key in ("total", "objectness", "box", "classification", "class_errors", "positives"):
            np.testing.assert_allclose(batch_metrics[i][key], metrics[key], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(batch_grad[i], grad, rtol=1e-5, atol=1e-5)


def test_resumed_metrics_csv_gains_class_error_column(tmp_path):
    path = tmp_path / "metrics.csv"
    path.write_text("epoch,phase,total,positives\n1,val,3.0,2.0\n", encoding="utf-8")
    add_csv_columns(path, ["total", "positives", "class_errors", "class_error_pct"])
    append_metrics(path, 2, "val", {"total": 2.5, "positives": 2, "class_errors": 1,
                                    "class_error_pct": 50})
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["class_error_pct"] == ""
    assert rows[1]["class_error_pct"] == "50"
    assert rows[1]["positives"] == "2"
