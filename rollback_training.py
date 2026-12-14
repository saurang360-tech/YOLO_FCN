"""Validation-driven rollback state and small, durable training history."""

import csv
from pathlib import Path
import numpy as np


EVENT_FIELDS = ("trigger_epoch", "best_epoch", "start_epoch", "end_epoch",
                "best_val", "learning_rate_before", "learning_rate_after",
                "noise_strength")


class RollbackState:
    def __init__(self, *, learning_rate, patience=5, lr_factor=1.0, max_rollbacks=0,
                 noise_strength=0.05, noise_factor=0.8,
                 min_learning_rate=1.e-5, min_noise_strength=0.001,
                 best_val=None, best_epoch=None, misses=0, rollbacks=0,
                 branch_start=1, events=None):
        self.learning_rate = float(learning_rate)
        self.patience = int(patience)
        self.lr_factor = float(lr_factor)
        self.max_rollbacks = int(max_rollbacks)
        self.noise_strength = float(noise_strength)
        self.noise_factor = float(noise_factor)
        self.min_learning_rate = float(min_learning_rate)
        self.min_noise_strength = float(min_noise_strength)
        self.best_val = best_val
        self.best_epoch = best_epoch
        self.misses = int(misses)
        self.rollbacks = int(rollbacks)
        self.branch_start = int(branch_start)
        self.events = list(events or [])

    def to_dict(self):
        return {name: getattr(self, name) for name in (
            "learning_rate", "patience", "lr_factor", "max_rollbacks",
            "noise_strength", "noise_factor", "min_learning_rate", "min_noise_strength",
            "best_val", "best_epoch", "misses", "rollbacks", "branch_start", "events")}

    def improved(self, epoch, value):
        if self.best_val is not None and value >= self.best_val:
            return False
        self.best_val = float(value)
        self.best_epoch = int(epoch)
        self.misses = 0
        self.branch_start = int(epoch) + 1
        return True

    def missed(self):
        self.misses += 1
        return (self.patience > 0 and self.best_epoch is not None
                and self.misses >= self.patience
                and (self.max_rollbacks == 0 or self.rollbacks < self.max_rollbacks))

    def rolled_back(self, epoch):
        before = self.learning_rate
        noise_strength = self.noise_strength
        self.learning_rate = max(min(self.learning_rate, self.min_learning_rate),
                                 self.learning_rate * self.lr_factor)
        self.noise_strength = max(min(self.noise_strength, self.min_noise_strength),
                                  self.noise_strength * self.noise_factor)
        event = {
            "trigger_epoch": int(epoch), "best_epoch": self.best_epoch,
            "start_epoch": self.branch_start, "end_epoch": int(epoch),
            "best_val": self.best_val, "learning_rate_before": before,
            "learning_rate_after": self.learning_rate,
            "noise_strength": noise_strength,
        }
        self.events.append(event)
        self.rollbacks += 1
        self.misses = 0
        self.branch_start = int(epoch) + 1
        return event


def perturb_filters(filters, strength, seed, rollback_number):
    """Jitter restored weights by at most strength; move zero biases too."""
    if strength <= 0:
        return
    rng = np.random.default_rng(np.random.SeedSequence([seed, rollback_number, 2026]))
    for f in filters:
        weights = f.weights
        noise = rng.uniform(-strength, strength, size=weights.shape).astype(np.float32)
        weights += weights * f.xp.asarray(noise)
        # An initially zero bias needs a scale, or it can never be explored.
        rms = float(f.xp.sqrt(f.xp.mean(weights * weights)))
        bias = float(f.bias)
        f.bias = np.float32(bias + rng.uniform(-strength, strength) * max(abs(bias), rms))


def write_events(path, events):
    """Rewrite tiny event history atomically; checkpoint state is authoritative."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EVENT_FIELDS)
        writer.writeheader()
        writer.writerows(events)
    temporary.replace(path)


def compact_progress(path, completed_epoch):
    """Keep first and final progress samples per completed epoch."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return
    temporary = path.with_name(path.name + ".tmp")
    with path.open(newline="", encoding="utf-8") as source, temporary.open(
            "w", newline="", encoding="utf-8") as target:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            return
        writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
        writer.writeheader()
        first = last = None
        current_epoch = None
        for row in reader:
            try:
                epoch = int(row["epoch"])
            except (KeyError, ValueError):
                continue
            if epoch > completed_epoch:
                if first is not None:
                    writer.writerow(first)
                    if last != first:
                        writer.writerow(last)
                    first = last = None
                writer.writerow(row)
                continue
            if epoch != current_epoch:
                if first is not None:
                    writer.writerow(first)
                    if last != first:
                        writer.writerow(last)
                first = row
                current_epoch = epoch
            last = row
        if first is not None:
            writer.writerow(first)
            if last != first:
                writer.writerow(last)
    temporary.replace(path)
