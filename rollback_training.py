"""Validation-driven rollback state and small, durable training history."""

import csv
from pathlib import Path
import numpy as np
from experiment_config import ExperimentConfig


EVENT_FIELDS = ("trigger_epoch", "best_epoch", "start_epoch", "end_epoch",
                "best_val", "learning_rate_before", "learning_rate_after",
                "noise_strength", "selected_epoch", "selected_val", "kind")


def epoch_coordinates(last_attempt, events):
    """Project unique attempt IDs onto an epoch axis that rewinds on rollback."""
    triggers = {int(e['trigger_epoch']): int(e.get('selected_epoch') or e['best_epoch'])
                for e in events if e.get('kind', 'rollback') != 'give_up'}
    coordinates = {}
    logical = 1
    for attempt in range(1, last_attempt + 1):
        coordinates[attempt] = logical
        selected = triggers.get(attempt)
        logical = coordinates[selected] + 1 if selected is not None else logical + 1
    return coordinates


def kept_epoch(last_attempt, events):
    if last_attempt == 0:
        return 0
    coordinates = epoch_coordinates(last_attempt, events)
    selected = next((int(e.get('selected_epoch') or e['best_epoch']) for e in events
                     if int(e['trigger_epoch']) == last_attempt
                     and e.get('kind', 'rollback') != 'give_up'), last_attempt)
    return coordinates[selected]


class RollbackState:
    def __init__(self, *, learning_rate, patience=5, lr_factor=1.0, max_rollbacks=0,
                 noise_strength=0.01, noise_factor=0.8, max_noise_strength=0.05,
                 min_learning_rate=1.e-5, min_noise_strength=0.001,
                 best_val=None, best_epoch=None, misses=0, rollbacks=0,
                 branch_start=1, events=None, reference_val=None,
                 candidate_epoch=None, candidate_val=None, selection_version=None,
                 initial_learning_rate=None, schedule_end_epoch=None,
                 logical_epoch=None, schedule_epoch=1, retry_rollbacks=0,
                 retry_exhausted=False, search_best_epoch=None, search_best_val=None):
        self.learning_rate = float(learning_rate)
        self.patience = int(patience)
        self.lr_factor = float(lr_factor)
        self.max_rollbacks = int(max_rollbacks)
        self.noise_strength = float(noise_strength)
        self.noise_factor = float(noise_factor)
        self.max_noise_strength = float(max_noise_strength)
        self.min_learning_rate = float(min_learning_rate)
        self.min_noise_strength = float(min_noise_strength)
        self.best_val = best_val
        self.best_epoch = best_epoch
        self.misses = int(misses)
        self.rollbacks = int(rollbacks)
        self.branch_start = int(branch_start)
        self.events = list(events or [])
        self.initial_learning_rate = float(initial_learning_rate if initial_learning_rate is not None
                                           else self.events[0]['learning_rate_before'] if self.events
                                           else learning_rate)
        self.schedule_end_epoch = schedule_end_epoch
        self.logical_epoch = logical_epoch
        self.schedule_epoch = int(schedule_epoch)
        self.retry_rollbacks = int(retry_rollbacks)
        self.retry_exhausted = bool(retry_exhausted)
        self.search_best_epoch = search_best_epoch
        self.search_best_val = search_best_val
        self.search_best_changed = False
        self.reference_val = best_val if reference_val is None else reference_val
        self.candidate_epoch = candidate_epoch
        self.candidate_val = candidate_val
        self.selection_version = 1
        if selection_version is None:
            # Old runs kept only the global-best weights. Their missed checks
            # cannot be candidates: the corresponding weights were not saved.
            self.misses = 0

    def to_dict(self):
        return {name: getattr(self, name) for name in (
            "learning_rate", "patience", "lr_factor", "max_rollbacks",
            "noise_strength", "noise_factor", "min_learning_rate", "min_noise_strength",
            "best_val", "best_epoch", "misses", "rollbacks", "branch_start", "events",
            "max_noise_strength", "reference_val", "candidate_epoch", "candidate_val",
            "selection_version", "initial_learning_rate", "schedule_end_epoch",
            "logical_epoch", "schedule_epoch", "retry_rollbacks", "retry_exhausted",
            "search_best_epoch", "search_best_val")}

    def set_epoch(self, epoch, end_epoch, *, schedule=None):
        """Cosine decay follows elapsed epoch budget, independent of rollbacks."""
        self.schedule_end_epoch = int(end_epoch)
        self.schedule_epoch = max(self.schedule_epoch, int(epoch))
        self._schedule = schedule or ExperimentConfig(1, batch_size=1, total_epochs=end_epoch)
        self.learning_rate = self._schedule.learning_rate_at_epoch(
            self.schedule_epoch, self.initial_learning_rate)

    def weight_decay(self, base):
        """Let regularization weaken with the learning rate, never grow."""
        if hasattr(self, '_schedule'):
            return self._schedule.weight_decay_at_epoch(self.schedule_epoch, base)
        return float(base)

    def observe_validation(self, epoch, value):
        """Track global best separately from the current retry's baseline."""
        if not np.isfinite(value):
            raise ValueError('Validation loss must be finite')
        global_best = self.best_val is None or value < self.best_val
        self.search_best_changed = False
        if global_best:
            self.best_val, self.best_epoch = float(value), int(epoch)
            self.reset_search()
        elif self.retry_exhausted and self.reference_val is not None and value >= self.reference_val:
            return False, False, False  # Keep advancing until validation improves.
        elif self.retry_exhausted:
            self.reset_search()
        if not global_best and (self.search_best_val is None or value < self.search_best_val):
            self.search_best_epoch, self.search_best_val = int(epoch), float(value)
            self.search_best_changed = True
        if self.reference_val is None or value < self.reference_val:
            self.reference_val = float(value)
            self.reset_candidates()
            self.branch_start = int(epoch) + 1
            return global_best, False, False
        if self.patience == 0:
            return global_best, False, False
        self.misses += 1
        candidate = self.candidate_val is None or value < self.candidate_val
        if candidate:
            self.candidate_epoch, self.candidate_val = int(epoch), float(value)
        return global_best, candidate, self.misses >= self.patience

    def reset_candidates(self):
        self.misses = 0
        self.candidate_epoch = self.candidate_val = None

    def reset_search(self):
        self.retry_rollbacks = 0
        self.retry_exhausted = False
        self.search_best_epoch = self.search_best_val = None

    def will_give_up(self):
        return self.max_rollbacks > 0 and self.retry_rollbacks + 1 >= self.max_rollbacks

    def rolled_back(self, epoch):
        if self.candidate_epoch is None:
            raise ValueError('No saved validation candidate to restore')
        before = self.learning_rate
        give_up = self.will_give_up()
        selected_epoch = self.search_best_epoch if give_up else self.candidate_epoch
        selected_val = self.search_best_val if give_up else self.candidate_val
        if not give_up and self.noise_strength > 0:
            # Exponential approach to a cap: stronger exploration each retry,
            # with smaller increases as it approaches the limit.
            self.noise_strength += max(0., self.max_noise_strength - self.noise_strength) * (1. - self.noise_factor)
        event = {
            "trigger_epoch": int(epoch), "best_epoch": self.best_epoch,
            "selected_epoch": selected_epoch, "selected_val": selected_val,
            "start_epoch": selected_epoch + 1, "end_epoch": int(epoch),
            "best_val": self.best_val, "learning_rate_before": before,
            "learning_rate_after": self.learning_rate,
            "noise_strength": 0. if give_up else self.noise_strength,
            "kind": 'give_up' if give_up else 'rollback',
        }
        self.events.append(event)
        self.logical_epoch = kept_epoch(int(epoch), self.events)
        self.rollbacks += 1
        self.retry_rollbacks += 1
        self.retry_exhausted = give_up
        self.reference_val = selected_val
        self.reset_candidates()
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
