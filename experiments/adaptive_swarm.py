"""Metric-driven control logic for the isolated small-network swarm trial."""
from dataclasses import dataclass


@dataclass
class AdaptiveSwarm:
    learning_rate: float = .03
    min_learning_rate: float = .001
    lr_reduction: float = .5
    plateau_validations: int = 2
    noise_strength: float = .15
    min_noise: float = .05
    max_noise: float = .30
    noise_growth: float = .20
    noise_progress_decay: float = .90
    map_delta: float = 1e-5
    loss_delta: float = 1e-3
    best_map: float = -1.
    best_loss: float = float('inf')
    stale: int = 0
    updates: int = 0

    def observe(self, map50: float, loss: float) -> dict:
        """Adapt only after validation evidence; wall-clock/epoch do not matter."""
        improved = (map50 > self.best_map + self.map_delta or
                    (map50 >= self.best_map - self.map_delta and
                     loss < self.best_loss - self.loss_delta))
        if improved:
            self.best_map = max(self.best_map, float(map50))
            self.best_loss = min(self.best_loss, float(loss))
            self.stale = 0
            self.noise_strength = max(self.min_noise,
                                      self.noise_strength * self.noise_progress_decay)
            action = 'progress'
        else:
            self.stale += 1
            action = 'hold'
            if self.stale >= self.plateau_validations:
                old_lr = self.learning_rate
                self.learning_rate = max(self.min_learning_rate,
                                         self.learning_rate * self.lr_reduction)
                self.noise_strength = min(self.max_noise,
                    self.noise_strength + (self.max_noise-self.noise_strength)*self.noise_growth)
                self.stale = 0
                action = 'explore' if self.learning_rate == old_lr else 'reduce_lr_and_explore'
        self.updates += 1
        return dict(action=action, learning_rate=self.learning_rate,
                    noise_strength=self.noise_strength, best_map=self.best_map,
                    best_loss=self.best_loss, validation_updates=self.updates)


def perturb_arrays(parameters, strength, rng):
    """Apply bounded relative weight noise and a channel-scale bias perturbation."""
    import numpy as np
    for weights, bias in parameters:
        w = np.asarray(weights)
        w += w * rng.uniform(-strength, strength, size=w.shape).astype(w.dtype)
        scale = max(float(np.sqrt(np.mean(w.astype(np.float64) ** 2))), abs(float(bias)))
        bias[...] += np.asarray(rng.uniform(-strength, strength) * scale, dtype=bias.dtype)
