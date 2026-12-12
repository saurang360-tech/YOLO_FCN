"""One learned 3-D convolution kernel and bias."""
import numpy as np


class Filter:
    def __init__(self, input_depth, kernel_height=3, kernel_width=3, rng=None, *, xp=np):
        if min(input_depth, kernel_height, kernel_width) <= 0:
            raise ValueError('Filter dimensions must be positive')
        rng = np.random.default_rng() if rng is None else rng
        self.xp = xp
        # Initialize with the same seeded NumPy generator on either device.
        shape = (input_depth, kernel_height, kernel_width)
        weights = rng.standard_normal(shape) * np.sqrt(2.0 / np.prod(shape))
        self.weights = xp.asarray(weights, dtype=np.float32)
        self.bias = xp.zeros((), dtype=np.float32)[()]
        self.zero_grad()

    def zero_grad(self):
        self.grad_weights = self.xp.zeros_like(self.weights)
        self.grad_bias = self.xp.zeros_like(self.bias)[()]

    def step(self, learning_rate):
        self.weights -= np.float32(learning_rate) * self.grad_weights
        self.bias -= np.float32(learning_rate) * self.grad_bias
