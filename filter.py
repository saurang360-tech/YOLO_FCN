"""One learned 3-D convolution kernel and bias (no GPU)."""
import numpy as np


class Filter:
    def __init__(self, input_depth, kernel_height=3, kernel_width=3, rng=None):
        if min(input_depth, kernel_height, kernel_width) <= 0:
            raise ValueError('Filter dimensions must be positive')
        rng = np.random.default_rng() if rng is None else rng
        self.weights = (rng.standard_normal((input_depth, kernel_height, kernel_width)) *
                        np.sqrt(2.0 / (input_depth * kernel_height * kernel_width))).astype(np.float32)
        self.bias = np.float32(0)
        self.zero_grad()

    def zero_grad(self):
        self.grad_weights = np.zeros_like(self.weights)
        self.grad_bias = np.float32(0)

    def step(self, learning_rate):
        self.weights -= np.float32(learning_rate) * self.grad_weights
        self.bias -= np.float32(learning_rate) * self.grad_bias
