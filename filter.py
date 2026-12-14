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
        self._weights = xp.asarray(weights, dtype=np.float32)
        self._bias = xp.zeros((), dtype=np.float32)
        self._grad_bias = xp.zeros_like(self._bias)
        self.grad_weights = xp.zeros_like(self.weights)

    @property
    def weights(self):
        return self._weights

    @weights.setter
    def weights(self, values):
        self._weights[...] = values

    @property
    def bias(self):
        return self._bias[()]

    @bias.setter
    def bias(self, value):
        self._bias[...] = value

    @property
    def grad_bias(self):
        return self._grad_bias[()]

    @grad_bias.setter
    def grad_bias(self, value):
        self._grad_bias[...] = value

    def bind(self, weights, bias, grad_weights, grad_bias):
        """Keep individual filter access for checkpointing and inspection."""
        self._weights, self._bias = weights, bias.reshape(())
        self.grad_weights, self._grad_bias = grad_weights, grad_bias.reshape(())

    def zero_grad(self):
        self.grad_weights.fill(0)
        self._grad_bias.fill(0)

    def step(self, learning_rate, weight_decay=0.0):
        self.weights -= np.float32(learning_rate) * (self.grad_weights + np.float32(weight_decay) * self.weights)
        self.bias -= np.float32(learning_rate) * self.grad_bias
