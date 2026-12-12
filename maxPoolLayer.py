"""CPU-only non-overlapping or overlapping max-pool layer for (C,H,W)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class MaxPoolLayer:
    def __init__(self, kernel_size=2, stride=None):
        self.kh, self.kw = self._pair(kernel_size)
        self.sh, self.sw = self._pair(kernel_size if stride is None else stride)
        if min(self.kh, self.kw, self.sh, self.sw) <= 0:
            raise ValueError('Pool kernel and stride must be positive')
        self.last_shape = None
        self.argmax_positions = None

    @staticmethod
    def _pair(value):
        return (value, value) if isinstance(value, int) else tuple(value)

    def output_shape(self, input_shape):
        c, h, w = input_shape
        if h < self.kh or w < self.kw:
            raise ValueError('Pooling kernel larger than input')
        return c, (h - self.kh) // self.sh + 1, (w - self.kw) // self.sw + 1

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 3:
            raise ValueError('Expected (C,H,W) tensor')
        c, oh, ow = self.output_shape(x.shape)
        windows = sliding_window_view(x, (self.kh, self.kw), axis=(1, 2))
        patches = windows[:, ::self.sh, ::self.sw].reshape(c, oh, ow, self.kh * self.kw)
        # Flatten each window in row-major order so ties use the first maximum.
        winners = patches.argmax(axis=-1, keepdims=True)
        out = np.take_along_axis(patches, winners, axis=-1)[..., 0]
        rows, cols = np.divmod(winners[..., 0], self.kw)
        locations = np.empty((c, oh, ow, 2), dtype=np.int32)
        locations[..., 0] = rows + np.arange(oh)[:, None] * self.sh
        locations[..., 1] = cols + np.arange(ow) * self.sw
        self.last_shape, self.argmax_positions = x.shape, locations
        return out

    def backward(self, output_gradient):
        if self.last_shape is None:
            raise RuntimeError('Call forward before backward')
        grad = np.asarray(output_gradient, dtype=np.float32)
        if grad.shape != self.argmax_positions.shape[:3]:
            raise ValueError('Output gradient shape mismatch')
        dx = np.zeros(self.last_shape, dtype=np.float32)
        channels = np.arange(grad.shape[0])[:, None, None]
        rows, cols = self.argmax_positions[..., 0], self.argmax_positions[..., 1]
        # Overlapping windows can send gradients to the same input pixel.
        np.add.at(dx, (channels, rows, cols), grad)
        return dx
