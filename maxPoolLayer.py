"""CPU or CUDA max pooling for CHW or NCHW tensors with optional overlap."""
import numpy as np


class MaxPoolLayer:
    def __init__(self, kernel_size=2, stride=None, *, xp=np):
        self.xp = xp
        self.kh, self.kw = self._pair(kernel_size)
        self.sh, self.sw = self._pair(kernel_size if stride is None else stride)
        if min(self.kh, self.kw, self.sh, self.sw) <= 0:
            raise ValueError('Pool kernel and stride must be positive')
        self.last_shape = None
        self.argmax_positions = None
        self.single_input = False

    @staticmethod
    def _pair(value):
        return (value, value) if isinstance(value, int) else tuple(value)

    def output_shape(self, input_shape):
        if len(input_shape) == 4:
            return (input_shape[0], *self.output_shape(input_shape[1:]))
        c, h, w = input_shape
        if h < self.kh or w < self.kw:
            raise ValueError('Pooling kernel larger than input')
        return c, (h - self.kh) // self.sh + 1, (w - self.kw) // self.sw + 1

    def forward(self, x, *, cache=True):
        xp = self.xp
        x = xp.asarray(x, dtype=np.float32)
        if x.ndim not in (3, 4):
            raise ValueError('Expected (C,H,W) or (N,C,H,W) tensor')
        single = x.ndim == 3
        if single:
            x = x[None]
        n, c, oh, ow = self.output_shape(x.shape)
        if xp.__name__ == 'cupy':
            from gpu_pooling import forward

            out, winners = forward(x, (n, c, oh, ow), (self.kh, self.kw),
                                   (self.sh, self.sw), cache=cache)
            self.single_input = single
            self.last_shape = x.shape if cache else None
            self.argmax_positions = winners
            return out[0] if single else out
        windows = xp.lib.stride_tricks.sliding_window_view(x, (self.kh, self.kw), axis=(2, 3))
        patches = windows[:, :, ::self.sh, ::self.sw].reshape(n, c, oh, ow, self.kh * self.kw)
        # Flatten each window in row-major order so ties use the first maximum.
        winners = patches.argmax(axis=-1, keepdims=True)
        out = xp.take_along_axis(patches, winners, axis=-1)[..., 0]
        self.single_input = single
        if not cache:
            self.last_shape = self.argmax_positions = None
            return out[0] if single else out
        rows, cols = xp.divmod(winners[..., 0], self.kw)
        locations = xp.empty((n, c, oh, ow, 2), dtype=np.int32)
        locations[..., 0] = rows + xp.arange(oh)[None, None, :, None] * self.sh
        locations[..., 1] = cols + xp.arange(ow)[None, None, None, :] * self.sw
        self.last_shape, self.argmax_positions = x.shape, locations
        return out[0] if single else out

    def backward(self, output_gradient):
        if self.last_shape is None:
            raise RuntimeError('Call forward before backward')
        xp = self.xp
        grad = xp.asarray(output_gradient, dtype=np.float32)
        if self.single_input:
            grad = grad[None]
        if grad.shape != self.argmax_positions.shape[:4]:
            raise ValueError('Output gradient shape mismatch')
        if xp.__name__ == 'cupy':
            from gpu_pooling import backward

            dx = backward(grad, self.argmax_positions, self.last_shape,
                          (self.kh, self.kw), (self.sh, self.sw))
            return dx[0] if self.single_input else dx
        dx = xp.zeros(self.last_shape, dtype=np.float32)
        batches = xp.arange(grad.shape[0])[:, None, None, None]
        channels = xp.arange(grad.shape[1])[None, :, None, None]
        rows, cols = self.argmax_positions[..., 0], self.argmax_positions[..., 1]
        # Overlapping windows can send gradients to the same input pixel.
        xp.add.at(dx, (batches, channels, rows, cols), grad)
        return dx[0] if self.single_input else dx
