"""CPU-only vectorized valid convolution. Each feature map owns a Filter.

Uses NumPy sliding windows + einsum; no CUDA, PyTorch, or GPU backend.
Input/output tensors are unbatched (C,H,W) float32.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from filter import Filter
import activation


class ConvLayer:
    def __init__(self, input_depth, filter_groups, activation_name='relu', rng=None):
        if not filter_groups:
            raise ValueError('At least one filter group is required')
        shapes = set()
        for group in filter_groups:
            if int(group['count']) <= 0:
                raise ValueError('Filter count must be positive')
            shapes.add((self._pair(group['kernel']), self._pair(group.get('stride', 1))))
        if len(shapes) != 1:
            raise NotImplementedError('Mixed kernel sizes or strides require future feature-map alignment')
        (self.kh, self.kw), (self.sh, self.sw) = next(iter(shapes))
        if min(self.kh, self.kw, self.sh, self.sw) <= 0:
            raise ValueError('Kernel dimensions and strides must be positive')
        self.filters = [Filter(input_depth, self.kh, self.kw, rng=rng)
                        for group in filter_groups for _ in range(group['count'])]
        self.activation_name = activation_name
        self.last_input = None
        self.last_z = None
        self.last_patches = None

    @staticmethod
    def _pair(value):
        if isinstance(value, int):
            return value, value
        if len(value) != 2:
            raise ValueError('kernel/stride must be int or a pair')
        return int(value[0]), int(value[1])

    @property
    def out_channels(self):
        return len(self.filters)

    def output_shape(self, input_shape):
        c, h, w = input_shape
        if c != self.filters[0].weights.shape[0]:
            raise ValueError('Input depth mismatch')
        if h < self.kh or w < self.kw:
            raise ValueError(f'Kernel {(self.kh, self.kw)} larger than input {(h, w)}')
        return self.out_channels, (h-self.kh)//self.sh+1, (w-self.kw)//self.sw+1

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 3:
            raise ValueError('Expected a single (C,H,W) image')
        self.output_shape(x.shape)
        # (C,OH,OW,KH,KW), as a strided view; no im2col memory copy.
        patches = sliding_window_view(x, (self.kh, self.kw), axis=(1,2))
        patches = patches[:, ::self.sh, ::self.sw]
        weights = np.stack([f.weights for f in self.filters])
        biases = np.asarray([f.bias for f in self.filters], dtype=np.float32)
        z = np.einsum('cijab,fcab->fij', patches, weights, optimize=True)
        z = (z+biases[:,None,None]).astype(np.float32, copy=False)
        self.last_input, self.last_z, self.last_patches = x, z, patches
        return activation.forward(z, self.activation_name)

    def backward(self, output_gradient):
        if self.last_input is None:
            raise RuntimeError('Call forward before backward')
        delta = activation.backward(self.last_z, np.asarray(output_gradient, dtype=np.float32), self.activation_name)
        if delta.shape != self.last_z.shape:
            raise ValueError('Output gradient shape mismatch')
        # Kernel gradients sum over every spatial position where a weight was used.
        dw = np.einsum('fij,cijab->fcab', delta, self.last_patches, optimize=True)
        db = delta.sum(axis=(1,2))
        weights = np.stack([f.weights for f in self.filters])
        dx = np.zeros_like(self.last_input)
        # Each kernel offset contributes to the overlapped regions of the input.
        for a in range(self.kh):
            for b in range(self.kw):
                dx[:, a:a+self.sh*delta.shape[1]:self.sh,
                   b:b+self.sw*delta.shape[2]:self.sw] += np.einsum(
                       'fij,fc->cij',delta,weights[:,:,a,b],optimize=True)
        for idx, f in enumerate(self.filters):
            f.grad_weights += dw[idx]
            f.grad_bias += db[idx]
        return dx

    def zero_grad(self):
        for f in self.filters:
            f.zero_grad()

    def step(self, learning_rate):
        for f in self.filters:
            f.step(learning_rate)
