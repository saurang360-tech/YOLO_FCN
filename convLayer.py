"""Vectorized valid convolution on CPU or CUDA.

Each feature map owns a Filter.
Input/output tensors are unbatched (C,H,W) float32.
"""
import numpy as np
from filter import Filter
import activation


class ConvLayer:
    def __init__(self, input_depth, filter_groups, activation_name='relu', rng=None, *, xp=np):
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
        self.xp = xp
        self.filters = [Filter(input_depth, self.kh, self.kw, rng=rng, xp=xp)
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
        xp = self.xp
        x = xp.asarray(x, dtype=np.float32)
        if x.ndim != 3:
            raise ValueError('Expected a single (C,H,W) image')
        self.output_shape(x.shape)
        # (C,OH,OW,KH,KW), as a strided view; no im2col memory copy.
        patches = xp.lib.stride_tricks.sliding_window_view(x, (self.kh, self.kw), axis=(1, 2))
        patches = patches[:, ::self.sh, ::self.sw]
        weights = xp.stack([f.weights for f in self.filters])
        biases = xp.stack([xp.asarray(f.bias, dtype=np.float32) for f in self.filters])
        if xp is np:
            z = np.einsum('cijab,fcab->fij', patches, weights, optimize=True)
        else:
            # Pack spatial windows as rows for one CUDA matrix multiplication.
            _, oh, ow, _, _ = patches.shape
            patches = patches.transpose(1, 2, 0, 3, 4).reshape(oh * ow, -1)
            z = (weights.reshape(self.out_channels, -1) @ patches.T).reshape(-1, oh, ow)
        z = (z+biases[:,None,None]).astype(np.float32, copy=False)
        self.last_input, self.last_z, self.last_patches = x, z, patches
        return activation.forward(z, self.activation_name, xp=xp)

    def backward(self, output_gradient):
        if self.last_input is None:
            raise RuntimeError('Call forward before backward')
        xp = self.xp
        gradient = xp.asarray(output_gradient, dtype=np.float32)
        delta = activation.backward(self.last_z, gradient, self.activation_name, xp=xp)
        if delta.shape != self.last_z.shape:
            raise ValueError('Output gradient shape mismatch')
        db = delta.sum(axis=(1,2))
        weights = xp.stack([f.weights for f in self.filters])
        dx = xp.zeros_like(self.last_input)
        if xp is np:
            dw = np.einsum('fij,cijab->fcab', delta, self.last_patches, optimize=True)
        else:
            delta_flat = delta.reshape(self.out_channels, -1)
            dw = (delta_flat @ self.last_patches).reshape(weights.shape)
            # Compute gradients for all window offsets in one CUDA GEMM.
            patch_gradient = (weights.reshape(self.out_channels, -1).T @ delta_flat).reshape(
                self.last_input.shape[0], self.kh, self.kw, *delta.shape[1:]
            )
        # Each kernel offset contributes to the overlapped regions of the input.
        for a in range(self.kh):
            for b in range(self.kw):
                if xp is np:
                    contribution = np.einsum('fij,fc->cij', delta, weights[:, :, a, b], optimize=True)
                else:
                    contribution = patch_gradient[:, a, b]
                dx[:, a:a+self.sh*delta.shape[1]:self.sh,
                   b:b+self.sw*delta.shape[2]:self.sw] += contribution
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
