"""CPU-only valid cross-correlation layer, with trainable backward pass.

Legacy idea retained: each output feature map is produced by an independent
Filter object. A filter always spans all input channels.
"""
import numpy as np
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
            raise NotImplementedError(
                'Mixed kernel sizes or strides inside one ConvLayer are reserved for '
                'the future padding/feature-map alignment module.')
        (self.kh, self.kw), (self.sh, self.sw) = next(iter(shapes))
        if min(self.kh, self.kw, self.sh, self.sw) <= 0:
            raise ValueError('Kernel dimensions and strides must be positive')
        self.filters = [Filter(input_depth, self.kh, self.kw, rng=rng)
                        for group in filter_groups for _ in range(group['count'])]
        self.activation_name = activation_name
        self.last_input = None
        self.last_z = None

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
            raise ValueError(f'Kernel {(self.kh,self.kw)} larger than input {(h,w)}')
        return (self.out_channels, (h-self.kh)//self.sh + 1,
                (w-self.kw)//self.sw + 1)

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 3:
            raise ValueError('Expected a single image tensor (C,H,W), not a batch')
        c, oh, ow = self.output_shape(x.shape)
        z = np.empty((c, oh, ow), dtype=np.float32)
        for f_idx, filt in enumerate(self.filters):
            for i in range(oh):
                for j in range(ow):
                    patch = x[:, i*self.sh:i*self.sh+self.kh, j*self.sw:j*self.sw+self.kw]
                    z[f_idx, i, j] = np.sum(patch * filt.weights) + filt.bias
        self.last_input, self.last_z = x, z
        return activation.forward(z, self.activation_name)

    def backward(self, output_gradient):
        if self.last_input is None:
            raise RuntimeError('Call forward before backward')
        delta = activation.backward(self.last_z, np.asarray(output_gradient, dtype=np.float32), self.activation_name)
        if delta.shape != self.last_z.shape:
            raise ValueError('Output gradient shape mismatch')
        x = self.last_input
        dx = np.zeros_like(x)
        _, oh, ow = delta.shape
        for f_idx, filt in enumerate(self.filters):
            for i in range(oh):
                for j in range(ow):
                    sl = (slice(None), slice(i*self.sh, i*self.sh+self.kh),
                          slice(j*self.sw, j*self.sw+self.kw))
                    d = delta[f_idx, i, j]
                    filt.grad_weights += d * x[sl]
                    filt.grad_bias += d
                    dx[sl] += d * filt.weights
        return dx

    def zero_grad(self):
        for filt in self.filters:
            filt.zero_grad()

    def step(self, learning_rate):
        for filt in self.filters:
            filt.step(learning_rate)
