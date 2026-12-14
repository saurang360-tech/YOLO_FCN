"""Parallel convolution branches with different kernel sizes and a shared output grid."""
import numpy as np

from convLayer import ConvLayer


class MixedConvLayer:
    def __init__(self, input_depth, filter_groups, activation_name='relu', rng=None, *, xp=np, padding='same'):
        groups = {}
        for group in filter_groups:
            kernel = tuple(ConvLayer._pair(group['kernel']))
            stride = tuple(ConvLayer._pair(group.get('stride', 1)))
            groups.setdefault((kernel, stride), []).append(group)
        self.branches = [
            ConvLayer(input_depth, branch_groups, activation_name, rng, xp=xp, padding=padding)
            for branch_groups in groups.values()
        ]
        self.xp = xp
        self.filters = [f for branch in self.branches for f in branch.filters]
        self.output_channels = [branch.out_channels for branch in self.branches]

    def output_shape(self, input_shape):
        shapes = [branch.output_shape(input_shape) for branch in self.branches]
        if len({shape[-2:] for shape in shapes}) != 1:
            raise ValueError('Mixed convolution branches must produce the same spatial size')
        if len(input_shape) == 4:
            return (input_shape[0], sum(shape[1] for shape in shapes), *shapes[0][-2:])
        return (sum(shape[0] for shape in shapes), *shapes[0][-2:])

    def forward(self, x, *, cache=True):
        self.output_shape(x.shape)
        outputs = [branch.forward(x, cache=cache) for branch in self.branches]
        axis = 1 if outputs[0].ndim == 4 else 0
        return self.xp.concatenate(outputs, axis=axis)

    def backward(self, output_gradient, *, input_gradient=True):
        axis = 1 if output_gradient.ndim == 4 else 0
        boundaries = np.cumsum(self.output_channels)[:-1]
        parts = self.xp.split(output_gradient, boundaries, axis=axis)
        gradients = [branch.backward(part, input_gradient=input_gradient)
                     for branch, part in zip(self.branches, parts, strict=True)]
        if not input_gradient:
            return None
        return sum(gradients)

    def zero_grad(self):
        for branch in self.branches:
            branch.zero_grad()

    def step(self, learning_rate, weight_decay=0.0):
        for branch in self.branches:
            branch.step(learning_rate, weight_decay)
