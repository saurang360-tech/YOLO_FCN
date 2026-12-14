"""Configurable CPU or CUDA convolution/pooling stack for CHW or NCHW images.

The requested detection grid size S is validated, never silently resized.
"""
import numpy as np
from array_backend import array_module
from convLayer import ConvLayer
from maxPoolLayer import MaxPoolLayer
from mixedConvLayer import MixedConvLayer


class LayerStack:
    def __init__(self, input_shape, architecture, grid_size=None, rng_seed=42, *, device="cpu"):
        self.xp = array_module(device)
        self.input_shape = tuple(input_shape)
        self.grid_size = grid_size
        self.layers = []
        rng = np.random.default_rng(rng_seed)
        shape = self.input_shape
        for config in architecture:
            padding = config.get('padding', 'valid')
            if padding in (None, 0):
                padding = 'valid'
            groups = config['filter_groups']
            kernels = {(tuple(ConvLayer._pair(group['kernel'])),
                        tuple(ConvLayer._pair(group.get('stride', 1)))) for group in groups}
            layer_type = MixedConvLayer if len(kernels) > 1 else ConvLayer
            conv = layer_type(shape[0], groups, config.get('activation', 'relu'), rng,
                              xp=self.xp, padding=padding)
            shape = conv.output_shape(shape)
            self.layers.append(conv)
            pool_config = config.get('pool')
            if pool_config is not None:
                pool = MaxPoolLayer(pool_config['kernel'], pool_config.get('stride'), xp=self.xp)
                shape = pool.output_shape(shape)
                self.layers.append(pool)
        self.output_shape = shape
        if grid_size is not None and shape[1:] != (grid_size, grid_size):
            raise ValueError(f'Configured grid_size={grid_size}, but architecture gives '
                             f'{shape[1:]}.')

    def forward(self, x, *, cache=True):
        x = self.xp.asarray(x, dtype=np.float32)
        if x.shape != self.input_shape and (x.ndim != 4 or x.shape[1:] != self.input_shape):
            raise ValueError(f'Expected {self.input_shape} or (N,{self.input_shape}), got {x.shape}')
        for layer in self.layers:
            x = layer.forward(x, cache=cache)
        return x

    def runStack(self, inputImage):
        """Legacy-friendly name; KEEP feature maps unflattened for detection."""
        return self.forward(inputImage)

    def backward(self, output_gradient, *, input_gradient=True):
        gradient = self.xp.asarray(output_gradient, dtype=np.float32)
        if gradient.shape != self.output_shape and (gradient.ndim != 4 or gradient.shape[1:] != self.output_shape):
            raise ValueError(f'Expected output gradient {self.output_shape} or batched, got {gradient.shape}')
        for index in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[index]
            if index == 0 and not input_gradient:
                return layer.backward(gradient, input_gradient=False)
            gradient = layer.backward(gradient)
        return gradient

    def zero_grad(self):
        for layer in self.layers:
            if hasattr(layer, 'zero_grad'):
                layer.zero_grad()

    def step(self, learning_rate, weight_decay=0.0):
        for layer in self.layers:
            if hasattr(layer, 'step'):
                layer.step(learning_rate, weight_decay)
