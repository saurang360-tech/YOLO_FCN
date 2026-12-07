"""Configurable convolution/pooling stack; CPU only, single-image (C,H,W).

The requested detection grid size S is validated, never silently resized.
"""
import numpy as np
from convLayer import ConvLayer
from maxPoolLayer import MaxPoolLayer


class LayerStack:
    def __init__(self, input_shape, architecture, grid_size=None, rng_seed=42):
        self.input_shape = tuple(input_shape)
        self.grid_size = grid_size
        self.layers = []
        rng = np.random.default_rng(rng_seed)
        shape = self.input_shape
        for index, config in enumerate(architecture):
            if config.get('padding', 'valid') not in ('valid', None, 0):
                raise NotImplementedError('Padding support will be added later')
            groups = config['filter_groups']
            conv = ConvLayer(shape[0], groups, config.get('activation', 'relu'), rng)
            shape = conv.output_shape(shape)
            self.layers.append(conv)
            pool_config = config.get('pool')
            if pool_config is not None:
                pool = MaxPoolLayer(pool_config['kernel'], pool_config.get('stride'))
                shape = pool.output_shape(shape)
                self.layers.append(pool)
        self.output_shape = shape
        if grid_size is not None and shape[1:] != (grid_size, grid_size):
            raise ValueError(f'Configured grid_size={grid_size}, but architecture gives '
                             f'{shape[1:]} (valid convolution, no padding).')

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.shape != self.input_shape:
            raise ValueError(f'Expected {self.input_shape}, got {x.shape}')
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def runStack(self, inputImage):
        """Legacy-friendly name; KEEP feature maps unflattened for detection."""
        return self.forward(inputImage)

    def backward(self, output_gradient):
        gradient = np.asarray(output_gradient, dtype=np.float32)
        if gradient.shape != self.output_shape:
            raise ValueError(f'Expected output gradient {self.output_shape}, got {gradient.shape}')
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)
        return gradient

    def zero_grad(self):
        for layer in self.layers:
            if hasattr(layer, 'zero_grad'):
                layer.zero_grad()

    def step(self, learning_rate):
        for layer in self.layers:
            if hasattr(layer, 'step'):
                layer.step(learning_rate)
