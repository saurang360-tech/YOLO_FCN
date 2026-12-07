"""CPU-only smoke test. No dataset, optimizer, or detection loss yet."""
import numpy as np
from layerStack import LayerStack

# One spatial prediction grid; 25 channels = 1 objectness + 4 box + 20 classes.
architecture = [
    {'filter_groups': [{'count': 16, 'kernel': 3, 'stride': 1}],
     'activation': 'relu', 'pool': {'kernel': 2, 'stride': 2}},
    {'filter_groups': [{'count': 32, 'kernel': 3, 'stride': 1}],
     'activation': 'relu', 'pool': {'kernel': 2, 'stride': 2}},
    {'filter_groups': [{'count': 64, 'kernel': 3, 'stride': 2}],
     'activation': 'relu', 'pool': None},
    {'filter_groups': [{'count': 25, 'kernel': 1, 'stride': 1}],
     'activation': 'linear', 'pool': None},
]

if __name__ == '__main__':
    net = LayerStack(input_shape=(3, 128, 128), architecture=architecture, grid_size=14)
    print('Output shape:', net.output_shape)  # (25,14,14); channel-first
    # Smaller shape used below for fast smoke training instead of full network.
    tiny_arch = [
        {'filter_groups': [{'count': 4, 'kernel': 3, 'stride': 1}],
         'activation': 'relu', 'pool': {'kernel': 2, 'stride': 2}},
        {'filter_groups': [{'count': 25, 'kernel': 1, 'stride': 1}],
         'activation': 'linear', 'pool': None},
    ]
    tiny = LayerStack((3, 10, 10), tiny_arch, grid_size=4)
    x = np.random.default_rng(1).random((3, 10, 10), dtype=np.float32)
    y = tiny.runStack(x)
    tiny.zero_grad()
    dx = tiny.backward(np.ones_like(y))
    tiny.step(0.001)
    print('Tiny forward:', y.shape, 'backward:', dx.shape)
