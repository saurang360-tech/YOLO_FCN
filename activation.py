"""Activation registry shared by NumPy and CuPy layers."""

import numpy as np


_activations = {}
_cuda_kernels = {}


def _cuda_kernel(name, operation):
    """Create CUDA-only fused pointwise kernels without requiring CuPy on CPU."""
    if name not in _cuda_kernels:
        import cupy as cp

        _cuda_kernels[name] = cp.ElementwiseKernel(
            'float32 z, float32 gradient', 'float32 result', operation, name)
    return _cuda_kernels[name]


def register(name, forward, backward):
    """Register callables with signatures (z, xp) and (z, gradient, xp)."""
    name = name.lower()
    if name in _activations:
        raise ValueError(f'Activation already registered: {name}')
    _activations[name] = (forward, backward)


def resolve(name):
    try:
        return _activations[name.lower()]
    except KeyError:
        raise ValueError(f'Unsupported activation: {name}') from None


def forward(z, name, *, xp=np):
    return resolve(name)[0](z, xp)


def backward(z, output_gradient, name, *, xp=np):
    return resolve(name)[1](z, output_gradient, xp)


def _linear(z, xp):
    return z


def _linear_gradient(z, gradient, xp):
    return gradient


def _relu(z, xp):
    return xp.maximum(z, 0)


def _relu_gradient(z, gradient, xp):
    if xp.__name__ == 'cupy':
        return _cuda_kernel('relu_backward',
                            'result = z > 0.0f ? gradient : 0.0f;')(z, gradient)
    return gradient * (z > 0)


def _leaky_relu(z, xp):
    if xp.__name__ == 'cupy':
        return _cuda_kernel('leaky_relu_forward',
                            'result = z > 0.0f ? z : 0.01f * z;')(z, z)
    return xp.where(z > 0, z, np.float32(0.01) * z)


def _leaky_relu_gradient(z, gradient, xp):
    if xp.__name__ == 'cupy':
        return _cuda_kernel('leaky_relu_backward',
                            'result = gradient * (z > 0.0f ? 1.0f : 0.01f);')(z, gradient)
    return gradient * xp.where(z > 0, np.float32(1), np.float32(0.01))


for name in ('linear', 'identity', 'none'):
    register(name, _linear, _linear_gradient)
register('relu', _relu, _relu_gradient)
register('leaky_relu', _leaky_relu, _leaky_relu_gradient)
