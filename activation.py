"""Activation registry shared by NumPy and CuPy layers."""

import numpy as np


_activations = {}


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
    return gradient * (z > 0)


def _leaky_relu(z, xp):
    return xp.where(z > 0, z, np.float32(0.01) * z)


def _leaky_relu_gradient(z, gradient, xp):
    return gradient * xp.where(z > 0, np.float32(1), np.float32(0.01))


for name in ('linear', 'identity', 'none'):
    register(name, _linear, _linear_gradient)
register('relu', _relu, _relu_gradient)
register('leaky_relu', _leaky_relu, _leaky_relu_gradient)
