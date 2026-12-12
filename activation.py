"""Stateless activation functions for NumPy and CuPy arrays."""
import numpy as np


def forward(z, name, *, xp=np):
    name = name.lower()
    if name == 'relu':
        return xp.maximum(z, 0)
    if name == 'leaky_relu':
        return xp.where(z > 0, z, 0.01 * z)
    if name in ('linear', 'identity', 'none'):
        return z
    raise ValueError(f'Unsupported activation: {name}')


def backward(z, output_gradient, name, *, xp=np):
    """Return dL/dz given dL/da (z is the cached pre-activation tensor)."""
    name = name.lower()
    if name == 'relu':
        return output_gradient * (z > 0)
    if name == 'leaky_relu':
        return output_gradient * xp.where(z > 0, 1.0, 0.01)
    if name in ('linear', 'identity', 'none'):
        return output_gradient
    raise ValueError(f'Unsupported activation: {name}')
