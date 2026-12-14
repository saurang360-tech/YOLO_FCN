"""CUDA pooling must match the CPU learning implementation."""

import numpy as np
import pytest

from maxPoolLayer import MaxPoolLayer


@pytest.fixture(scope='module')
def cupy():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('No CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')
    return cp


@pytest.mark.parametrize('shape,kernel,stride', [
    ((2, 3, 8, 10), (2, 2), (2, 2)),
    ((2, 3, 7, 9), (2, 3), (1, 2)),
    ((1, 6, 4), (1, 3), (1, 1)),
    ((1, 2, 8, 7), (3, 2), (4, 3)),
])
def test_pool_parity(cupy, shape, kernel, stride):
    rng = np.random.default_rng(271)
    x = rng.integers(-3, 4, size=shape).astype(np.float32)  # Includes ties.
    cpu = MaxPoolLayer(kernel, stride)
    gpu = MaxPoolLayer(kernel, stride, xp=cupy)
    expected = cpu.forward(x)
    actual = gpu.forward(cupy.asarray(x))
    np.testing.assert_array_equal(cupy.asnumpy(actual), expected)
    gradient = rng.normal(size=expected.shape).astype(np.float32)
    np.testing.assert_allclose(cupy.asnumpy(gpu.backward(cupy.asarray(gradient))),
                               cpu.backward(gradient), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(cupy.asnumpy(gpu.forward(cupy.asarray(x), cache=False)),
                                  cpu.forward(x, cache=False))
    with pytest.raises(RuntimeError, match='Call forward before backward'):
        gpu.backward(cupy.asarray(gradient))


def test_pool_noncontiguous_input_and_gradient(cupy):
    rng = np.random.default_rng(19)
    x = rng.normal(size=(2, 3, 10, 12)).astype(np.float32)[:, :, ::2, ::2]
    cpu = MaxPoolLayer(2, 1)
    gpu = MaxPoolLayer(2, 1, xp=cupy)
    expected = cpu.forward(x)
    actual = gpu.forward(cupy.asarray(x))
    np.testing.assert_allclose(cupy.asnumpy(actual), expected)
    g = rng.normal(size=(*expected.shape[:-1], expected.shape[-1] * 2)).astype(np.float32)[..., ::2]
    np.testing.assert_allclose(cupy.asnumpy(gpu.backward(cupy.asarray(g))),
                               cpu.backward(g), rtol=1e-6, atol=1e-6)


def test_pool_first_nan_wins_like_numpy(cupy):
    x = np.array([[[1, np.nan, np.nan, 2]]], dtype=np.float32)
    cpu = MaxPoolLayer((1, 3), (1, 1))
    gpu = MaxPoolLayer((1, 3), (1, 1), xp=cupy)
    np.testing.assert_array_equal(cupy.asnumpy(gpu.forward(cupy.asarray(x))), cpu.forward(x))
    np.testing.assert_array_equal(cupy.asnumpy(gpu.backward(cupy.asarray([[[1, 2]]], dtype=cupy.float32))),
                                  cpu.backward(np.array([[[1, 2]]], dtype=np.float32)))
