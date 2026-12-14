"""Numerical checks for GPU convolutions; no dataset or training run is used."""

import numpy as np
import pytest

from convLayer import ConvLayer
from mixedConvLayer import MixedConvLayer


@pytest.fixture(scope="module")
def cupy_gpu():
    cupy = pytest.importorskip("cupy")
    pytest.importorskip("cudnn")
    try:
        if not cupy.cuda.runtime.getDeviceCount():
            pytest.skip("No CUDA device")
    except cupy.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA driver unavailable: {exc}")
    return cupy


@pytest.mark.parametrize("shape,kernel,stride,padding,activation", [
    ((1, 2, 7, 9), (3, 2), (1, 2), "valid", "linear"),
    ((3, 2, 8, 7), (2, 2), (2, 2), "same", "leaky_relu"),
    ((2, 3, 7, 8), (3, 3), (1, 1), "same", "relu"),
    ((4, 3, 6, 5), (1, 1), (1, 1), "valid", "linear"),
])
def test_cudnn_matches_cpu_forward_and_both_gradients(
        cupy_gpu, shape, kernel, stride, padding, activation):
    rng = np.random.default_rng(93)
    filters = [{"count": 4, "kernel": kernel, "stride": stride}]
    cpu = ConvLayer(shape[1], filters, activation, np.random.default_rng(7), padding=padding)
    gpu = ConvLayer(shape[1], filters, activation, np.random.default_rng(7),
                    xp=cupy_gpu, padding=padding)
    image = rng.normal(size=shape).astype(np.float32)
    upstream = rng.normal(size=cpu.output_shape(shape)).astype(np.float32)

    cpu_output = cpu.forward(image)
    gpu_output = gpu.forward(cupy_gpu.asarray(image))
    np.testing.assert_allclose(cupy_gpu.asnumpy(gpu_output), cpu_output,
                               rtol=2e-5, atol=2e-5)
    cpu_dx = cpu.backward(upstream)
    gpu_dx = gpu.backward(cupy_gpu.asarray(upstream))
    np.testing.assert_allclose(cupy_gpu.asnumpy(gpu_dx), cpu_dx,
                               rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cupy_gpu.asnumpy(gpu.grad_weights), cpu.grad_weights,
                               rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cupy_gpu.asnumpy(gpu.grad_biases), cpu.grad_biases,
                               rtol=1e-5, atol=1e-5)

    # Repeated single-image backward calls must accumulate filter gradients.
    cpu.zero_grad()
    gpu.zero_grad()
    for item, gradient in zip(image, upstream, strict=True):
        cpu.forward(item)
        gpu.forward(cupy_gpu.asarray(item))
        assert cpu.backward(gradient, input_gradient=False) is None
        assert gpu.backward(cupy_gpu.asarray(gradient), input_gradient=False) is None
    np.testing.assert_allclose(cupy_gpu.asnumpy(gpu.grad_weights), cpu.grad_weights,
                               rtol=1e-4, atol=1e-4)

    gpu.forward(cupy_gpu.asarray(image), cache=False)
    with pytest.raises(RuntimeError, match="Call forward before backward"):
        gpu.backward(cupy_gpu.asarray(upstream))


def test_mixed_kernel_gpu_matches_cpu(cupy_gpu):
    groups = [{"count": 2, "kernel": 2}, {"count": 3, "kernel": 3}]
    cpu = MixedConvLayer(2, groups, "relu", np.random.default_rng(11))
    gpu = MixedConvLayer(2, groups, "relu", np.random.default_rng(11), xp=cupy_gpu)
    rng = np.random.default_rng(12)
    image = rng.normal(size=(2, 2, 7, 7)).astype(np.float32)
    gradient = rng.normal(size=cpu.output_shape(image.shape)).astype(np.float32)
    np.testing.assert_allclose(cupy_gpu.asnumpy(gpu.forward(cupy_gpu.asarray(image))),
                               cpu.forward(image), rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(cupy_gpu.asnumpy(gpu.backward(cupy_gpu.asarray(gradient))),
                               cpu.backward(gradient), rtol=1e-4, atol=1e-4)
    for cpu_filter, gpu_filter in zip(cpu.filters, gpu.filters, strict=True):
        np.testing.assert_allclose(cupy_gpu.asnumpy(gpu_filter.grad_weights),
                                   cpu_filter.grad_weights, rtol=1e-4, atol=1e-4)


def test_even_kernel_large_channel_gradient_regression(cupy_gpu):
    groups = [{'count': 32, 'kernel': 2}]
    cpu = ConvLayer(96, groups, 'relu', np.random.default_rng(8), padding='same')
    gpu = ConvLayer(96, groups, 'relu', np.random.default_rng(8), padding='same', xp=cupy_gpu)
    rng = np.random.default_rng(7)
    image = rng.normal(size=(96, 28, 28)).astype(np.float32)
    expected = cpu.forward(image)
    np.testing.assert_allclose(cupy_gpu.asnumpy(gpu.forward(image)), expected, atol=3e-6, rtol=3e-5)
    gradient = rng.normal(0, 1e-5, size=expected.shape).astype(np.float32)
    np.testing.assert_allclose(cupy_gpu.asnumpy(gpu.backward(gradient)), cpu.backward(gradient),
                               atol=1e-9, rtol=1e-3)
    np.testing.assert_allclose(cupy_gpu.asnumpy(gpu.grad_weights), cpu.grad_weights,
                               atol=1e-8, rtol=1e-3)
    assert gpu.last_padding == ((0, 0), (0, 0))  # Padding was materialized.


def test_eight_layer_chain_gradient_parity(cupy_gpu):
    import json
    from pathlib import Path
    from trainer import make_network, filter_objects

    config = json.loads((Path(__file__).parents[1] / 'model_config_8layer_224.json').read_text())
    # Same branches/channels and pooling chain; smaller spatial extent keeps
    # the regression fast. Full 224x224 parity is also benchmarked before runs.
    config.update(input_shape=[3, 32, 32], grid_size=4)
    cpu = make_network(config, 42)
    gpu = make_network(config, 42, device='cuda')
    rng = np.random.default_rng(14)
    image = rng.normal(size=config['input_shape']).astype(np.float32)
    expected = cpu.forward(image)
    np.testing.assert_allclose(cupy_gpu.asnumpy(gpu.forward(image)), expected, atol=3e-5, rtol=1e-4)
    gradient = rng.normal(0, 1e-5, size=expected.shape).astype(np.float32)
    cpu.backward(gradient, input_gradient=False)
    gpu.backward(gradient, input_gradient=False)
    for a, b in zip(filter_objects(cpu), filter_objects(gpu), strict=True):
        np.testing.assert_allclose(cupy_gpu.asnumpy(b.grad_weights), a.grad_weights,
                                   atol=1e-7, rtol=1e-3)
