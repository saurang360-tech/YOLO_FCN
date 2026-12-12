import numpy as np
import pytest

from array_backend import to_numpy
from trainer import filter_objects, load_checkpoint, make_network, save_checkpoint


class NumpyArrayBackend:
    """Exercise the CUDA matrix layout on machines without an NVIDIA GPU."""

    def __getattr__(self, name):
        return getattr(np, name)


@pytest.mark.parametrize("backend", ["matrix_layout", "cuda"])
def test_device_training_and_checkpoint_parity(backend, monkeypatch, tmp_path):
    if backend == "matrix_layout":
        monkeypatch.setattr(
            "layerStack.array_module",
            lambda device: NumpyArrayBackend() if device == "cuda" else np,
        )
    else:
        cupy = pytest.importorskip("cupy")
        try:
            device_count = cupy.cuda.runtime.getDeviceCount()
        except cupy.cuda.runtime.CUDARuntimeError as exc:
            pytest.skip(f"CUDA driver unavailable: {exc}")
        if not device_count:
            pytest.skip("No CUDA device")

    config = {
        "input_shape": [3, 8, 10],
        "num_classes": 2,
        "grid_size": 5,
        "architecture": [
            {
                "filter_groups": [{"count": 3, "kernel": [3, 2], "stride": [1, 2]}],
                "activation": "leaky_relu",
                "pool": {"kernel": [2, 1], "stride": 1},
            },
            {"filter_groups": [{"count": 7, "kernel": 1}], "activation": "linear"},
        ],
    }
    seed = 42
    cpu = make_network(config, seed)
    accelerated = make_network(config, seed + 1, device="cuda")
    checkpoint = tmp_path / "weights.npz"
    save_checkpoint(checkpoint, cpu, config, {}, 0, seed)
    load_checkpoint(checkpoint, accelerated)

    rng = np.random.default_rng(3)
    image = rng.normal(size=cpu.input_shape).astype(np.float32)
    upstream = rng.normal(size=cpu.output_shape).astype(np.float32)
    np.testing.assert_allclose(to_numpy(accelerated.forward(image)), cpu.forward(image),
                               rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(to_numpy(accelerated.backward(upstream)), cpu.backward(upstream),
                               rtol=2e-5, atol=3e-6)
    for expected, actual in zip(filter_objects(cpu), filter_objects(accelerated), strict=True):
        np.testing.assert_allclose(to_numpy(actual.grad_weights), expected.grad_weights, atol=1e-5)
        np.testing.assert_allclose(to_numpy(actual.grad_bias), expected.grad_bias, atol=1e-5)
    accelerated.zero_grad()
    assert accelerated.backward(upstream, input_gradient=False) is None
    for expected, actual in zip(filter_objects(cpu), filter_objects(accelerated), strict=True):
        np.testing.assert_allclose(to_numpy(actual.grad_weights), expected.grad_weights, atol=1e-5)
        np.testing.assert_allclose(to_numpy(actual.grad_bias), expected.grad_bias, atol=1e-5)
    for model in (cpu, accelerated):
        model.step(0.001)

    save_checkpoint(checkpoint, accelerated, config, {}, 1, seed)
    restored = make_network(config, seed)
    load_checkpoint(checkpoint, restored)
    np.testing.assert_allclose(restored.forward(image), cpu.forward(image), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(to_numpy(accelerated.forward(image, cache=False)),
                               cpu.forward(image), rtol=1e-5, atol=1e-6)
    with pytest.raises(RuntimeError, match="Call forward before backward"):
        accelerated.backward(upstream)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_batched_network_matches_averaged_single_image_gradients(device):
    if device == "cuda":
        cupy = pytest.importorskip("cupy")
        try:
            if not cupy.cuda.runtime.getDeviceCount():
                pytest.skip("No CUDA device")
        except cupy.cuda.runtime.CUDARuntimeError as exc:
            pytest.skip(f"CUDA driver unavailable: {exc}")
    config = {
        "input_shape": [3, 8, 10], "num_classes": 2, "grid_size": 5,
        "architecture": [
            {"filter_groups": [{"count": 3, "kernel": [3, 2], "stride": [1, 2]}],
             "activation": "leaky_relu", "pool": {"kernel": [2, 1], "stride": 1}},
            {"filter_groups": [{"count": 7, "kernel": 1}], "activation": "linear"},
        ],
    }
    individual = make_network(config, 7, device=device)
    batched = make_network(config, 7, device=device)
    rng = np.random.default_rng(9)
    images = rng.normal(size=(3, *individual.input_shape)).astype(np.float32)
    gradients = rng.normal(size=(3, *individual.output_shape)).astype(np.float32)
    individual.zero_grad()
    outputs = []
    for image, gradient in zip(images, gradients, strict=True):
        outputs.append(to_numpy(individual.forward(image)))
        individual.backward(gradient / len(images), input_gradient=False)
    batched.zero_grad()
    np.testing.assert_allclose(to_numpy(batched.forward(images)), outputs, rtol=2e-5, atol=2e-5)
    batched.backward(gradients / len(images), input_gradient=False)
    for expected, actual in zip(filter_objects(individual), filter_objects(batched), strict=True):
        np.testing.assert_allclose(to_numpy(actual.grad_weights), to_numpy(expected.grad_weights), rtol=3e-5, atol=3e-5)
        np.testing.assert_allclose(to_numpy(actual.grad_bias), to_numpy(expected.grad_bias), rtol=3e-5, atol=3e-5)
