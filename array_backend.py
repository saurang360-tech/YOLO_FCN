"""Select the network's array library and transfer results at CPU boundaries."""

import numpy as np


def array_module(device):
    if device == "cpu":
        return np
    if device != "cuda":
        raise ValueError(f"Unsupported device: {device!r}")
    try:
        import cupy
    except (ImportError, OSError) as exc:
        raise ValueError(
            "CUDA requires CuPy. Install the CuPy wheel for your CUDA version."
        ) from exc
    try:
        if cupy.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError("no CUDA device found")
        # Exercise a CUDA kernel before loading data or creating a training run.
        (cupy.zeros(1, dtype=cupy.float32) + 1).item()
    except Exception as exc:
        raise ValueError(f"CUDA initialization failed: {exc}") from exc
    return cupy


def to_numpy(array):
    """Download a CuPy array or view an existing CPU value as a NumPy array."""
    if hasattr(array, "__cuda_array_interface__"):
        import cupy
        return cupy.asnumpy(array)
    return np.asarray(array)
