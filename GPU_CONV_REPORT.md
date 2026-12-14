# AI-developed GPU acceleration

This implementation changes only CUDA performance code. The NumPy CPU path, architecture,
training algorithm, loss, and hyperparameters remain unchanged. The CUDA backend
is entirely AI-developed and can be evaluated through parity tests and measured
speed without requiring the project owner to understand the kernel internals.
NVIDIA cuDNN handles convolution forward, weight gradients, and input gradients.
CUDA kernels handle pooling forward and backward; pointwise activation gradients
use fused kernels.

Validation on an RTX 2070 SUPER with CUDA 12 and cuDNN 9.29:

- All 53 tests passed, including CPU/CUDA numerical parity, rectangular and
  mixed kernels, `valid` and asymmetric `same` padding, stride 1/2, single and
  batched inputs, gradient accumulation, and checkpoint round trips.
- A synthetic batch-32 forward/backward pass of the full six-layer network
  measured **24.85 ms with the prior GPU code** and **14.08 ms with cuDNN**
  (median of seven warmed, synchronized runs): **1.76× faster model compute**.
- Per-convolution synthetic benchmarks measured about **1.8–3.4× faster**
  forward/backward passes on the tested shapes.
- The two pooling layers' combined forward/backward time fell from about
  **6.1 ms to 1.0 ms** on a synthetic batch of 32. Tests cover noncontiguous
  arrays, overlapping windows, ties, NaNs, and cache-free inference.
- A same-process synthetic six-layer benchmark using the same network, inputs,
  and GPU measured **12.75 ms with the prior pooling path** and **7.79 ms with
  the CUDA pooling kernels** (median of 11 warmed, synchronized runs, including
  forward, backward, and gradient reset): **1.64× faster model compute** beyond
  the cuDNN convolution improvement. This comparison includes the fused CUDA
  activation gradients on both sides.
- Full-network output maximum absolute difference was `1.03e-5`; weight
  gradient differences were at float32 reduction scale (largest `0.0046`
  against a gradient magnitude of `1125.5`).
- `trainer.py --device cuda --config model_config_6layer.json --dry-run`
  passed. Development testing used synthetic tensors, without dataset training.

These numbers measure model compute, not dataset loading, augmentation,
checkpointing, validation, or total epoch time. The first call builds cuDNN
plans and compiles kernels; later calls reuse them. A fresh 1700-epoch dataset
run is now running; its initial timings are still warming up.

The new CUDA dependency set is in `requirements-cuda.txt`. The tested GPU
acceleration changes have been merged into `main`.

CPU preservation was verified by comparing the parsed source against `main`
after excluding CUDA-only dispatch and helpers: the original convolution,
pooling, and activation statements match exactly. A CPU forward, backward,
and weight update also passed with imports of all GPU modules blocked.
