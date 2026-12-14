# GPU convolution replacement

This branch changes only the CUDA convolution path. The NumPy CPU path and
training algorithm remain unchanged. NVIDIA cuDNN handles convolution forward,
weight gradients, and input gradients; the existing code still handles bias,
activation, pooling, loss, and updates.

Validation on an RTX 2070 SUPER with CUDA 12 and cuDNN 9.29:

- All 47 tests passed, including CPU/CUDA numerical parity, rectangular and
  mixed kernels, `valid` and asymmetric `same` padding, stride 1/2, single and
  batched inputs, gradient accumulation, and checkpoint round trips.
- A synthetic batch-32 forward/backward pass of the full six-layer network
  measured **24.85 ms with the prior GPU code** and **14.08 ms with cuDNN**
  (median of seven warmed, synchronized runs): **1.76× faster model compute**.
- Per-convolution synthetic benchmarks measured about **1.8–3.4× faster**
  forward/backward passes on the tested shapes.
- Full-network output maximum absolute difference was `1.03e-5`; weight
  gradient differences were at float32 reduction scale (largest `0.0046`
  against a gradient magnitude of `1125.5`).
- `trainer.py --device cuda --config model_config_6layer.json --dry-run`
  passed. No dataset training run was started for this branch.

These numbers measure model compute, not dataset loading, augmentation,
checkpointing, validation, or total epoch time. The first call builds cuDNN
plans and takes longer; later calls reuse cached plans. Full-run speed still
needs measurement after this branch is reviewed and merged.

The new CUDA dependency set is in `requirements-cuda.txt`. This branch has not
been merged into `main`.
