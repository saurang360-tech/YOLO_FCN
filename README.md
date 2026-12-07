# CNN CPU starter (NumPy only)

This is a clean, functional starting implementation **based on** the previously discussed Filter/LayerStack design. The exact source of the older CNN repository was unavailable; this package does not claim to be an exact patch of those older files.

## Included
- `filter.py`: Filter parameters, gradients, SGD step.
- `activation.py`: ReLU, LeakyReLU, linear forward/backward functions.
- `convLayer.py`: valid CPU convolution, filter banks, stride, backward.
- `maxPoolLayer.py`: max pooling, argmax caching, backward.
- `layerStack.py`: configurable stack, shape checks, explicit `grid_size=S`, unflattened output. Includes legacy-friendly `runStack`.
- `example.py`: test configurations; prints a 14x14 detection output for an example 128x128 RGB architecture, and executes a tiny forward/backward update.
- `tests/test_core.py`: gradient and shape tests.

Run with Python 3 and NumPy:

```bash
python example.py
python -m pytest -q
```

Optional dependency for running tests: `pytest`. No CUDA, PyTorch, TensorFlow or CuPy.

## Not implemented yet
VOC2012 dataset loader, grid target encoder, detection loss and its gradients, optimizer beyond basic SGD, data augmentation, checkpointing, inference decoder and NMS. This is **not** yet a complete trainable object detector.

Inputs and outputs use `(C,H,W)` for one image. The final 25 channels mean one objectness logit, 4 box predictions, and 20 VOC class logits at each spatial location. `S` must match architecture output height/width, without implicit resizing. `filter_groups` supports multiple entries but deliberately raises `NotImplementedError` if groups have distinct kernel dimensions or strides. Padding other than `valid` is rejected. Training an extensive dataset using this naive Python loop implementation will be extremely slow; vectorization is needed before a serious run.

## CUDA migration
`activation.py`, `filter.py`, `convLayer.py`, `maxPoolLayer.py` perform array arithmetic and would require GPU-array equivalents or a shared array backend. The greatest effort is `convLayer.py` and `maxPoolLayer.py`, whose nested Python loops must be replaced with GPU kernels or GPU vectorized operations for performance. `layerStack.py` mostly orchestrates layers and can remain essentially unchanged, provided its array creation and conversion become backend-aware. Future dataset/XML parsing, loss configuration, and target assignment remain CPU-friendly (although loss computation can be accelerated).
