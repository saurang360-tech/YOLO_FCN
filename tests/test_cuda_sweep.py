import json

import numpy as np
import pytest

from detectionLoss import DetectionLoss
from experiments.focal_objectness import FocalObjectnessLoss


def sample(empty=False):
    return dict(image=np.zeros((3, 8, 8), np.float32),
                boxes=np.empty((0, 4), np.float32) if empty else
                np.array([[0, 0, 4, 4], [4, 4, 8, 8]], np.float32),
                labels=np.array([], int) if empty else np.array([0, 1]),
                difficult=np.array([], bool) if empty else np.array([False, True]))


@pytest.mark.parametrize('mode,alpha,gamma', [(0, .5, 0), (1, .25, 2),
                                           (1, .5, 2), (1, .5, 0), (2, .5, 0)])
def test_fused_cuda_loss_gradient_matches_reference(mode, alpha, gamma):
    cp = pytest.importorskip('cupy')
    from experiments.cuda_sweep import encode, fused_gradient
    samples = [sample(), sample(True)]
    targets, counts = encode(samples, 2)
    raw = np.random.default_rng(9).normal(size=(2, 7, 2, 2)).astype(np.float32)
    # Check indirect shuffled indexing too.
    order = np.array([1, 0], np.int32)
    ordered = [samples[i] for i in order]
    if mode == 2:
        _, expected = DetectionLoss(num_classes=2).batch(raw, ordered)
        for i, s in enumerate(ordered):
            a, ignore, *_ = DetectionLoss(num_classes=2)._assign(s, 2)
            p, n = a >= 0, (a < 0) & ~ignore
            sigmoid = 1/(1+np.exp(-raw[i, 0]))
            expected[i, 0] = np.where(p, alpha/max(p.sum(), 1)*(sigmoid-1),
                                     np.where(n, (1-alpha)/max(n.sum(), 1)*sigmoid, 0))
    else:
        loss = DetectionLoss(num_classes=2) if mode == 0 else FocalObjectnessLoss(
            alpha=alpha, gamma=gamma, num_classes=2)
        _, expected = loss.batch(raw, ordered)
    grad, error = fused_gradient(cp.asarray(raw), cp.asarray(targets), cp.asarray(counts),
                                 cp.asarray(order), cp.zeros(1, cp.int32), mode, alpha, gamma)
    np.testing.assert_allclose(cp.asnumpy(grad), expected/2, atol=3e-7, rtol=3e-5)
    assert int(error.get()[0]) == 0


def test_graph_replay_matches_eager_updates_and_survives_validation():
    cp = pytest.importorskip('cupy')
    from experiments.cuda_sweep import GraphTrainer, encode
    from layerStack import LayerStack
    architecture = [dict(filter_groups=[dict(count=7, kernel=1)], activation='linear')]
    models = [LayerStack((3, 8, 8), architecture, grid_size=8, device='cuda', rng_seed=2)
              for _ in range(2)]
    images = np.random.default_rng(1).integers(0, 256, (2, 3, 8, 8), dtype=np.uint8)
    samples = [sample(), sample(True)]
    targets, counts = encode(samples, 8)
    trainers = [GraphTrainer(m, images, targets, counts, 2, mode=1, alpha=.5,
                            gamma=2, learning_rate=.001) for m in models]
    before = models[0].layers[0].weights.copy()
    trainers[0].capture()
    np.testing.assert_array_equal(models[0].layers[0].weights.get(), before.get())
    for order in [np.array([1, 0]), np.array([0, 1]), np.array([1, 0])]:
        trainers[0].epoch(order)
        trainers[1].epoch(order, captured=False)
        for t in trainers:
            t.synchronize()
            # Validation clears Python forward caches; graph still owns scratch.
            t.model.forward(cp.ones((2, 3, 8, 8), cp.float32), cache=False)
    cp.cuda.Device().synchronize()
    np.testing.assert_allclose(models[0].layers[0].weights.get(),
                               models[1].layers[0].weights.get(), atol=1e-6)
    np.testing.assert_allclose(models[0].layers[0].biases.get(),
                               models[1].layers[0].biases.get(), atol=1e-6)


def test_fused_nan_check():
    cp = pytest.importorskip('cupy')
    from experiments.cuda_sweep import encode, fused_gradient
    targets, counts = encode([sample()], 2)
    raw = cp.zeros((1, 7, 2, 2), cp.float32)
    raw[0, 0, 0, 0] = cp.nan
    _, error = fused_gradient(raw, cp.asarray(targets), cp.asarray(counts),
                              cp.zeros(1, cp.int32), cp.zeros(1, cp.int32), 1, .5, 2)
    assert int(error.get()[0]) == 1


def test_full_six_layer_graph_matches_original_training_step():
    cp = pytest.importorskip('cupy')
    from experiments.cuda_sweep import GraphTrainer, encode
    from experiments.focal_objectness import FocalObjectnessLoss
    from trainer import make_network
    from pathlib import Path
    config = json.loads((Path(__file__).parents[1]/'model_config_6layer.json').read_text())
    config.pop('augmentation', None)
    images = np.random.default_rng(2).integers(0, 256, (2, 3, 128, 128), dtype=np.uint8)
    samples = [dict(image=image, boxes=np.array([[5, 10, 80, 90]], np.float32),
                    labels=np.array([i]), difficult=np.array([False]))
               for i, image in enumerate(images)]
    targets, counts = encode(samples, 14)
    graph_model, original_model = [make_network(config, 42, device='cuda') for _ in range(2)]
    graph = GraphTrainer(graph_model, images, targets, counts, 2,
                         mode=1, alpha=.5, gamma=2, learning_rate=.001)
    graph.capture()
    loss = FocalObjectnessLoss(alpha=.5, collision='largest')
    for order in [np.array([1, 0]), np.array([0, 1]), np.array([1, 0])]:
        graph.epoch(order)
        graph.synchronize()
        batch = [samples[i] for i in order]
        original_model.zero_grad()
        raw = original_model.forward(cp.asarray(images[order], dtype=cp.float32)/255)
        _, gradient = loss.batch(raw, batch, xp=cp)
        original_model.backward(gradient/2, input_gradient=False)
        original_model.step(.001)
    cp.cuda.Device().synchronize()
    for a, b in zip(graph_model.layers, original_model.layers):
        if hasattr(a, 'weights'):
            np.testing.assert_allclose(a.weights.get(), b.weights.get(), atol=3e-6, rtol=1e-4)
            np.testing.assert_allclose(a.biases.get(), b.biases.get(), atol=3e-6, rtol=1e-4)
