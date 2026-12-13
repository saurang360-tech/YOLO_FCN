import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import activation
from filter import Filter
from convLayer import ConvLayer
from maxPoolLayer import MaxPoolLayer
from layerStack import LayerStack


def test_filter():
    f = Filter(3, 2, 4, np.random.default_rng(0))
    assert f.weights.shape == (3,2,4)
    f.grad_weights.fill(1)
    old = f.weights.copy()
    f.step(.1)
    np.testing.assert_allclose(f.weights, old-.1, atol=1e-7)


def test_conv_forward_and_gradient_check():
    rng = np.random.default_rng(4)
    layer = ConvLayer(2, [{'count': 1, 'kernel': 2, 'stride': 1}], 'linear', rng)
    x = rng.normal(size=(2,4,4)).astype(np.float32)
    out = layer.forward(x)
    assert out.shape == (1,3,3)
    upstream = rng.normal(size=out.shape).astype(np.float32)
    layer.zero_grad()
    dx = layer.backward(upstream)
    analytic = layer.filters[0].grad_weights.copy()
    eps = 1e-3
    # Finite-difference check for each kernel weight
    for idx in np.ndindex(analytic.shape):
        w = layer.filters[0].weights
        original = w[idx]
        w[idx] = original+eps
        plus = np.sum(layer.forward(x)*upstream)
        w[idx] = original-eps
        minus = np.sum(layer.forward(x)*upstream)
        w[idx] = original
        numerical = (plus-minus)/(2*eps)
        assert np.isclose(analytic[idx], numerical, atol=3e-3, rtol=3e-3)
    assert dx.shape == x.shape


def test_convolution_can_switch_to_registered_activation():
    activation.register("test_double", lambda z, xp: 2 * z,
                        lambda z, grad, xp: 2 * grad)
    layer = ConvLayer(1, [{"count": 1, "kernel": 1}], "linear")
    layer.filters[0].weights.fill(1)
    image = np.ones((1, 2, 2), dtype=np.float32)
    layer.activation_name = "test_double"
    np.testing.assert_array_equal(layer.forward(image), 2 * image)
    np.testing.assert_array_equal(layer.backward(image), 2 * image)


def test_pool_backward():
    x = np.array([[[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,16]]], dtype=np.float32)
    pool = MaxPoolLayer(2,2)
    np.testing.assert_array_equal(pool.forward(x), [[[6,8],[14,16]]])
    dx = pool.backward(np.ones((1,2,2),dtype=np.float32))
    assert np.sum(dx) == 4
    assert dx[0,1,1] == dx[0,1,3] == dx[0,3,1] == dx[0,3,3] == 1


def test_pool_accumulates_overlapping_windows_and_uses_first_maximum():
    pool = MaxPoolLayer(kernel_size=(1, 3), stride=(1, 1))
    x = np.array([[[0, 4, 4, 1, 0]]], dtype=np.float32)
    np.testing.assert_array_equal(pool.forward(x), [[[4, 4, 4]]])
    np.testing.assert_array_equal(pool.backward([[[1, 2, 8]]]), [[[0, 3, 8, 0, 0]]])


def test_mixed_filter_group_rejected():
    with pytest.raises(NotImplementedError):
        ConvLayer(3,[{'count':2,'kernel':2}, {'count':4,'kernel':3}])


def test_grid_size_is_explicit_and_validated():
    arch=[{'filter_groups':[{'count':25,'kernel':3,'stride':1}], 'activation':'linear', 'pool':None}]
    with pytest.raises(ValueError, match='grid_size'):
        LayerStack((3,8,8),arch,grid_size=8)
    net=LayerStack((3,8,8),arch,grid_size=6)
    assert net.output_shape==(25,6,6)


def test_same_padding_preserves_shape_and_gradient():
    rng = np.random.default_rng(12)
    layer = ConvLayer(1, [{'count': 1, 'kernel': 3}], 'linear', rng, padding='same')
    x = rng.normal(size=(1, 4, 4)).astype(np.float32)
    upstream = rng.normal(size=(1, 4, 4)).astype(np.float32)
    assert layer.output_shape(x.shape) == (1, 4, 4)
    assert layer.forward(x).shape == upstream.shape
    dx = layer.backward(upstream)
    eps = 1e-3
    for idx in ((0, 0, 0), (0, 2, 2), (0, 3, 3)):
        plus, minus = x.copy(), x.copy()
        plus[idx] += eps
        minus[idx] -= eps
        numerical = ((layer.forward(plus) * upstream).sum() -
                     (layer.forward(minus) * upstream).sum()) / (2 * eps)
        assert np.isclose(dx[idx], numerical, atol=3e-3, rtol=3e-3)


def test_unknown_padding_rejected():
    arch=[{'filter_groups':[{'count':1,'kernel':3}], 'padding':'full'}]
    with pytest.raises(ValueError, match='padding'):
        LayerStack((3,8,8),arch)


def test_parallel_2x2_and_3x3_filters_backward():
    arch = [{'filter_groups': [{'count': 2, 'kernel': 2},
                              {'count': 3, 'kernel': 3}],
             'padding': 'same', 'activation': 'linear'}]
    net = LayerStack((1, 4, 4), arch, grid_size=4)
    x = np.random.default_rng(2).normal(size=(1, 4, 4)).astype(np.float32)
    upstream = np.random.default_rng(3).normal(size=net.output_shape).astype(np.float32)
    assert net.forward(x).shape == (5, 4, 4)
    dx = net.backward(upstream)
    assert dx.shape == x.shape
    eps = 1e-3
    for idx in ((0, 0, 0), (0, 2, 2)):
        plus, minus = x.copy(), x.copy()
        plus[idx] += eps
        minus[idx] -= eps
        numerical = ((net.forward(plus) * upstream).sum() -
                     (net.forward(minus) * upstream).sum()) / (2 * eps)
        assert np.isclose(dx[idx], numerical, atol=3e-3, rtol=3e-3)
