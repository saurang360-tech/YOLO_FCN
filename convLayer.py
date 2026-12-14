"""Vectorized valid convolution on CPU or CUDA for CHW or NCHW inputs."""
import numpy as np
from filter import Filter
import activation


class ConvLayer:
    def __init__(self, input_depth, filter_groups, activation_name='relu', rng=None, *, xp=np, padding='valid'):
        if not filter_groups:
            raise ValueError('At least one filter group is required')
        shapes = set()
        for group in filter_groups:
            if int(group['count']) <= 0:
                raise ValueError('Filter count must be positive')
            shapes.add((self._pair(group['kernel']), self._pair(group.get('stride', 1))))
        if len(shapes) != 1:
            raise NotImplementedError('Mixed kernel sizes or strides require future feature-map alignment')
        (self.kh, self.kw), (self.sh, self.sw) = next(iter(shapes))
        if min(self.kh, self.kw, self.sh, self.sw) <= 0:
            raise ValueError('Kernel dimensions and strides must be positive')
        if padding not in ('valid', 'same'):
            raise ValueError('padding must be valid or same')
        self.padding = padding
        self.xp = xp
        self.filters = [Filter(input_depth, self.kh, self.kw, rng=rng, xp=xp)
                        for group in filter_groups for _ in range(group['count'])]
        self.weights = xp.stack([f.weights for f in self.filters])
        self.biases = xp.zeros(self.out_channels, dtype=np.float32)
        self.grad_weights = xp.zeros_like(self.weights)
        self.grad_biases = xp.zeros_like(self.biases)
        for index, kernel in enumerate(self.filters):
            kernel.bind(self.weights[index], self.biases[index:index + 1],
                        self.grad_weights[index], self.grad_biases[index:index + 1])
        self.activation_name = activation_name
        self.last_input = None
        self.last_z = None
        self.last_patches = None
        self.single_input = False
        self.last_crop = None

    @staticmethod
    def _pair(value):
        if isinstance(value, int):
            return value, value
        if len(value) != 2:
            raise ValueError('kernel/stride must be int or a pair')
        return int(value[0]), int(value[1])

    @property
    def activation_name(self):
        return self._activation_name

    @activation_name.setter
    def activation_name(self, name):
        self._activate, self._activation_gradient = activation.resolve(name)
        self._activation_name = name

    @property
    def out_channels(self):
        return len(self.filters)

    def output_shape(self, input_shape):
        if len(input_shape) == 4:
            return (input_shape[0], *self.output_shape(input_shape[1:]))
        c, h, w = input_shape
        if c != self.filters[0].weights.shape[0]:
            raise ValueError('Input depth mismatch')
        if self.padding == 'same':
            return self.out_channels, (h + self.sh - 1)//self.sh, (w + self.sw - 1)//self.sw
        if h < self.kh or w < self.kw:
            raise ValueError(f'Kernel {(self.kh, self.kw)} larger than input {(h, w)}')
        return self.out_channels, (h-self.kh)//self.sh+1, (w-self.kw)//self.sw+1

    def forward(self, x, *, cache=True):
        xp = self.xp
        x = xp.asarray(x, dtype=np.float32)
        if x.ndim not in (3, 4):
            raise ValueError('Expected (C,H,W) or (N,C,H,W) images')
        single = x.ndim == 3
        if single:
            x = x[None]
        output_shape = self.output_shape(x.shape)
        if xp.__name__ == 'cupy':
            from gpu_convolution import forward

            if self.padding == 'same':
                ph = max((output_shape[2] - 1) * self.sh + self.kh - x.shape[2], 0)
                pw = max((output_shape[3] - 1) * self.sw + self.kw - x.shape[3], 0)
                pre_padding = (ph // 2, pw // 2)
                post_padding = (ph - pre_padding[0], pw - pre_padding[1])
            else:
                pre_padding = post_padding = (0, 0)
            crop = None
            if pre_padding != post_padding:
                # Some cuDNN gradient engines mishandle asymmetric padding for
                # even kernels. Materialize that padding so all three graph
                # operations use the same unambiguous valid-convolution domain.
                top, left = pre_padding
                crop = (top, left, x.shape[2], x.shape[3])
                x = xp.pad(x, ((0, 0), (0, 0),
                               (top, post_padding[0]), (left, post_padding[1])))
                pre_padding = post_padding = (0, 0)
            z = forward(x, self.weights, output_shape, pre_padding, post_padding,
                        (self.sh, self.sw))
            z += self.biases[None, :, None, None]
            self.single_input = single
            self.last_input, self.last_z = (x, z) if cache else (None, None)
            self.last_patches = None
            self.last_crop = crop if cache else None
            self.last_padding = (pre_padding, post_padding)
            result = self._activate(z, xp)
            return result[0] if single else result
        crop = None
        if self.padding == 'same':
            ph = max((output_shape[2] - 1) * self.sh + self.kh - x.shape[2], 0)
            pw = max((output_shape[3] - 1) * self.sw + self.kw - x.shape[3], 0)
            top, left = ph // 2, pw // 2
            crop = (top, left, x.shape[2], x.shape[3])
            x = xp.pad(x, ((0, 0), (0, 0), (top, ph-top), (left, pw-left)))
        patches = xp.lib.stride_tricks.sliding_window_view(x, (self.kh, self.kw), axis=(2, 3))
        patches = patches[:, :, ::self.sh, ::self.sw]
        if xp is np:
            z = np.einsum('ncijab,fcab->nfij', patches, self.weights, optimize=True)
        else:
            # Pack every image's spatial windows into one matrix multiplication.
            n, _, oh, ow, _, _ = patches.shape
            patches = patches.transpose(0, 2, 3, 1, 4, 5).reshape(n * oh * ow, -1)
            z = (patches @ self.weights.reshape(self.out_channels, -1).T).reshape(n, oh, ow, -1).transpose(0, 3, 1, 2)
        z += self.biases[None, :, None, None]
        self.single_input = single
        self.last_input, self.last_z, self.last_patches = (x, z, patches) if cache else (None, None, None)
        self.last_crop = crop if cache else None
        result = self._activate(z, xp)
        return result[0] if single else result

    def backward(self, output_gradient, *, input_gradient=True):
        if self.last_input is None:
            raise RuntimeError('Call forward before backward')
        xp = self.xp
        gradient = xp.asarray(output_gradient, dtype=np.float32)
        if self.single_input:
            gradient = gradient[None]
        delta = self._activation_gradient(self.last_z, gradient, xp)
        if delta.shape != self.last_z.shape:
            raise ValueError('Output gradient shape mismatch')
        self.grad_biases += delta.sum(axis=(0, 2, 3))
        weights = self.weights
        if xp.__name__ == 'cupy':
            from gpu_convolution import backward_data, backward_weights

            pre_padding, post_padding = self.last_padding
            stride = (self.sh, self.sw)
            self.grad_weights += backward_weights(self.last_input, delta, weights.shape,
                                                   pre_padding, post_padding, stride)
            if not input_gradient:
                return None
            dx = backward_data(delta, weights, self.last_input.shape,
                               pre_padding, post_padding, stride)
            if self.last_crop is not None:
                top, left, h, w = self.last_crop
                dx = dx[:, :, top:top+h, left:left+w]
            return dx[0] if self.single_input else dx
        if xp is np:
            dw = np.einsum('nfij,ncijab->fcab', delta, self.last_patches, optimize=True)
        else:
            delta_flat = delta.transpose(0, 2, 3, 1).reshape(-1, self.out_channels)
            dw = (delta_flat.T @ self.last_patches).reshape(weights.shape)
        self.grad_weights += dw
        if not input_gradient:
            return None
        dx = xp.zeros_like(self.last_input)
        if xp is not np:
            # Compute gradients for all window offsets in one CUDA GEMM.
            n, channels = self.last_input.shape[:2]
            oh, ow = delta.shape[2:]
            patch_gradient = (delta_flat @ weights.reshape(self.out_channels, -1)).reshape(
                n, oh, ow, channels, self.kh, self.kw
            )
        # Each kernel offset contributes to the overlapped regions of the input.
        for a in range(self.kh):
            for b in range(self.kw):
                if xp is np:
                    contribution = np.einsum('nfij,fc->ncij', delta, weights[:, :, a, b], optimize=True)
                else:
                    contribution = patch_gradient[:, :, :, :, a, b].transpose(0, 3, 1, 2)
                dx[:, :, a:a+self.sh*delta.shape[2]:self.sh,
                   b:b+self.sw*delta.shape[3]:self.sw] += contribution
        if self.last_crop is not None:
            top, left, h, w = self.last_crop
            dx = dx[:, :, top:top+h, left:left+w]
        return dx[0] if self.single_input else dx

    def zero_grad(self):
        self.grad_weights.fill(0)
        self.grad_biases.fill(0)

    def step(self, learning_rate, weight_decay=0.0):
        rate = np.float32(learning_rate)
        self.weights -= rate * (self.grad_weights + np.float32(weight_decay) * self.weights)
        self.biases -= rate * self.grad_biases
