"""CPU-only non-overlapping or overlapping max-pool layer for (C,H,W)."""
import numpy as np


class MaxPoolLayer:
    def __init__(self, kernel_size=2, stride=None):
        self.kh, self.kw = self._pair(kernel_size)
        self.sh, self.sw = self._pair(kernel_size if stride is None else stride)
        if min(self.kh, self.kw, self.sh, self.sw) <= 0:
            raise ValueError('Pool kernel and stride must be positive')
        self.last_shape = None
        self.argmax_positions = None

    @staticmethod
    def _pair(value):
        return (value, value) if isinstance(value, int) else tuple(value)

    def output_shape(self, input_shape):
        c, h, w = input_shape
        if h < self.kh or w < self.kw:
            raise ValueError('Pooling kernel larger than input')
        return c, (h-self.kh)//self.sh+1, (w-self.kw)//self.sw+1

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 3:
            raise ValueError('Expected (C,H,W) tensor')
        c, oh, ow = self.output_shape(x.shape)
        out = np.empty((c, oh, ow), dtype=np.float32)
        locations = np.empty((c, oh, ow, 2), dtype=np.int32)
        for k in range(c):
            for i in range(oh):
                for j in range(ow):
                    top, left = i*self.sh, j*self.sw
                    patch = x[k, top:top+self.kh, left:left+self.kw]
                    r, col = np.unravel_index(np.argmax(patch), patch.shape)
                    out[k,i,j] = patch[r,col]
                    locations[k,i,j] = (top+r,left+col)
        self.last_shape, self.argmax_positions = x.shape, locations
        return out

    def backward(self, output_gradient):
        if self.last_shape is None:
            raise RuntimeError('Call forward before backward')
        grad = np.asarray(output_gradient, dtype=np.float32)
        if grad.shape != self.argmax_positions.shape[:3]:
            raise ValueError('Output gradient shape mismatch')
        dx = np.zeros(self.last_shape, dtype=np.float32)
        # += (not =) is essential when multiple pooling windows overlap.
        for k in range(grad.shape[0]):
            for i in range(grad.shape[1]):
                for j in range(grad.shape[2]):
                    r, col = self.argmax_positions[k,i,j]
                    dx[k,r,col] += grad[k,i,j]
        return dx
