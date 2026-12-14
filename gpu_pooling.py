"""AI-developed CUDA acceleration for max pooling; NumPy pooling is the reference.

The forward kernel stores the first maximum in row-major order. The backward
kernel gathers contributions per input pixel, including overlapping windows,
without atomics or intermediate tensors.
"""

import cupy as cp


_FORWARD = cp.RawKernel(r'''
extern "C" __global__ void pool_forward(
    const float* x, float* y, int* winner, int total, int cache,
    int h, int w, int oh, int ow, int kh, int kw, int sh, int sw) {
    for (int t = blockIdx.x * blockDim.x + threadIdx.x;
         t < total; t += blockDim.x * gridDim.x) {
        int ox = t % ow;
        int oy = (t / ow) % oh;
        int plane = t / (oh * ow);
        int base = plane * h * w;
        int row = oy * sh;
        int col = ox * sw;
        int best_pos = row * w + col;
        float best = x[base + best_pos];
        for (int a = 0; a < kh; ++a) {
            for (int b = 0; b < kw; ++b) {
                int pos = (row + a) * w + col + b;
                float value = x[base + pos];
                if (value > best || (isnan(value) && !isnan(best))) {
                    best = value;
                    best_pos = pos;
                }
            }
        }
        y[t] = best;
        if (cache) winner[t] = best_pos;
    }
}
''', 'pool_forward')


_BACKWARD = cp.RawKernel(r'''
extern "C" __global__ void pool_backward(
    const float* grad, const int* winner, float* dx, int total,
    int h, int w, int oh, int ow, int kh, int kw, int sh, int sw) {
    for (int t = blockIdx.x * blockDim.x + threadIdx.x;
         t < total; t += blockDim.x * gridDim.x) {
        int ix = t % w;
        int iy = (t / w) % h;
        int plane = t / (h * w);
        int pos = iy * w + ix;
        float sum = 0.0f;
        for (int oy = iy / sh; oy >= 0 && iy - oy * sh < kh; --oy) {
            if (oy >= oh) continue;
            for (int ox = ix / sw; ox >= 0 && ix - ox * sw < kw; --ox) {
                if (ox >= ow) continue;
                int output = (plane * oh + oy) * ow + ox;
                if (winner[output] == pos) sum += grad[output];
            }
        }
        dx[t] = sum;
    }
}
''', 'pool_backward')


def _grid(size):
    return (min((size + 255) // 256, 65535),), (256,)


def forward(x, output_shape, kernel, stride, *, cache):
    x = cp.ascontiguousarray(x)
    n, c, h, w = x.shape
    _, _, oh, ow = output_shape
    y = cp.empty(output_shape, dtype=cp.float32)
    winner = cp.empty(output_shape, dtype=cp.int32) if cache else cp.empty((1,), dtype=cp.int32)
    grid, block = _grid(y.size)
    _FORWARD(grid, block, (x, y, winner, y.size, int(cache), h, w, oh, ow,
                           *kernel, *stride))
    return y, winner if cache else None


def backward(grad, winner, input_shape, kernel, stride):
    grad = cp.ascontiguousarray(grad)
    n, c, h, w = input_shape
    oh, ow = grad.shape[-2:]
    dx = cp.empty(input_shape, dtype=cp.float32)
    grid, block = _grid(dx.size)
    _BACKWARD(grid, block, (grad, winner, dx, dx.size, h, w, oh, ow,
                            *kernel, *stride))
    return dx
