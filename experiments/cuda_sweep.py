"""GPU-resident experiment steps; production training/CPU code is untouched.

Encode fixed targets once, fuse loss derivatives, and capture the existing
cuDNN forward/backward/update in a CUDA graph. No training batch downloads or
Python target encoding. A device flag preserves finite-value checks.
"""
import numpy as np
import cupy as cp

from detectionLoss import DetectionLoss


def encode(samples, grid):
    loss = DetectionLoss(collision='largest')
    targets = np.zeros((len(samples), 7, grid, grid), np.float32)
    counts = np.zeros((len(samples), 2), np.int32)
    for i, sample in enumerate(samples):
        assigned, ignore, boxes, labels, _, h, w = loss._assign(sample, grid)
        positive = assigned >= 0
        negative = ~positive & ~ignore
        targets[i, 0] = positive
        targets[i, 1] = positive | negative
        counts[i] = positive.sum(), negative.sum()
        for row, col in zip(*np.where(positive)):
            j = assigned[row, col]
            x0, y0, x1, y1 = map(float, boxes[j])
            targets[i, 2:6, row, col] = [((x0+x1)/2/w)*grid-col,
                                        ((y0+y1)/2/h)*grid-row,
                                        (x1-x0)/w, (y1-y0)/h]
            targets[i, 6, row, col] = labels[j]
    return targets, counts


_GATHER = cp.RawKernel(r'''
extern "C" __global__ void gather_images(const unsigned char* images,
 const int* order, const int* position, float* batch, int size, int pixels) {
 for(int i=blockIdx.x*blockDim.x+threadIdx.x; i<size; i+=blockDim.x*gridDim.x)
  batch[i] = images[order[*position+i/pixels]*pixels+i%pixels] * (1.0f/255.0f);
}''', 'gather_images')

_GRADIENT = cp.RawKernel(r'''
extern "C" __global__ void detection_gradient(const float* raw,
 const float* targets, const int* counts, const int* order, const int* position,
 float* gradient, int* error, int cells, int classes, int batch,
 int mode, float alpha, float gamma) {
 for(int i=blockIdx.x*blockDim.x+threadIdx.x; i<batch*cells; i+=blockDim.x*gridDim.x) {
  int b=i/cells, c=i%cells, id=order[*position+b];
  int base=b*(5+classes)*cells+c, t=id*7*cells+c;
  bool positive=targets[t]>0, valid=targets[t+cells]>0;
  float np=fmaxf(counts[id*2],1), nn=fmaxf(counts[id*2+1],1);
  float z=raw[base], sign=positive?1.0f:-1.0f;
  float signed_z=sign*z;
  float log_pt=-fmaxf(-signed_z,0.0f)-log1pf(expf(-fabsf(signed_z)));
  float pt=expf(log_pt), omt=expf(-fmaxf(signed_z,0.0f)-log1pf(expf(-fabsf(signed_z))));
  float object_grad;
  if(mode==0) {
   float p=positive?pt:omt;
   object_grad=(positive?1.0f:0.25f)*(p-(positive?1.0f:0.0f))/fmaxf(counts[id*2]+counts[id*2+1],1);
  } else if(mode==1) {
   float focus=gamma==0?1.0f:expf(gamma*(-fmaxf(signed_z,0.0f)-log1pf(expf(-fabsf(signed_z)))));
   object_grad=(positive?alpha:1-alpha)*sign*focus*(gamma*pt*log_pt-omt)/np;
  } else { // Separately average positive and background BCE.
   object_grad=(positive?alpha/np:(1-alpha)/nn)*(-sign*omt);
  }
  gradient[base]=valid?object_grad/batch:0;
  for(int k=1;k<5;k++) gradient[base+k*cells]=positive?5*(raw[base+k*cells]-targets[t+(k+1)*cells])/np/batch:0;
  float maximum=raw[base+5*cells];
  for(int k=0;k<classes;k++) maximum=fmaxf(maximum,raw[base+(k+5)*cells]);
  float denominator=0;
  for(int k=0;k<classes;k++) denominator+=expf(raw[base+(k+5)*cells]-maximum);
  int label=(int)targets[t+6*cells];
  for(int k=0;k<classes;k++) gradient[base+(k+5)*cells]=positive?
   (expf(raw[base+(k+5)*cells]-maximum)/denominator-(k==label?1.0f:0.0f))/np/batch:0;
  for(int k=0;k<5+classes;k++) if(!isfinite(raw[base+k*cells]) || !isfinite(gradient[base+k*cells])) atomicOr(error,1);
 }
}''', 'detection_gradient')

_ADVANCE = cp.RawKernel(r'''
extern "C" __global__ void advance_position(int* position,int batch) {
 if(threadIdx.x==0 && blockIdx.x==0) *position+=batch;
}''', 'advance_position')


def fused_gradient(raw, targets, counts, order, position, mode, alpha, gamma,
                   gradient=None, error=None):
    gradient = cp.empty_like(raw) if gradient is None else gradient
    error = cp.zeros(1, cp.int32) if error is None else error
    batch, channels, grid, _ = raw.shape
    _GRADIENT(((batch*grid*grid+127)//128,), (128,),
              (raw, targets, counts, order, position, gradient, error,
               grid*grid, channels-5, batch, mode, np.float32(alpha), np.float32(gamma)))
    return gradient, error


class GraphTrainer:
    def __init__(self, model, images, targets, counts, batch, *, mode, alpha,
                 gamma, learning_rate):
        self.model, self.images = model, cp.asarray(images)
        self.targets, self.counts = cp.asarray(targets), cp.asarray(counts)
        self.batch, self.mode, self.alpha, self.gamma = batch, mode, alpha, gamma
        self.learning_rate = learning_rate
        self.order = cp.arange(len(images), dtype=cp.int32)
        self.position = cp.zeros(1, cp.int32)
        self.error = cp.zeros(1, cp.int32)
        self.x = cp.empty((batch, *images.shape[1:]), dtype=cp.float32)
        self.gradient = cp.empty((batch, *model.output_shape), dtype=cp.float32)
        self.stream = cp.cuda.Stream(non_blocking=True)
        # Captured scratch addresses must not be reused by validation or freed
        # while a graph exists. Keep a separate allocation pool alive.
        self.pool = cp.cuda.MemoryPool()
        self.graph = None

    def step(self):
        pixels = int(np.prod(self.x.shape[1:]))
        _GATHER(((self.x.size+255)//256,), (256,),
                (self.images, self.order, self.position, self.x, self.x.size, pixels))
        self.model.zero_grad()
        raw = self.model.forward(self.x)
        fused_gradient(raw, self.targets, self.counts, self.order, self.position,
                       self.mode, self.alpha, self.gamma, self.gradient, self.error)
        self.model.backward(self.gradient, input_gradient=False)
        self.model.step(self.learning_rate)
        _ADVANCE((1,), (1,), (self.position, self.batch))

    def capture(self):
        cp.cuda.Device().synchronize()
        arrays = [array for layer in self.model.layers if hasattr(layer, 'weights')
                  for array in (layer.weights, layer.biases)]
        original = [array.copy() for array in arrays]
        cp.cuda.Device().synchronize()
        with self.stream, cp.cuda.using_allocator(self.pool.malloc):
            for _ in range(3):
                self.position.fill(0)
                self.step()
            self.stream.synchronize()
            for array, backup in zip(arrays, original):
                array[...] = backup
            self.position.fill(0)
            self.error.fill(0)
            self.stream.synchronize()
            self.stream.begin_capture()
            self.step()
            self.graph = self.stream.end_capture()
        self.stream.synchronize()

    def epoch(self, order, *, captured=True):
        if len(order) % self.batch:
            raise ValueError('Graph experiment requires complete batches')
        with self.stream:
            self.order.set(np.asarray(order, np.int32))
            self.position.fill(0)
            for _ in range(len(order)//self.batch):
                if captured:
                    self.graph.launch(stream=self.stream)
                else:
                    with cp.cuda.using_allocator(self.pool.malloc):
                        self.step()

    def synchronize(self):
        self.stream.synchronize()
        if int(self.error.get()[0]):
            raise FloatingPointError('Nonfinite experimental prediction/gradient')
