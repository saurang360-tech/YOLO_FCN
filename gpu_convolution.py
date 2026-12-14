"""cuDNN convolution primitives for the CUDA path; the NumPy path stays in ConvLayer."""

from functools import lru_cache

import cupy as cp


def _contiguous(array):
    return cp.ascontiguousarray(array, dtype=cp.float32)


def _strides(shape):
    result = [1] * len(shape)
    for index in range(len(shape) - 2, -1, -1):
        result[index] = result[index + 1] * shape[index + 1]
    return result


@lru_cache(maxsize=1)
def _cudnn():
    try:
        import cudnn
    except ImportError as exc:
        raise RuntimeError(
            "CUDA convolution needs nvidia-cudnn-frontend and nvidia-cudnn-cu12"
        ) from exc
    return cudnn


@lru_cache(maxsize=8)
def _handle(device_id):
    return _cudnn().create_handle()


@lru_cache(maxsize=64)
def _plan(device_id, kind, shape_a, shape_b, shape_out, pre_padding, post_padding, stride):
    cudnn = _cudnn()
    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.FLOAT,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    a = graph.tensor(dim=list(shape_a), stride=_strides(shape_a),
                     data_type=cudnn.data_type.FLOAT, name="a")
    b = graph.tensor(dim=list(shape_b), stride=_strides(shape_b),
                     data_type=cudnn.data_type.FLOAT, name="b")
    operation = {"forward": graph.conv_fprop, "data": graph.conv_dgrad,
                 "weight": graph.conv_wgrad}[kind]
    out = operation(a, b, pre_padding=pre_padding, post_padding=post_padding,
                    stride=stride, dilation=[1, 1], name=kind)
    out.set_dim(list(shape_out)).set_stride(_strides(shape_out)).set_output(True)
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.B])
    graph.check_support()
    graph.build_plans()
    workspace = cp.empty(max(1, graph.get_workspace_size()), dtype=cp.uint8)
    return graph, a, b, out, workspace


def _execute(kind, a, b, shape_out, pre_padding, post_padding, stride):
    a, b = _contiguous(a), _contiguous(b)
    output = cp.empty(shape_out, dtype=cp.float32)
    device_id = cp.cuda.runtime.getDevice()
    graph, a_tensor, b_tensor, out_tensor, workspace = _plan(
        device_id, kind, a.shape, b.shape, shape_out, tuple(pre_padding),
        tuple(post_padding), tuple(stride))
    cudnn = _cudnn()
    handle = _handle(device_id)
    cudnn.set_stream(handle, cp.cuda.get_current_stream().ptr)
    graph.execute({a_tensor: int(a.data.ptr), b_tensor: int(b.data.ptr),
                   out_tensor: int(output.data.ptr)}, int(workspace.data.ptr), handle)
    return output


def forward(image, weights, shape_out, pre_padding, post_padding, stride):
    return _execute("forward", image, weights, shape_out,
                    pre_padding, post_padding, stride)


def backward_data(delta, weights, shape_out, pre_padding, post_padding, stride):
    return _execute("data", delta, weights, shape_out,
                    pre_padding, post_padding, stride)


def backward_weights(image, delta, shape_out, pre_padding, post_padding, stride):
    return _execute("weight", image, delta, shape_out,
                    pre_padding, post_padding, stride)
