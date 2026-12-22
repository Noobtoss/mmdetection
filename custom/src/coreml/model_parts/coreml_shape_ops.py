import torch
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.frontend.torch import register_torch_op
from coremltools.converters.mil.frontend.torch.ops import (
    _get_inputs, promote_input_dtypes, where as original_where, topk as original_topk,
)
from coremltools.converters.mil.mil.types.symbolic import is_symbolic
from mmdeploy.core import FUNCTION_REWRITER


@register_torch_op(torch_alias=['expand_copy'], override=True)
def expand(context, node):
    x, shape = _get_inputs(context, node, expected=[2, 3])[:2]
    rank = len(shape) if isinstance(shape, list) else shape.shape[0]
    if rank > x.rank:
        x = mb.expand_dims(x=x, axes=list(range(rank - x.rank)))
    source = mb.shape(x=x)
    sizes = shape if isinstance(shape, list) else list(shape.val) if shape.val is not None else None
    if sizes is None:
        target = mb.select(cond=mb.equal(x=shape, y=-1), a=source, b=shape)
    else:
        target = []
        for axis, size in enumerate(sizes):
            value = size.val if hasattr(size, 'val') else size
            if value is not None and int(value) == -1:
                # Preserve known batch/channel dimensions in the MIL shape.
                size = (mb.gather(x=source, indices=axis, axis=0)
                        if is_symbolic(x.shape[axis]) else int(x.shape[axis]))
            elif value is not None:
                size = int(value)
            target.append(size)
        target = mb.concat(values=target, axis=0)
    tiled = mb.tile(x=x, reps=mb.floor_div(x=target, y=source))
    context.add(mb.reshape(x=tiled, shape=target, name=node.name))


@register_torch_op(override=True)
def meshgrid(context, node):
    inputs = _get_inputs(context, node, expected=[1, 2])
    tensors = inputs[0]
    sizes = [mb.shape(x=x) for x in tensors]
    grids = []
    for axis, x in enumerate(tensors):
        view = [1] * len(tensors)
        view[axis] = -1
        reps = [size if index != axis else [1] for index, size in enumerate(sizes)]
        grid = mb.tile(x=mb.reshape(x=x, shape=view), reps=mb.concat(values=reps, axis=0))
        if len(inputs) == 2 and inputs[1].val == 'xy':
            grid = mb.transpose(x=grid, perm=[1, 0] + list(range(2, len(tensors))))
        grids.append(grid)
    context.add(tuple(grids), node.name)


@register_torch_op(torch_alias=['where.self'], override=True)
def where(context, node):
    inputs = _get_inputs(context, node)
    if len(inputs) != 3:
        return original_where(context, node)
    cond, a, b = inputs
    a, b = promote_input_dtypes([a, b])
    context.add(mb.select(cond=cond, a=a, b=b, name=node.name))


@FUNCTION_REWRITER.register_rewriter('mmdet.models.necks.fpn.FPN.forward', backend='coreml')
def fpn_forward(self, inputs):
    # With divisor-32 inputs, the native nearest-neighbour resize is exactly 2x.
    original = self.upsample_cfg
    if original.get('mode', 'nearest') != 'nearest':
        raise ValueError('Flexible FPN export requires nearest-neighbour upsampling')
    self.upsample_cfg = dict(original, scale_factor=2)
    try:
        return FUNCTION_REWRITER.get_context().origin_func(self, inputs)
    finally:
        self.upsample_cfg = original


@register_torch_op(override=True)
def topk(context, node):
    inputs = _get_inputs(context, node)
    k = inputs[1]
    while k.val is None and k.op.op_type in ('cast', 'identity'):
        k = k.op.x
    # MMDeploy clamps fixed k to the tensor length. Native-valid inputs already
    # have enough entries (RPN pads first); retain k so NMS shapes stay known.
    if k.val is None and k.op.op_type == 'select' and k.op.a.val is not None:
        k = k.op.a
    if k.val is None:
        return original_topk(context, node)
    values, indices = mb.topk(
        x=inputs[0], k=int(k.val), axis=inputs[2].val if len(inputs) > 2 else -1,
        ascending=not inputs[3].val if len(inputs) > 3 else False,
        sort=inputs[4].val if len(inputs) > 4 else True)
    context.add(values, node.outputs[0])
    context.add(indices, node.outputs[1])


@FUNCTION_REWRITER.register_rewriter(
    'mmdeploy.codebase.mmdet.deploy.utils.__pad_with_value_if_necessary', backend='coreml')
def pad_candidates(x, pad_dim, pad_size, pad_value=None):
    if pad_size <= 0:
        return x
    shape = list(x.shape)
    shape[pad_dim] = pad_size
    padding = x.new_full(shape, 0 if pad_value is None else pad_value)
    return torch.cat((x, padding), dim=pad_dim)


