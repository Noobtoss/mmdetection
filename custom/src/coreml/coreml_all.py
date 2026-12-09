from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.frontend.torch import register_torch_op
from coremltools.converters.mil.frontend.torch.ops import _get_inputs


@register_torch_op
def all(context, node):
    inputs = _get_inputs(context, node, expected=[1, 3])
    x = mb.cast(x=inputs[0], dtype='bool')
    x = mb.cast(x=x, dtype='int32')
    axes = None if len(inputs) == 1 or inputs[1] is None or x.rank == 0 else [int(inputs[1].val)]
    keep_dims = False if len(inputs) == 1 else inputs[2].val
    result = mb.reduce_prod(x=x, axes=axes, keep_dims=keep_dims)
    context.add(mb.cast(x=result, dtype='bool', name=node.name))
