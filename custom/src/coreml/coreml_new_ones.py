from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.frontend.torch import register_torch_op
from coremltools.converters.mil.frontend.torch.ops import _get_inputs
from coremltools.converters.mil.frontend.torch.utils import NUM_TO_NUMPY_DTYPE
from coremltools.converters.mil.mil.types import nptype_from_builtin


@register_torch_op
def new_ones(context, node):
    inputs = _get_inputs(context, node, expected=6)
    source, shape, dtype = inputs[:3]
    if isinstance(shape, list):
        shape = mb.concat(values=shape, axis=0)
    np_type = nptype_from_builtin(source.dtype) if dtype is None else NUM_TO_NUMPY_DTYPE[dtype.val]
    context.add(mb.fill(shape=shape, value=np_type(1), name=node.name))
