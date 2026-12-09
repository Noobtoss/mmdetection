from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.frontend.torch import register_torch_op
from coremltools.converters.mil.frontend.torch.ops import _get_inputs, promote_input_dtypes


@register_torch_op(torch_alias=['floordiv'], override=True)
def floor_divide(context, node):
    # Keep integer box indices; coremltools 7.2 casts this result to fp32.
    inputs = promote_input_dtypes(_get_inputs(context, node, expected=2))
    context.add(mb.floor_div(x=inputs[0], y=inputs[1], name=node.name))
