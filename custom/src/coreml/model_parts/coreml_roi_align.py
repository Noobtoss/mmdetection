import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.frontend.torch import register_torch_op
from coremltools.converters.mil.frontend.torch.ops import _get_inputs
from mmdeploy.backend.coreml import ops as _coreml_ops  # noqa: F401


@register_torch_op(torch_alias=['torchvision::roi_align'], override=True)
def roi_align(context, node):
    x, rois, scale, height, width, _, aligned = _get_inputs(context, node)
    if aligned.val:
        # ROIAlign subtracts half a feature pixel after scaling the coordinates.
        offset = -0.5 / float(scale.val)
        rois = mb.add(x=rois, y=np.array([0, offset, offset, offset, offset], dtype=np.float32))

    boxes = mb.reshape(x=rois, shape=[rois.shape[0], 1, 5, 1, 1])
    crops = mb.crop_resize(
        x=x, roi=boxes, target_height=height.val * 2, target_width=width.val * 2,
        normalized_coordinates=False, spatial_scale=scale.val,
        box_coordinate_mode='CORNERS_WIDTH_FIRST', sampling_mode='OFFSET_CORNERS')
    # Average four samples per bin and restore the box head's input size.
    crops = mb.squeeze(x=crops, axes=[1])
    pooled = mb.avg_pool(x=crops, kernel_sizes=[2, 2], strides=[2, 2], pad_type='valid')
    context.add(pooled, torch_name=node.outputs[0])
