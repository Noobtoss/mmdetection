import torch.nn.functional as F
from mmdeploy.core import FUNCTION_REWRITER


@FUNCTION_REWRITER.register_rewriter(
    'mmcv.ops.multi_scale_deform_attn.MultiScaleDeformableAttention.forward', backend='coreml')
def multi_scale_deformable_attention(self, query, key=None, value=None, identity=None,
                                   query_pos=None, key_padding_mask=None, reference_points=None,
                                   spatial_shapes=None, level_start_index=None, **kwargs):
    # Process each feature level separately to keep every tensor at rank <= 5.
    value = query if value is None else value
    identity = query if identity is None else identity
    if query_pos is not None:
        query = query + query_pos
    if not self.batch_first:
        query, value = query.transpose(0, 1), value.transpose(0, 1)
    batch, queries, _ = query.shape
    heads, levels, points = self.num_heads, self.num_levels, self.num_points
    value = self.value_proj(value)
    if key_padding_mask is not None:
        value = value.masked_fill(key_padding_mask[..., None], 0.)
    offsets = self.sampling_offsets(query).reshape(batch, queries, heads, levels, points * 2)
    weights = self.attention_weights(query).reshape(batch, queries, heads, levels * points)
    weights = weights.softmax(-1).reshape(batch, queries, heads, levels, points)
    # This exporter uses fixed spatial shapes.
    shapes = [(int(height), int(width)) for height, width in spatial_shapes]
    values = value.split([height * width for height, width in shapes], dim=1)
    output = 0
    for level, (height, width) in enumerate(shapes):
        offset = offsets[:, :, :, level].reshape(batch, queries, heads, points, 2)
        reference = reference_points[:, :, level, None, None, :]
        if reference_points.shape[-1] == 2:
            locations = reference + offset / offset.new_tensor([width, height])
        elif reference_points.shape[-1] == 4:
            locations = reference[..., :2] + offset / points * reference[..., 2:] * 0.5
        else:
            raise ValueError('Reference points must have 2 or 4 coordinates')
        grid = (2 * locations - 1).transpose(1, 2).reshape(batch * heads, queries, points, 2)
        feature = values[level].transpose(1, 2).reshape(batch * heads, -1, height, width)
        sampled = F.grid_sample(feature, grid, align_corners=False)
        weight = weights[:, :, :, level].transpose(1, 2).reshape(batch * heads, 1, queries, points)
        output = output + (sampled * weight).sum(-1)
    output = self.output_proj(output.reshape(batch, -1, queries).transpose(1, 2))
    if not self.batch_first:
        output = output.transpose(0, 1)
    return self.dropout(output) + identity
