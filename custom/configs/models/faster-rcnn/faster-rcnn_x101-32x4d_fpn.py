_base_ = 'faster-rcnn_custom.py'
# _base_ = 'faster-rcnn.py'

# Use matching backbone weights instead of the inherited R50 detector checkpoint.
load_from = None
model = dict(
    backbone=dict(
        type='ResNeXt',
        depth=101,
        groups=32,
        base_width=4,
        init_cfg=dict(
            type='Pretrained', checkpoint='open-mmlab://resnext101_32x4d')))
