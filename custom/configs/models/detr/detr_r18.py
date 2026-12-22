_base_ = 'detr_custom.py'
# _base_ = 'detr.py'

# Use matching backbone weights instead of the inherited R50 detector checkpoint.
load_from = None
model = dict(
    backbone=dict(
        depth=18,
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet18')),
    neck=dict(in_channels=[512]))
