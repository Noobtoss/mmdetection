_base_ = 'deformable-detr_custom.py'
# _base_ = 'deformable-detr.py'

# Use matching backbone weights instead of the inherited R50 detector checkpoint.
load_from = None
model = dict(
    backbone=dict(
        depth=101,
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet101')))
