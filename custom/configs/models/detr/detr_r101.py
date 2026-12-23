_base_ = 'detr_mod.py'
# _base_ = 'detr.py'

load_from = '{{fileDirname}}/../../../../checkpoints/detr_r101-2c7b67e5_mmdet.pth'
model = dict(
    backbone=dict(
        depth=101,
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet101')))
