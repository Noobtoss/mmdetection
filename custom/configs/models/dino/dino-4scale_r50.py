_base_ = 'dino_mod.py'

load_from = '{{fileDirname}}/../../../../checkpoints/dino-4scale_r50_8xb2-12e_coco_20221202_182705-55b2bba2.pth'
num_levels = 4

model = dict(
    num_feature_levels=num_levels,
    backbone=dict(
        _delete_=True,
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=False),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
    neck=dict(in_channels=[512, 1024, 2048], num_outs=num_levels),
    encoder=dict(layer_cfg=dict(self_attn_cfg=dict(num_levels=num_levels))),
    decoder=dict(layer_cfg=dict(cross_attn_cfg=dict(num_levels=num_levels))),
    bbox_head=dict(loss_cls=dict(loss=dict(loss_weight=1.0))))
