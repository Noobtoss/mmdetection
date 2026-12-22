_base_ = 'faster-rcnn_custom.py'
# _base_ = 'faster-rcnn.py'

# Use matching backbone weights instead of the inherited R50 detector checkpoint.
load_from = '{{fileDirname}}/../../../../checkpoints/faster_rcnn_r101_fpn_mstrain_3x_coco_20210524_110822-4d4d2ca8.pth'
model = dict(
    backbone=dict(
        depth=101,
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet101')))
