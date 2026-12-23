_base_ = '../../../../configs/deformable_detr/deformable-detr-refine-twostage_r50_16xb2-50e_coco.py'

# image size -----------------------------------------------------------------------------------------------------------

imgsz = '{{$MMDET_IMGSZ:default}}'

if imgsz == 'default':
    train_pipeline = [
        dict(type='LoadImageFromFile', backend_args=_base_.backend_args),
        dict(type='LoadAnnotations', with_bbox=True),
        dict(type='RandomFlip', prob=0.5),
        dict(
            type='RandomChoice',
            transforms=[
                [
                    dict(
                        type='RandomChoiceResize',
                        scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                                (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                                (736, 1333), (768, 1333), (800, 1333)],
                        keep_ratio=True)
                ],
                [
                    dict(
                        type='RandomChoiceResize',
                        # The radio of all image in train dataset < 7
                        # follow the original implement
                        scales=[(400, 4200), (500, 4200), (600, 4200)],
                        keep_ratio=True),
                    dict(
                        type='RandomCrop',
                        crop_type='absolute_range',
                        crop_size=(384, 600),
                        allow_negative_crop=True),
                    dict(
                        type='RandomChoiceResize',
                        scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                                (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                                (736, 1333), (768, 1333), (800, 1333)],
                        keep_ratio=True)
                ]
            ]),
        dict(type='PackDetInputs')
    ]
    test_pipeline = [
        dict(type='LoadImageFromFile', backend_args=_base_.backend_args),
        dict(type='Resize', scale=(1333, 800), keep_ratio=True),
        # If you don't have a gt annotation, delete the pipeline
        dict(type='LoadAnnotations', with_bbox=True),
        dict(
            type='PackDetInputs',
            meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                       'scale_factor'))
    ]
elif imgsz == 'half':
    train_pipeline = [
        dict(type='LoadImageFromFile', backend_args=_base_.backend_args),
        dict(type='LoadAnnotations', with_bbox=True),
        dict(type='RandomFlip', prob=0.5),
        dict(
            type='RandomChoice',
            transforms=[
                [
                    dict(
                        type='RandomChoiceResize',
                        scales=[(240, 667), (256, 667), (272, 667), (288, 667),
                                (304, 667), (320, 667), (336, 667), (352, 667),
                                (368, 667), (384, 667), (400, 667)],
                        keep_ratio=True)
                ],
                [
                    dict(
                        type='RandomChoiceResize',
                        # The radio of all image in train dataset < 7
                        # follow the original implement
                        scales=[(200, 2100), (250, 2100), (300, 2100)],
                        keep_ratio=True),
                    dict(
                        type='RandomCrop',
                        crop_type='absolute_range',
                        crop_size=(192, 300),
                        allow_negative_crop=True),
                    dict(
                        type='RandomChoiceResize',
                        scales=[(240, 667), (256, 667), (272, 667), (288, 667),
                                (304, 667), (320, 667), (336, 667), (352, 667),
                                (368, 667), (384, 667), (400, 667)],
                        keep_ratio=True)
                ]
            ]),
        dict(type='PackDetInputs')
    ]
    test_pipeline = [
        dict(type='LoadImageFromFile', backend_args=_base_.backend_args),
        dict(type='Resize', scale=(667, 400), keep_ratio=True),
        # If you don't have a gt annotation, delete the pipeline
        dict(type='LoadAnnotations', with_bbox=True),
        dict(
            type='PackDetInputs',
            meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                       'scale_factor'))
    ]
else:
    raise KeyError(imgsz)

# train ----------------------------------------------------------------------------------------------------------------

max_epochs = int('{{$MMDET_MAX_EPOCHS:50}}')
train_cfg = dict(
    type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# Scale LR to the total batch size to reduce instability with smaller batches.
auto_scale_lr = dict(enable=True)

param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[round(max_epochs * 0.8)],
        gamma=0.1)
]

# model ----------------------------------------------------------------------------------------------------------------

# build_cfg sets this before loading; head outputs must match the dataset classes.
num_classes = int('{{$MMDET_NUM_CLASSES:37}}')
# load_from = '/nfs/scratch/staff/schmittth/code_hub/mmdetection/checkpoints/deformable-detr-refine-twostage_r50_16xb2-50e_coco_20221021_184714-acc8a5ff.pth'
load_from = '{{fileDirname}}/../../../../checkpoints/deformable-detr-refine-twostage_r50_16xb2-50e_coco_20221021_184714-acc8a5ff.pth'

model = dict(
    bbox_head=dict(
        type='DeformableDETRHead',
        num_classes=num_classes,
        cls_feat_loss=dict(
            type='ClsFeatLoss',
            loss='sup_con_loss',
            loss_weight=None
        )
    )
)

train_dataloader = dict(
    batch_size=2,  # 4
    dataset=dict(pipeline=train_pipeline),
)
val_dataloader = dict(dataset=dict(pipeline=test_pipeline))
test_dataloader = val_dataloader
