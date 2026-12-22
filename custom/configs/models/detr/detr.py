_base_ = '../../../../configs/detr/detr_r50_8xb2-150e_coco.py'

# train ----------------------------------------------------------------------------------------------------------------

max_epochs = int('{{$MMDET_MAX_EPOCHS:100}}')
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
        milestones=[round(max_epochs * 0.7), round(max_epochs * 0.9)],
        gamma=0.1)
]

# model ----------------------------------------------------------------------------------------------------------------

# build_cfg sets this before loading; head outputs must match the dataset classes.
num_classes = int('{{$MMDET_NUM_CLASSES:37}}')
# load_from = '/nfs/scratch/staff/schmittth/code_hub/mmdetection/checkpoints/detr_r50_8xb2-150e_coco_20221023_153551-436d03e8.pth'
load_from = '{{fileDirname}}/../../../../checkpoints/detr_r50_8xb2-150e_coco_20221023_153551-436d03e8.pth'

model = dict(
    bbox_head = dict(
        type='DETRHead',
        num_classes=num_classes,
        cls_feat_loss = dict(
            type='ClsFeatLoss',
            loss='sup_con_loss',
            loss_weight=None
        )
    )
)

train_dataloader = dict(
    batch_size = 2 # 4
)
