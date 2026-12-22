_base_ = '../../../../configs/deformable_detr/deformable-detr-refine-twostage_r50_16xb2-50e_coco.py'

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
    batch_size = 2 # 4
)
