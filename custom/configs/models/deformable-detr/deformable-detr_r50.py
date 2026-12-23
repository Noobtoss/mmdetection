_base_ = 'deformable-detr_mod.py'
# _base_ = 'deformable-detr.py'

load_from = '{{fileDirname}}/../../../../checkpoints/deformable-detr_r50_16xb2-50e_coco_20221029_210934-6bc7d21b.pth'
model = dict(with_box_refine=False, as_two_stage=False)
