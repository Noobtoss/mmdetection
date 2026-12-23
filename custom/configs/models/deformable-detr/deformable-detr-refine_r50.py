_base_ = 'deformable-detr_mod.py'
# _base_ = 'deformable-detr.py'

load_from = '{{fileDirname}}/../../../../checkpoints/deformable-detr-refine_r50_16xb2-50e_coco_20221022_225303-844e0f93.pth'
model = dict(with_box_refine=True, as_two_stage=False)
