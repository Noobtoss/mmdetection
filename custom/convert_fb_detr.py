import re
import torch


def convert_fb_detr(src_path, dst_path):
    """Convert a Facebook DETR checkpoint (non-DC5) to MMDetection 3.x."""
    src = torch.load(src_path, map_location='cpu')['model']

    # COCO category IDs used by the 80 classes, plus 91 = "no object"
    ids = [i for i in range(1, 91) if i not in
           (12, 26, 29, 30, 45, 66, 68, 69, 71, 83)] + [91]

    rules = [
        (r'^backbone\.0\.body\.', 'backbone.'),
        (r'^input_proj\.', 'neck.convs.0.conv.'),
        (r'^query_embed\.', 'query_embedding.'),
        (r'^class_embed\.', 'bbox_head.fc_cls.'),
        (r'^bbox_embed\.layers\.0\.', 'bbox_head.reg_ffn.layers.0.0.'),
        (r'^bbox_embed\.layers\.1\.', 'bbox_head.reg_ffn.layers.1.'),
        (r'^bbox_embed\.layers\.2\.', 'bbox_head.fc_reg.'),
        (r'^transformer\.', ''),
        (r'decoder\.norm\.', 'decoder.post_norm.'),
        (r'\.self_attn\.', '.self_attn.attn.'),
        (r'\.multihead_attn\.', '.cross_attn.attn.'),
        (r'\.linear1\.', '.ffn.layers.0.0.'),
        (r'\.linear2\.', '.ffn.layers.1.'),
        (r'\.norm([123])\.', lambda m: f'.norms.{int(m[1]) - 1}.'),
    ]

    out = {}
    for key, value in src.items():
        for pattern, repl in rules:
            key = re.sub(pattern, repl, key)
        if key.startswith('bbox_head.fc_cls'):
            value = value[ids]
        out[key] = value

    torch.save({'state_dict': out}, dst_path)
    print(f'Saved {dst_path}')

if __name__ == '__main__':

    # https://github.com/facebookresearch/detr/blob/main/README.md
    convert_fb_detr('detr-r101-2c7b67e5.pth',
                    'detr_r101-2c7b67e5_mmdet.pth')
