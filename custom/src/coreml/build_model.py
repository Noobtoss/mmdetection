from pathlib import Path
import sys
import torch
from mmengine.config import Config
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules

# Saved training configs import this project's overrides as "mods".
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mods  # noqa: F401


def build_model(args):
    register_all_modules()
    cfg = Config.fromfile(args.cfg_file)

    # Only the supplied checkpoint should provide weights; avoid backbone downloads.
    cfg.model.backbone.init_cfg = None
    cfg.model.backbone.pop('pretrained', None)
    model = MODELS.build(cfg.model).cpu().eval()
    checkpoint = torch.load(args.ckpt, map_location='cpu')
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.cfg = cfg
    model.dataset_meta = cfg.metainfo
    return model
