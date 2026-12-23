import argparse
import os
from pathlib import Path
import sys
from argparse import Namespace

from mmdeploy.apis import torch2torchscript
from mmdeploy.apis.utils import to_backend
from mmengine.config import Config

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.coreml.coreml_deploy_config import coreml_deploy_config
from src.coreml.coreml_model import build_model

DEFAULT_ARGS = Namespace(
    # exp_dir="../results/faster-rcnn/07Demo",
    # exp_dir="../results/detr/07Demo_detr",
    # exp_dir="../results/deformable-detr/07Demo_defdetr",
    exp_dir="../results/dino/07Demo_dino",
    opts=[]
)


def parse_args() -> Namespace:
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description="MMDetection Core ML export")
    parser.add_argument("--exp_dir", type=str, default=None, help="Experiment directory")
    parser.add_argument("--cfg_file", type=str, default=None, help="Training config file")
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint path")

    args = parser.parse_args()
    if args.exp_dir is not None:
        assert args.ckpt is None and args.cfg_file is None, "--exp_dir cannot be combined with --ckpt or --cfg_file"
    return args


def resolve_exp(args: Namespace) -> None:
    if args.exp_dir is not None:
        args.cfg_file = os.path.join(args.exp_dir, "config.py")
        with os.scandir(args.exp_dir) as files:
            checkpoints = [file.path for file in files if file.is_file() and file.name.endswith(".pth")]
        args.ckpt = checkpoints[0]


def main():
    if len(sys.argv) > 1:
        args = parse_args()
    else:
        args = DEFAULT_ARGS

    resolve_exp(args)
    root = Path(__file__).resolve().parents[1]
    ckpt = Path(args.ckpt)
    model_cfg = Config.fromfile(args.cfg_file)
    imgsz = model_cfg.get('imgsz', 'default')
    if imgsz not in (None, 'None', 'default', 'half'):
        raise KeyError(imgsz)

    if model_cfg.model.type == 'FasterRCNN':
        input_shape = (672, 416) if imgsz == 'half' else (1344, 800)
        # Reduce the number of RPN proposals to 300 to speed up inference
        model_cfg.model.test_cfg.rpn.max_per_img = 300
    else:
        input_shape = (667, 400) if imgsz == 'half' else (1333, 800)
    deploy_cfg = coreml_deploy_config(input_shape)

    torch2torchscript(
        str(root / 'demo/demo.jpg'), str(ckpt.parent), ckpt.with_suffix('.pt').name,
        deploy_cfg, model_cfg, str(ckpt), device='cpu')
    models = to_backend(
        'coreml', [str(ckpt.parent / ckpt.with_suffix('.pt').name)], work_dir=str(ckpt.parent),
        deploy_cfg=deploy_cfg, device='cpu')
    model = build_model(models[0], args.cfg_file)
    model.save(str(ckpt.with_suffix('.mlpackage')))
    ckpt.with_suffix('.pt').unlink()


if __name__ == '__main__':
    main()
