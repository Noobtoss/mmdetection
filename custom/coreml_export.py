import argparse
import os
from pathlib import Path
import sys
from argparse import Namespace

from src.coreml.build_model import build_model
from src.coreml.coreml_converter import coreml_converter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_ARGS = Namespace(
    exp_dir="07Demo",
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
    mmdet_model = build_model(args)
    model = coreml_converter(mmdet_model)
    model.save(str(Path(args.ckpt).with_suffix('.mlpackage')))


if __name__ == '__main__':
    main()
