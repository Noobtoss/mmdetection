from pathlib import Path

from mmengine.config import Config


def coreml_deploy_config(input_shape):
    root = Path(__file__).resolve().parents[4]
    cfg = Config.fromfile(str(root / 'mmdeploy/configs/mmdet/detection/detection_coreml_static-800x1344.py'))
    cfg.backend_config.common_config = dict(skip_model_load=True, minimum_deployment_target='iOS16')
    cfg.ir_config.input_shape = input_shape
    width, height = input_shape
    shape = [1, 3, height, width]
    cfg.backend_config.model_inputs[0].input_shapes.input = dict(
        min_shape=shape, max_shape=shape, default_shape=shape)
    return cfg
