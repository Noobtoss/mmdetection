from pathlib import Path

from mmengine.config import Config

""" V1
def coreml_deploy_config():
    root = Path(__file__).resolve().parents[4]
    cfg = Config.fromfile(str(root / 'mmdeploy/configs/mmdet/detection/detection_coreml_static-800x1344.py'))
    cfg.ir_config.input_shape = (1280, 1280)
    width, height = cfg.ir_config.input_shape
    shape = [1, 3, height, width]
    cfg.backend_config.model_inputs[0].input_shapes.input = dict(
        min_shape=shape, max_shape=shape, default_shape=shape)
    return cfg
"""

""" V2
def coreml_deploy_config():
    root = Path(__file__).resolve().parents[4]
    cfg = Config.fromfile(str(root / 'mmdeploy/configs/mmdet/detection/detection_coreml_static-800x1344.py'))
    # Keep the model's aspect-ratio-preserving test pipeline during tracing.
    cfg.ir_config.input_shape = None
    cfg.ir_config.dynamic_axes = dict(input={2: 'height', 3: 'width'})
    cfg.backend_config.model_inputs[0].input_shapes.input = dict(
        min_shape=[1, 3, 32, 32], max_shape=[1, 3, 1344, 1344],
        default_shape=[1, 3, 800, 1344])
    cfg.backend_config.common_config = dict(skip_model_load=True, minimum_deployment_target='iOS16')
    return cfg
"""

def coreml_deploy_config():
    root = Path(__file__).resolve().parents[4]
    cfg = Config.fromfile(str(root / 'mmdeploy/configs/mmdet/detection/detection_coreml_static-800x1344.py'))
    cfg.backend_config.common_config = dict(skip_model_load=True, minimum_deployment_target='iOS16')
    return cfg
