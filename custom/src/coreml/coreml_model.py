import json

import coremltools as ct
import numpy as np
import torch
from mmengine.config import Config

from .coreml_nms import coreml_nms


class CoreMLModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        preprocessor = cfg.model.data_preprocessor
        self.reverse_channels = not preprocessor.get('bgr_to_rgb', False)
        self.register_buffer('mean', torch.tensor(preprocessor.get('mean', [0., 0., 0.])).reshape(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(preprocessor.get('std', [1., 1., 1.])).reshape(1, 3, 1, 1))

    def forward(self, image):
        if self.reverse_channels:
            image = image[:, [2, 1, 0]]
        return (image - self.mean) / self.std


class DetectionOutput(torch.nn.Module):
    def __init__(self, classes, height, width):
        super().__init__()
        # Match Ultralytics' workaround for the MLProgram NMS class-layout bug.
        self.register_buffer('classes', torch.arange((classes + 79) // 80 * 80))
        self.register_buffer('normalize', torch.tensor([width, height, width, height], dtype=torch.float32))

    def forward(self, dets, labels):
        dets, labels = dets[0], labels[0]
        confidence = (labels[:, None] == self.classes[None]).float() * dets[:, 4:5]
        top_left, bottom_right = dets[:, :2], dets[:, 2:4]
        coordinates = torch.cat(((top_left + bottom_right) / 2, bottom_right - top_left), dim=1)
        return confidence, coordinates / self.normalize


def convert(module, examples, inputs, outputs):
    with torch.no_grad():
        traced = torch.jit.trace(module.eval(), examples)
    return ct.convert(
        traced, inputs=inputs, outputs=outputs, convert_to='mlprogram',
        minimum_deployment_target=ct.target.iOS16, compute_precision=ct.precision.FLOAT32,
        skip_model_load=True)


def build_model(model_path, cfg_file, score_thresh=0.4, nms_thresh=1.0):
    """Add image input and adapter outputs; keep internal detector NMS unchanged."""
    cfg = Config.fromfile(cfg_file)
    names = list(cfg.metainfo.classes)
    detector = ct.models.MLModel(str(model_path), skip_model_load=True)
    spec = detector.get_spec()
    network_input = spec.description.input[0]
    _, _, height, width = network_input.type.multiArrayType.shape
    outputs = {feature.name: feature for feature in spec.description.output}
    dets_shape = tuple(outputs['dets'].type.multiArrayType.shape)
    labels_shape = tuple(outputs['labels'].type.multiArrayType.shape)

    image = torch.zeros(1, 3, height, width)
    preprocess = convert(
        CoreMLModel(cfg), image,
        [ct.ImageType(name='image', shape=image.shape, color_layout=ct.colorlayout.RGB)],
        [ct.TensorType(name=network_input.name)])
    decoder = convert(
        DetectionOutput(len(names), height, width),
        (torch.zeros(dets_shape), torch.zeros(labels_shape, dtype=torch.int32)),
        [ct.TensorType(name='dets', shape=dets_shape),
         ct.TensorType(name='labels', shape=labels_shape, dtype=np.int32)],
        [ct.TensorType(name='raw_confidence'), ct.TensorType(name='raw_coordinates')])
    pipeline = ct.utils.make_pipeline(preprocess, detector, decoder,
                                      coreml_nms(decoder, names, score_thresh, nms_thresh),
                                      compute_units=ct.ComputeUnit.ALL)
    pipeline.short_description = f'{cfg.model.type} object detector'
    pipeline.user_defined_metadata['classes'] = json.dumps(names)
    pipeline.user_defined_metadata['names'] = str(dict(enumerate(names)))
    pipeline.input_description['image'] = f'RGB image, {width} x {height}'
    pipeline.input_description['iouThreshold'] = f'Optional IoU threshold (default {nms_thresh}); MMDeploy internal NMS also applies'
    pipeline.input_description['confidenceThreshold'] = f'Optional confidence threshold (default {score_thresh})'
    pipeline.output_description['confidence'] = 'Boxes x class confidence'
    pipeline.output_description['coordinates'] = 'Normalized [center_x, center_y, width, height]'
    return pipeline
