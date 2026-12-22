import coremltools as ct


def coreml_nms(decoder, names, score_thresh, nms_thresh):
    decoder_spec = decoder.get_spec()
    classes = decoder_spec.description.output[0].type.multiArrayType.shape[-1]
    names = names + [str(index) for index in range(len(names), classes)]
    spec = ct.proto.Model_pb2.Model()
    spec.specificationVersion = decoder_spec.specificationVersion
    for source, name, columns in zip(decoder_spec.description.output,
                                     ('confidence', 'coordinates'), (len(names), 4)):
        spec.description.input.add().CopyFrom(source)
        output = spec.description.output.add()
        output.CopyFrom(source)
        output.name = name
        array = output.type.multiArrayType
        del array.shape[:]
        del array.shapeRange.sizeRanges[:]
        array.shapeRange.sizeRanges.add(lowerBound=0, upperBound=-1)
        array.shapeRange.sizeRanges.add(lowerBound=columns, upperBound=columns)
    for name in ('iouThreshold', 'confidenceThreshold'):
        feature = spec.description.input.add()
        feature.name = name
        feature.type.doubleType.SetInParent()
    nms = spec.nonMaximumSuppression
    nms.confidenceInputFeatureName = spec.description.input[0].name
    nms.coordinatesInputFeatureName = spec.description.input[1].name
    nms.confidenceOutputFeatureName = 'confidence'
    nms.coordinatesOutputFeatureName = 'coordinates'
    nms.iouThresholdInputFeatureName = 'iouThreshold'
    nms.confidenceThresholdInputFeatureName = 'confidenceThreshold'
    nms.iouThreshold = nms_thresh
    nms.confidenceThreshold = score_thresh
    nms.pickTop.perClass = True
    nms.stringClassLabels.vector.extend(names)
    return ct.models.MLModel(spec, skip_model_load=True)
