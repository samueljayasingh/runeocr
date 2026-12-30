from typing import Any

from runeocr.engine.models.preprocessor import PreProcessor
from runeocr.engine.models.utils import _CompiledModule

from .. import recognition
from .._utils import ConfidenceAggregation, _resolve_confidence_aggregation
from .predictor import RecognitionPredictor

__all__ = ["recognition_predictor"]


ARCHS: list[str] = [
    "crnn_vgg16_bn",
    "crnn_mobilenet_v3_small",
    "crnn_mobilenet_v3_large",
    "sar_resnet31",
    "master",
    "vitstr_small",
    "vitstr_base",
    "parseq",
    "viptr_tiny",
]


def _predictor(
    arch: Any,
    pretrained: bool,
    confidence_aggregation: ConfidenceAggregation | None = None,
    **kwargs: Any,
) -> RecognitionPredictor:
    if confidence_aggregation is not None:
        _resolve_confidence_aggregation(confidence_aggregation)

    if isinstance(arch, str):
        if arch not in ARCHS:
            raise ValueError(f"unknown architecture '{arch}'")

        _model = recognition.__dict__[arch](
            pretrained=pretrained, pretrained_backbone=kwargs.get("pretrained_backbone", True)
        )
    else:
        allowed_archs = [
            recognition.CRNN,
            recognition.SAR,
            recognition.MASTER,
            recognition.ViTSTR,
            recognition.PARSeq,
            recognition.VIPTR,
            _CompiledModule,
        ]

        if not isinstance(arch, tuple(allowed_archs)):
            raise ValueError(f"unknown architecture: {type(arch)}")
        _model = arch

    if confidence_aggregation is not None:
        _model.postprocessor.confidence_aggregation = confidence_aggregation

    kwargs.pop("pretrained_backbone", None)

    kwargs["mean"] = kwargs.get("mean", _model.cfg["mean"])
    kwargs["std"] = kwargs.get("std", _model.cfg["std"])
    kwargs["batch_size"] = kwargs.get("batch_size", 128)
    input_shape = _model.cfg["input_shape"][-2:]
    chunk_size = kwargs.pop("chunk_size", 1024)
    predictor = RecognitionPredictor(
        PreProcessor(input_shape, preserve_aspect_ratio=True, **kwargs), _model, chunk_size=chunk_size
    )

    return predictor


def recognition_predictor(
    arch: Any = "crnn_vgg16_bn",
    pretrained: bool = False,
    symmetric_pad: bool = False,
    batch_size: int = 128,
    confidence_aggregation: ConfidenceAggregation | None = None,
    **kwargs: Any,
) -> RecognitionPredictor:
    return _predictor(
        arch=arch,
        pretrained=pretrained,
        symmetric_pad=symmetric_pad,
        batch_size=batch_size,
        confidence_aggregation=confidence_aggregation,
        **kwargs,
    )
