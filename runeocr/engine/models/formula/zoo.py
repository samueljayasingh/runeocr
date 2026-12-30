from typing import Any

from runeocr.engine.models.utils import _CompiledModule

from .. import formula
from .._utils import ConfidenceAggregation, _resolve_confidence_aggregation
from ..preprocessor import PreProcessor
from .predictor import FormulaPredictor

__all__ = ["formula_predictor"]

ARCHS: list[str] = ["formulanet"]


def _predictor(
    arch: Any,
    pretrained: bool,
    confidence_aggregation: ConfidenceAggregation | None = None,
    max_decode_length: int | None = None,
    **kwargs: Any,
) -> FormulaPredictor:
    if confidence_aggregation is not None:
        _resolve_confidence_aggregation(confidence_aggregation)

    if isinstance(arch, str):
        if arch not in ARCHS:
            raise ValueError(f"unknown architecture '{arch}'")
        _model = formula.__dict__[arch](
            pretrained=pretrained, pretrained_backbone=kwargs.get("pretrained_backbone", True)
        )
    else:
        allowed_archs = [formula.FormulaNet, _CompiledModule]
        if not isinstance(arch, tuple(allowed_archs)):
            raise ValueError(f"unknown architecture: {type(arch)}")
        _model = arch

    if confidence_aggregation is not None:
        _model.postprocessor.confidence_aggregation = confidence_aggregation
    if max_decode_length is not None:
        _model.max_decode_length = max_decode_length

    kwargs.pop("pretrained_backbone", None)
    kwargs["mean"] = kwargs.get("mean", _model.cfg["mean"])
    kwargs["std"] = kwargs.get("std", _model.cfg["std"])
    kwargs["batch_size"] = kwargs.get("batch_size", 16)
    chunk_size = kwargs.pop("chunk_size", 128)
    kwargs.setdefault("symmetric_pad", False)
    predictor = FormulaPredictor(
        PreProcessor(_model.cfg["input_shape"][1:], preserve_aspect_ratio=True, **kwargs),
        _model,
        chunk_size=chunk_size,
    )
    return predictor


def formula_predictor(
    arch: Any = "formulanet",
    pretrained: bool = False,
    batch_size: int = 16,
    confidence_aggregation: ConfidenceAggregation | None = None,
    max_decode_length: int | None = None,
    **kwargs: Any,
) -> FormulaPredictor:
    return _predictor(
        arch=arch,
        pretrained=pretrained,
        batch_size=batch_size,
        confidence_aggregation=confidence_aggregation,
        max_decode_length=max_decode_length,
        **kwargs,
    )
