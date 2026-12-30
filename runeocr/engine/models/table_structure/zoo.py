from typing import Any

from runeocr.engine.models.utils import _CompiledModule

from .. import table_structure
from ..preprocessor import PreProcessor
from .predictor import TablePredictor

__all__ = ["table_predictor"]

ARCHS: list[str] = ["tablecenternet"]


def _predictor(arch: Any, pretrained: bool, assume_straight_pages: bool = False, **kwargs: Any) -> TablePredictor:
    if isinstance(arch, str):
        if arch not in ARCHS:
            raise ValueError(f"unknown architecture '{arch}'")
        _model = table_structure.__dict__[arch](pretrained=pretrained, assume_straight_pages=assume_straight_pages)
    else:
        allowed_archs = [table_structure.TableCenterNet, _CompiledModule]
        if not isinstance(arch, tuple(allowed_archs)):
            raise ValueError(f"unknown architecture: {type(arch)}")
        _model = arch
        _model.assume_straight_pages = assume_straight_pages  # type: ignore[attr-defined]
        _model.postprocessor.assume_straight_pages = assume_straight_pages  # type: ignore[attr-defined]

    kwargs.pop("pretrained_backbone", None)
    kwargs["mean"] = kwargs.get("mean", _model.cfg["mean"])
    kwargs["std"] = kwargs.get("std", _model.cfg["std"])
    kwargs["batch_size"] = kwargs.get("batch_size", 2)
    kwargs.setdefault("preserve_aspect_ratio", True)
    kwargs.setdefault("symmetric_pad", True)
    chunk_size = kwargs.pop("chunk_size", 32)
    predictor = TablePredictor(
        PreProcessor(_model.cfg["input_shape"][1:], **kwargs),
        _model,
        chunk_size=chunk_size,
    )
    return predictor


def table_predictor(
    arch: Any = "tablecenternet",
    pretrained: bool = False,
    assume_straight_pages: bool = False,
    preserve_aspect_ratio: bool = True,
    symmetric_pad: bool = True,
    batch_size: int = 2,
    **kwargs: Any,
) -> TablePredictor:
    return _predictor(
        arch=arch,
        pretrained=pretrained,
        assume_straight_pages=assume_straight_pages,
        preserve_aspect_ratio=preserve_aspect_ratio,
        symmetric_pad=symmetric_pad,
        batch_size=batch_size,
        **kwargs,
    )
