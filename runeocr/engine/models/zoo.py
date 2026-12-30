from typing import Any

from ._utils import ConfidenceAggregation, _resolve_confidence_aggregation
from .detection.zoo import detection_predictor
from .formula.zoo import formula_predictor
from .kie_predictor import KIEPredictor
from .layout.zoo import layout_predictor
from .predictor import OCRPredictor
from .recognition.zoo import recognition_predictor
from .table_structure.zoo import table_predictor

__all__ = ["ocr_predictor", "kie_predictor"]


def _predictor(
    det_arch: Any,
    reco_arch: Any,
    pretrained: bool,
    pretrained_backbone: bool = True,
    assume_straight_pages: bool = True,
    preserve_aspect_ratio: bool = True,
    symmetric_pad: bool = True,
    det_bs: int = 2,
    reco_bs: int = 128,
    detect_orientation: bool = False,
    straighten_pages: bool = False,
    detect_language: bool = False,
    detect_layout: bool = False,
    layout_arch: Any = "lw_detr_s",
    ignore_regions: list[str] | None = None,
    detect_tables: bool = False,
    detect_formulas: bool = False,
    confidence_aggregation: ConfidenceAggregation | None = None,
    **kwargs,
) -> OCRPredictor:
    if confidence_aggregation is not None:
        _resolve_confidence_aggregation(confidence_aggregation)

    det_predictor = detection_predictor(
        det_arch,
        pretrained=pretrained,
        pretrained_backbone=pretrained_backbone,
        batch_size=det_bs,
        assume_straight_pages=assume_straight_pages,
        preserve_aspect_ratio=preserve_aspect_ratio,
        symmetric_pad=symmetric_pad,
    )

    reco_predictor = recognition_predictor(
        reco_arch,
        pretrained=pretrained,
        pretrained_backbone=pretrained_backbone,
        batch_size=reco_bs,
        confidence_aggregation=confidence_aggregation,
    )

    layout_pred = (
        layout_predictor(
            layout_arch,
            pretrained=pretrained,
            assume_straight_pages=assume_straight_pages,
            preserve_aspect_ratio=preserve_aspect_ratio,
            symmetric_pad=symmetric_pad,
            batch_size=det_bs,
        )
        if (detect_layout or detect_tables or detect_formulas)
        else None
    )

    table_pred = (
        table_predictor(
            "tablecenternet",
            pretrained=pretrained,
            assume_straight_pages=assume_straight_pages,
            preserve_aspect_ratio=preserve_aspect_ratio,
            symmetric_pad=symmetric_pad,
            batch_size=det_bs,
        )
        if detect_tables
        else None
    )

    formula_pred = (
        formula_predictor(
            "formulanet",
            pretrained=pretrained,
            pretrained_backbone=pretrained_backbone,
        )
        if detect_formulas
        else None
    )

    return OCRPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=assume_straight_pages,
        preserve_aspect_ratio=preserve_aspect_ratio,
        symmetric_pad=symmetric_pad,
        detect_orientation=detect_orientation,
        straighten_pages=straighten_pages,
        detect_language=detect_language,
        layout_predictor=layout_pred,
        table_predictor=table_pred,
        formula_predictor=formula_pred,
        ignore_regions=ignore_regions,
        **kwargs,
    )


def ocr_predictor(
    det_arch: Any = "fast_base",
    reco_arch: Any = "crnn_vgg16_bn",
    pretrained: bool = False,
    pretrained_backbone: bool = True,
    assume_straight_pages: bool = True,
    preserve_aspect_ratio: bool = True,
    symmetric_pad: bool = True,
    export_as_straight_boxes: bool = False,
    detect_orientation: bool = False,
    straighten_pages: bool = False,
    detect_language: bool = False,
    detect_layout: bool = False,
    layout_arch: Any = "lw_detr_s",
    ignore_regions: list[str] | None = None,
    detect_tables: bool = False,
    detect_formulas: bool = False,
    confidence_aggregation: ConfidenceAggregation | None = None,
    **kwargs: Any,
) -> OCRPredictor:
    return _predictor(
        det_arch,
        reco_arch,
        pretrained,
        pretrained_backbone=pretrained_backbone,
        assume_straight_pages=assume_straight_pages,
        preserve_aspect_ratio=preserve_aspect_ratio,
        symmetric_pad=symmetric_pad,
        export_as_straight_boxes=export_as_straight_boxes,
        detect_orientation=detect_orientation,
        straighten_pages=straighten_pages,
        detect_language=detect_language,
        detect_layout=detect_layout,
        layout_arch=layout_arch,
        detect_tables=detect_tables,
        detect_formulas=detect_formulas,
        ignore_regions=ignore_regions,
        confidence_aggregation=confidence_aggregation,
        **kwargs,
    )


def _kie_predictor(
    det_arch: Any,
    reco_arch: Any,
    pretrained: bool,
    pretrained_backbone: bool = True,
    assume_straight_pages: bool = True,
    preserve_aspect_ratio: bool = True,
    symmetric_pad: bool = True,
    det_bs: int = 2,
    reco_bs: int = 128,
    detect_orientation: bool = False,
    straighten_pages: bool = False,
    detect_language: bool = False,
    detect_layout: bool = False,
    layout_arch: Any = "lw_detr_s",
    ignore_regions: list[str] | None = None,
    confidence_aggregation: ConfidenceAggregation | None = None,
    **kwargs,
) -> KIEPredictor:
    if confidence_aggregation is not None:
        _resolve_confidence_aggregation(confidence_aggregation)

    det_predictor = detection_predictor(
        det_arch,
        pretrained=pretrained,
        pretrained_backbone=pretrained_backbone,
        batch_size=det_bs,
        assume_straight_pages=assume_straight_pages,
        preserve_aspect_ratio=preserve_aspect_ratio,
        symmetric_pad=symmetric_pad,
    )

    reco_predictor = recognition_predictor(
        reco_arch,
        pretrained=pretrained,
        pretrained_backbone=pretrained_backbone,
        batch_size=reco_bs,
        confidence_aggregation=confidence_aggregation,
    )

    layout_pred = (
        layout_predictor(
            layout_arch,
            pretrained=pretrained,
            assume_straight_pages=assume_straight_pages,
            preserve_aspect_ratio=preserve_aspect_ratio,
            symmetric_pad=symmetric_pad,
            batch_size=det_bs,
        )
        if detect_layout
        else None
    )

    return KIEPredictor(
        det_predictor,
        reco_predictor,
        assume_straight_pages=assume_straight_pages,
        preserve_aspect_ratio=preserve_aspect_ratio,
        symmetric_pad=symmetric_pad,
        detect_orientation=detect_orientation,
        straighten_pages=straighten_pages,
        detect_language=detect_language,
        layout_predictor=layout_pred,
        ignore_regions=ignore_regions,
        **kwargs,
    )


def kie_predictor(
    det_arch: Any = "fast_base",
    reco_arch: Any = "crnn_vgg16_bn",
    pretrained: bool = False,
    pretrained_backbone: bool = True,
    assume_straight_pages: bool = True,
    preserve_aspect_ratio: bool = True,
    symmetric_pad: bool = True,
    export_as_straight_boxes: bool = False,
    detect_orientation: bool = False,
    straighten_pages: bool = False,
    detect_language: bool = False,
    detect_layout: bool = False,
    layout_arch: Any = "lw_detr_s",
    ignore_regions: list[str] | None = None,
    confidence_aggregation: ConfidenceAggregation | None = None,
    **kwargs: Any,
) -> KIEPredictor:
    return _kie_predictor(
        det_arch,
        reco_arch,
        pretrained,
        pretrained_backbone=pretrained_backbone,
        assume_straight_pages=assume_straight_pages,
        preserve_aspect_ratio=preserve_aspect_ratio,
        symmetric_pad=symmetric_pad,
        export_as_straight_boxes=export_as_straight_boxes,
        detect_orientation=detect_orientation,
        straighten_pages=straighten_pages,
        detect_language=detect_language,
        detect_layout=detect_layout,
        layout_arch=layout_arch,
        ignore_regions=ignore_regions,
        confidence_aggregation=confidence_aggregation,
        **kwargs,
    )
