from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from runeocr.engine.io.elements import Document
from runeocr.engine.models._utils import get_language
from runeocr.engine.models.detection.predictor import DetectionPredictor
from runeocr.engine.models.formula.predictor import FormulaPredictor
from runeocr.engine.models.layout.predictor import LayoutPredictor
from runeocr.engine.models.recognition.predictor import RecognitionPredictor
from runeocr.engine.models.table_structure.predictor import TablePredictor
from runeocr.engine.utils.geometry import detach_scores

from .base import _OCRPredictor

__all__ = ["OCRPredictor"]


class OCRPredictor(nn.Module, _OCRPredictor):
    def __init__(
        self,
        det_predictor: DetectionPredictor,
        reco_predictor: RecognitionPredictor,
        assume_straight_pages: bool = True,
        straighten_pages: bool = False,
        preserve_aspect_ratio: bool = True,
        symmetric_pad: bool = True,
        detect_orientation: bool = False,
        detect_language: bool = False,
        preserve_original_coords: bool = False,
        layout_predictor: LayoutPredictor | None = None,
        table_predictor: TablePredictor | None = None,
        formula_predictor: FormulaPredictor | None = None,
        **kwargs: Any,
    ) -> None:
        nn.Module.__init__(self)
        self.det_predictor = det_predictor.eval()
        self.reco_predictor = reco_predictor.eval()
        _OCRPredictor.__init__(
            self,
            assume_straight_pages,
            straighten_pages,
            preserve_aspect_ratio,
            symmetric_pad,
            detect_orientation,
            preserve_original_coords=preserve_original_coords,
            **kwargs,
        )
        self.detect_orientation = detect_orientation
        self.detect_language = detect_language
        self.layout_predictor = layout_predictor.eval() if layout_predictor is not None else None
        self.table_predictor = table_predictor.eval() if table_predictor is not None else None
        self.table_class_name = "Table"
        if self.table_predictor is not None and self.layout_predictor is None:
            raise ValueError(
                "`table_predictor` requires a `layout_predictor`: tables are located with the layout model, "
                "cropped, and then passed to the table model."
            )
        self.formula_predictor = formula_predictor.eval() if formula_predictor is not None else None
        self.formula_class_name = "Formula"
        if self.formula_predictor is not None and self.layout_predictor is None:
            raise ValueError(
                "`formula_predictor` requires a `layout_predictor`: formulas are located with the layout model, "
                "cropped, and then passed to the formula model."
            )

    @torch.inference_mode()
    def forward(
        self,
        pages: Sequence[np.ndarray] | Iterable[np.ndarray],
        **kwargs: Any,
    ) -> Document:
        return self._run(pages, **kwargs)

    @torch.inference_mode()
    def _predict_pages(
        self,
        pages: list[np.ndarray],
        **kwargs: Any,
    ) -> Document:
        if len(pages) == 0:
            return Document(pages=[])

        if any(page.ndim != 3 for page in pages):
            raise ValueError("incorrect input shape: all pages are expected to be multi-channel 2D images.")

        origin_page_shapes = [page.shape[:2] for page in pages]

        if not self.straighten_pages:
            regions = self.layout_predictor(pages, **kwargs) if self.layout_predictor is not None else None
            det_pages = self._mask_regions(pages, regions)
        else:
            det_pages = pages

        if self.detect_orientation or self.straighten_pages:
            loc_preds, out_maps = self.det_predictor(det_pages, return_maps=True, **kwargs)
            bin_thresh = getattr(self.det_predictor.model.postprocessor, "bin_thresh")
            seg_maps = [((out_map > bin_thresh).astype(np.uint8) * 255) for out_map in out_maps]
        else:
            loc_preds = self.det_predictor(det_pages, **kwargs)

        if self.detect_orientation:
            general_pages_orientations, origin_pages_orientations = self._get_orientations(pages, seg_maps)
            orientations = [
                {"value": orientation_page, "confidence": None} for orientation_page in origin_pages_orientations
            ]
        else:
            orientations = None
            general_pages_orientations = None
            origin_pages_orientations = None
        if self.straighten_pages:
            _orig_shapes = origin_page_shapes
            _orig_pages = list(pages)
            pages, m_invs = self._straighten_pages(
                pages, seg_maps, general_pages_orientations, origin_pages_orientations
            )
            origin_page_shapes = [page.shape[:2] for page in pages]
            _straight_shapes = origin_page_shapes

            regions = self.layout_predictor(pages, **kwargs) if self.layout_predictor is not None else None
            det_pages = self._mask_regions(pages, regions)

            loc_preds = self._detect_straightened(loc_preds, _orig_pages, pages, det_pages, **kwargs)

        assert all(len(loc_pred) == 1 for loc_pred in loc_preds), (
            "Detection Model in ocr_predictor should output only one class"
        )

        loc_preds = [list(loc_pred.values())[0] for loc_pred in loc_preds]
        loc_preds, objectness_scores = detach_scores(loc_preds)

        loc_preds, objectness_scores = self._apply_hooks(loc_preds, objectness_scores)

        crops, loc_preds, objectness_scores = self._prepare_crops(
            pages,
            loc_preds,
            objectness_scores,
            assume_straight_pages=self.assume_straight_pages,
            assume_horizontal=self._page_orientation_disabled,
        )

        crop_orientations: Any = []
        if not self.assume_straight_pages:
            crops, loc_preds, _crop_orientations = self._rectify_crops(crops, loc_preds)
            crop_orientations = [
                {"value": orientation[0], "confidence": orientation[1]} for orientation in _crop_orientations
            ]

        word_preds = self.reco_predictor([crop for page_crops in crops for crop in page_crops], **kwargs)
        if not crop_orientations:
            crop_orientations = [{"value": 0, "confidence": None} for _ in word_preds]

        boxes, text_preds, crop_orientations = self._process_predictions(loc_preds, word_preds, crop_orientations)

        if self.detect_language:
            languages = [get_language(" ".join([item[0] for item in text_pred])) for text_pred in text_preds]
            languages_dict = [{"value": lang[0], "confidence": lang[1]} for lang in languages]
        else:
            languages_dict = None

        tables = (
            self.table_predictor.predict_regions(pages, regions, boxes, self.table_class_name, **kwargs)
            if self.table_predictor is not None and regions is not None
            else None
        )
        formulas = (
            self.formula_predictor.predict_regions(pages, regions, self.formula_class_name, **kwargs)
            if self.formula_predictor is not None and regions is not None
            else None
        )

        out = self.doc_builder(
            pages,
            boxes,
            objectness_scores,
            text_preds,
            origin_page_shapes,
            crop_orientations,
            orientations,
            languages_dict,
            regions,
            tables,
            formulas,
        )

        if self.straighten_pages and self.preserve_original_coords:
            out = self._remap_to_original_coords(out, _orig_shapes, _straight_shapes, m_invs, _orig_pages)
        return out
