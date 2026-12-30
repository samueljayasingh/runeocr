from collections.abc import Collection
from typing import Any

from runeocr.engine.io.elements import Document, KIEDocument
from runeocr.engine.models.builder import KIEDocumentBuilder

from ..classification.predictor import OrientationPredictor
from ..predictor.base import _OCRPredictor

__all__ = ["_KIEPredictor"]


class _KIEPredictor(_OCRPredictor):
    crop_orientation_predictor: OrientationPredictor | None
    page_orientation_predictor: OrientationPredictor | None
    _document_cls: type[Document] = KIEDocument

    def __init__(
        self,
        assume_straight_pages: bool = True,
        straighten_pages: bool = False,
        preserve_aspect_ratio: bool = True,
        symmetric_pad: bool = True,
        detect_orientation: bool = False,
        ignore_regions: Collection[str] | None = None,
        preserve_original_coords: bool = False,
        page_chunk_size: int = 32,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            assume_straight_pages,
            straighten_pages,
            preserve_aspect_ratio,
            symmetric_pad,
            detect_orientation,
            ignore_regions,
            preserve_original_coords=preserve_original_coords,
            page_chunk_size=page_chunk_size,
            **kwargs,
        )

        kwargs.pop("disable_page_orientation", None)
        kwargs.pop("disable_crop_orientation", None)

        self.doc_builder: KIEDocumentBuilder = KIEDocumentBuilder(**kwargs)
