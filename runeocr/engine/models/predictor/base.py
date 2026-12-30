import logging
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from typing import Any, Literal, TypeAlias

import numpy as np

from runeocr.engine.io.elements import Document, KIEPage, Page
from runeocr.engine.io.sources import PageSource, _UnreadablePage
from runeocr.engine.models.builder import DocumentBuilder
from runeocr.engine.utils.geometry import (
    extract_crops,
    extract_rcrops,
    remove_image_padding,
    rotate_image,
    straighten_page,
)
from runeocr.engine.utils.multithreading import prefetch_chunks

from .._utils import estimate_orientation, mask_boxes, rectify_crops, rectify_loc_preds
from ..classification import crop_orientation_predictor, page_orientation_predictor
from ..classification.predictor import OrientationPredictor
from ..detection.predictor import DetectionPredictor

__all__ = ["_OCRPredictor"]

logger = logging.getLogger(__name__)

OnPageError: TypeAlias = Literal["raise", "skip"] | Callable[[int, Exception], Any]


def _check_on_error(on_error: Any) -> None:
    if not (on_error in ("raise", "skip") or callable(on_error)):
        raise ValueError(f"`on_error` must be 'raise', 'skip' or a callable, got {on_error!r}")


class _OCRPredictor:
    crop_orientation_predictor: OrientationPredictor | None
    det_predictor: DetectionPredictor
    page_orientation_predictor: OrientationPredictor | None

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
        if page_chunk_size < 1:
            raise ValueError("`page_chunk_size` must be a positive integer")
        self.page_chunk_size = page_chunk_size
        self.assume_straight_pages = assume_straight_pages
        self.straighten_pages = straighten_pages
        self.preserve_original_coords = preserve_original_coords
        self._page_orientation_disabled = kwargs.pop("disable_page_orientation", False)
        self._crop_orientation_disabled = kwargs.pop("disable_crop_orientation", False)
        self.crop_orientation_predictor = (
            None
            if assume_straight_pages
            else crop_orientation_predictor(pretrained=True, disabled=self._crop_orientation_disabled)
        )
        self.page_orientation_predictor = (
            page_orientation_predictor(pretrained=True, disabled=self._page_orientation_disabled)
            if detect_orientation or straighten_pages or not assume_straight_pages
            else None
        )
        self.doc_builder = DocumentBuilder(**kwargs)

        self.preserve_aspect_ratio = preserve_aspect_ratio
        self.symmetric_pad = symmetric_pad

        self.ignore_regions = ignore_regions

        self.hooks: list[Callable] = []

    _document_cls: type[Document] = Document

    def _predict_pages(self, pages: list[np.ndarray], **kwargs: Any) -> Document:
        raise NotImplementedError

    def _run(
        self,
        pages: Sequence[np.ndarray] | Iterable[np.ndarray],
        on_error: OnPageError = "raise",
        **kwargs: Any,
    ) -> Document:
        _check_on_error(on_error)
        if isinstance(pages, (list, tuple, np.ndarray)):
            return self._predict_pages(list(pages), **kwargs)
        return self._document_cls(pages=list(self.stream(pages, on_error=on_error, **kwargs)))  # type: ignore[arg-type]

    @staticmethod
    def _skip_page(on_error: OnPageError, page_idx: int, error: Exception) -> None:
        if callable(on_error):
            on_error(page_idx, error)
        else:
            logger.warning(f"Skipping the page at index {page_idx} of the input, which cannot be read: {error}")

    def stream(
        self,
        pages: Sequence[np.ndarray] | Iterable[np.ndarray],
        page_chunk_size: int | None = None,
        prefetch_pages: bool = True,
        on_error: OnPageError = "raise",
        **kwargs: Any,
    ) -> Iterator[Page | KIEPage]:
        _check_on_error(on_error)
        chunk_size = self.page_chunk_size if page_chunk_size is None else page_chunk_size
        source = pages if isinstance(pages, PageSource) else None
        inputs: Iterable[Any] = pages if source is None else source._iter_indices(range(len(source)), skip_errors=True)
        chunks = prefetch_chunks(inputs, chunk_size, enabled=prefetch_pages)
        offset = 0
        try:
            for chunk in chunks:
                images = [item for item in chunk if not isinstance(item, _UnreadablePage)]
                predicted = iter(self._predict_pages(images, **kwargs).pages if images else [])
                for local_idx, item in enumerate(chunk):
                    page_idx = offset + local_idx
                    if isinstance(item, _UnreadablePage):
                        if on_error == "raise":
                            raise item.error
                        self._skip_page(on_error, page_idx, item.error)
                        continue
                    page = next(predicted)
                    page.page_idx = page_idx
                    if source is not None and page.page is item:
                        ref = source._page_ref(page_idx)
                        if ref is not None:
                            page.page = ref
                    yield page
                offset += len(chunk)
        finally:
            chunks.close()

    def _general_page_orientations(
        self,
        pages: list[np.ndarray],
    ) -> list[tuple[int, float]]:
        _, classes, probs = zip(self.page_orientation_predictor(pages))  # type: ignore[misc]
        page_orientations = [
            (orientation, prob)
            for page_classes, page_probs in zip(classes, probs)
            for orientation, prob in zip(page_classes, page_probs)
        ]
        return page_orientations

    def _get_orientations(
        self, pages: list[np.ndarray], seg_maps: list[np.ndarray]
    ) -> tuple[list[tuple[int, float]], list[int]]:
        general_pages_orientations = self._general_page_orientations(pages)
        origin_page_orientations = [
            estimate_orientation(seq_map, general_orientation)
            for seq_map, general_orientation in zip(seg_maps, general_pages_orientations)
        ]
        return general_pages_orientations, origin_page_orientations

    def _masked_classes(self) -> set[str]:
        classes = set(self.ignore_regions or ())
        if getattr(self, "formula_predictor", None) is not None:
            classes.add(getattr(self, "formula_class_name", "Formula"))
        return classes

    def _mask_regions(
        self,
        pages: list[np.ndarray],
        regions: list[dict[str, Any]] | None,
        fill_value: int = 0,
    ) -> list[np.ndarray]:
        masked_classes = self._masked_classes()
        if regions is None or not masked_classes:
            return pages

        out_pages: list[np.ndarray] = []
        for page, region in zip(pages, regions):
            if region is None:
                out_pages.append(page)
                continue
            boxes = np.asarray(region["boxes"], dtype=np.float32)
            keep = np.array([name in masked_classes for name in region["class_names"]], dtype=bool)
            out_pages.append(mask_boxes(page, boxes[keep], fill_value=fill_value) if keep.any() else page)

        return out_pages

    def _straighten_pages(
        self,
        pages: list[np.ndarray],
        seg_maps: list[np.ndarray],
        general_pages_orientations: list[tuple[int, float]] | None = None,
        origin_pages_orientations: list[int] | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        general_pages_orientations = (
            general_pages_orientations if general_pages_orientations else self._general_page_orientations(pages)
        )
        origin_pages_orientations = (
            origin_pages_orientations
            if origin_pages_orientations
            else [
                estimate_orientation(seq_map, general_orientation)
                for seq_map, general_orientation in zip(seg_maps, general_pages_orientations)
            ]
        )
        if not self.preserve_original_coords:
            return [
                remove_image_padding(rotate_image(page, angle, expand=page.shape[0] != page.shape[1]))
                for page, angle in zip(pages, origin_pages_orientations)
            ], []

        m_invs = []
        out = []
        for page, angle in zip(pages, origin_pages_orientations):
            straightened, m_inv = straighten_page(page, angle)
            m_invs.append(m_inv)
            out.append(straightened)
        return out, m_invs

    def _detect_straightened(
        self,
        loc_preds: list[Any],
        orig_pages: list[np.ndarray],
        pages: list[np.ndarray],
        det_pages: list[np.ndarray],
        **kwargs: Any,
    ) -> list[Any]:
        out = list(loc_preds)
        changed = [
            idx
            for idx, (orig, page, det_page) in enumerate(zip(orig_pages, pages, det_pages))
            if det_page is not page or orig.shape != page.shape or not np.array_equal(orig, page)
        ]
        if changed:
            for idx, pred in zip(changed, self.det_predictor([det_pages[idx] for idx in changed], **kwargs)):
                out[idx] = pred
        return out

    @staticmethod
    def _generate_crops(
        pages: list[np.ndarray],
        loc_preds: list[np.ndarray],
        assume_straight_pages: bool = False,
        assume_horizontal: bool = False,
    ) -> list[list[np.ndarray]]:
        if assume_straight_pages:
            crops = [extract_crops(page, _boxes[:, :4]) for page, _boxes in zip(pages, loc_preds)]
        else:
            crops = [
                extract_rcrops(page, _boxes[:, :4], assume_horizontal=assume_horizontal)
                for page, _boxes in zip(pages, loc_preds)
            ]
        return crops

    @staticmethod
    def _prepare_crops(
        pages: list[np.ndarray],
        loc_preds: list[np.ndarray],
        objectness_scores: list[np.ndarray],
        assume_straight_pages: bool = False,
        assume_horizontal: bool = False,
    ) -> tuple[list[list[np.ndarray]], list[np.ndarray], list[np.ndarray]]:
        crops = _OCRPredictor._generate_crops(pages, loc_preds, assume_straight_pages, assume_horizontal)

        is_kept = [[all(s > 0 for s in crop.shape) for crop in page_crops] for page_crops in crops]
        crops = [
            [crop for crop, _kept in zip(page_crops, page_kept) if _kept]
            for page_crops, page_kept in zip(crops, is_kept)
        ]
        loc_preds = [_boxes[_kept] for _boxes, _kept in zip(loc_preds, is_kept)]
        objectness_scores = [_scores[_kept] for _scores, _kept in zip(objectness_scores, is_kept)]

        return crops, loc_preds, objectness_scores

    def _rectify_crops(
        self,
        crops: list[list[np.ndarray]],
        loc_preds: list[np.ndarray],
    ) -> tuple[list[list[np.ndarray]], list[np.ndarray], list[tuple[int, float]]]:
        page_counts = [len(page_crops) for page_crops in crops]
        flat_crops = [crop for page_crops in crops for crop in page_crops]
        flat_orientations, flat_classes, flat_probs = self.crop_orientation_predictor(flat_crops)  # type: ignore[misc]
        _bounds = np.cumsum([0, *page_counts])
        orientations = [flat_orientations[start:end] for start, end in zip(_bounds[:-1], _bounds[1:])]
        rect_crops = [rectify_crops(page_crops, orientation) for page_crops, orientation in zip(crops, orientations)]
        rect_loc_preds = [
            rectify_loc_preds(page_loc_preds, orientation) if len(page_loc_preds) > 0 else page_loc_preds
            for page_loc_preds, orientation in zip(loc_preds, orientations)
        ]
        crop_orientations = [(orientation, prob) for orientation, prob in zip(flat_classes, flat_probs)]
        return rect_crops, rect_loc_preds, crop_orientations  # type: ignore[return-value]

    @staticmethod
    def _process_predictions(
        loc_preds: list[np.ndarray],
        word_preds: list[tuple[str, float]],
        crop_orientations: list[dict[str, Any]],
    ) -> tuple[list[np.ndarray], list[list[tuple[str, float]]], list[list[dict[str, Any]]]]:
        text_preds = []
        crop_orientation_preds = []
        if len(loc_preds) > 0:
            _idx = 0
            for page_boxes in loc_preds:
                text_preds.append(word_preds[_idx : _idx + page_boxes.shape[0]])
                crop_orientation_preds.append(crop_orientations[_idx : _idx + page_boxes.shape[0]])
                _idx += page_boxes.shape[0]

        return loc_preds, text_preds, crop_orientation_preds

    @staticmethod
    def _remap_geometry(obj: Any, m_inv: np.ndarray, sw: int, sh: int, oh: int, ow: int) -> None:
        pts = np.asarray(obj.geometry, dtype=np.float64).reshape(-1, 2)
        was_straight = pts.shape[0] == 2
        if was_straight:
            (x0, y0), (x1, y1) = pts
            pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
        pts[:, 0] *= sw
        pts[:, 1] *= sh
        homo = np.column_stack([pts, np.ones(len(pts))])
        orig = (homo @ m_inv.T)[:, :2]
        orig[:, 0] = orig[:, 0].clip(0, ow - 1) / ow
        orig[:, 1] = orig[:, 1].clip(0, oh - 1) / oh
        if was_straight:
            obj.geometry = (
                (float(orig[:, 0].min()), float(orig[:, 1].min())),
                (float(orig[:, 0].max()), float(orig[:, 1].max())),
            )
        else:
            obj.geometry = tuple(tuple(r) for r in orig.tolist())

    def _remap_to_original_coords(
        self,
        out: Document,
        orig_shapes: list[tuple[int, int]],
        straight_shapes: list[tuple[int, int]],
        m_invs: list[np.ndarray],
        orig_pages: list[np.ndarray] | None = None,
    ) -> Document:
        for pidx, (page, m_inv) in enumerate(zip(out.pages, m_invs)):
            sh, sw = straight_shapes[pidx]
            oh, ow = orig_shapes[pidx]

            if isinstance(page, KIEPage):
                for preds in page.predictions.values():
                    for pred in preds:
                        self._remap_geometry(pred, m_inv, sw, sh, oh, ow)
                for region in page.layout:
                    self._remap_geometry(region, m_inv, sw, sh, oh, ow)
            else:
                for block in page.blocks:
                    self._remap_geometry(block, m_inv, sw, sh, oh, ow)
                    for artefact in block.artefacts:
                        self._remap_geometry(artefact, m_inv, sw, sh, oh, ow)
                    for line in block.lines:
                        self._remap_geometry(line, m_inv, sw, sh, oh, ow)
                        for word in line.words:
                            self._remap_geometry(word, m_inv, sw, sh, oh, ow)
                for region in page.layout:
                    self._remap_geometry(region, m_inv, sw, sh, oh, ow)
                for table in page.tables:
                    self._remap_geometry(table, m_inv, sw, sh, oh, ow)
                    for cell in table.cells:
                        self._remap_geometry(cell, m_inv, sw, sh, oh, ow)
                for formula in page.formulas:
                    self._remap_geometry(formula, m_inv, sw, sh, oh, ow)

            if orig_pages is not None:
                out.pages[pidx].page = orig_pages[pidx]
                out.pages[pidx].dimensions = orig_shapes[pidx]

        return out

    def add_hook(self, hook: Callable) -> None:
        self.hooks.append(hook)

    def _apply_hooks(
        self, loc_preds: list[np.ndarray], objectness_scores: list[np.ndarray]
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        if not self.hooks:
            return loc_preds, objectness_scores
        hooked_preds: Any = list(loc_preds)
        for hook in self.hooks:
            hooked_preds = hook(hooked_preds)
        return self._align_hook_output(loc_preds, hooked_preds, objectness_scores)

    @staticmethod
    def _align_hook_output(
        loc_preds: list[np.ndarray], hooked_preds: Any, objectness_scores: list[np.ndarray]
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        if not isinstance(hooked_preds, (list, tuple)) or len(hooked_preds) != len(loc_preds):
            received = type(hooked_preds).__name__
            if isinstance(hooked_preds, (list, tuple)):
                received += f" of length {len(hooked_preds)}"
            raise ValueError(
                f"hooks must return one array of boxes per page: expected a list of {len(loc_preds)} arrays, "
                f"got a {received}"
            )

        out_preds: list[np.ndarray] = []
        out_scores: list[np.ndarray] = []
        for page_idx, (boxes, new_boxes, scores) in enumerate(zip(loc_preds, hooked_preds, objectness_scores)):
            new_boxes = np.asarray(new_boxes, dtype=boxes.dtype)
            if new_boxes.size == 0:
                new_boxes = new_boxes.reshape((0, *boxes.shape[1:]))
            if new_boxes.shape[1:] != boxes.shape[1:]:
                raise ValueError(
                    "hooks must keep the format of the boxes: expected an array of shape "
                    f"(N, {', '.join(map(str, boxes.shape[1:]))}) for page {page_idx}, got {new_boxes.shape}"
                )

            if new_boxes.shape == boxes.shape and np.array_equal(new_boxes, boxes):
                new_scores = scores
            elif len(new_boxes) == 0:
                new_scores = scores[:0]
            elif len(boxes) == 0:
                new_scores = np.ones(len(new_boxes), dtype=scores.dtype)
            else:
                ref = boxes.reshape(len(boxes), -1)
                flat = new_boxes.reshape(len(new_boxes), -1)
                idcs = np.concatenate([
                    np.abs(flat[start : start + 256, None, :] - ref[None, :, :]).sum(-1).argmin(axis=1)
                    for start in range(0, len(flat), 256)
                ])
                new_scores = scores[idcs]

            out_preds.append(new_boxes)
            out_scores.append(new_scores)

        return out_preds, out_scores
