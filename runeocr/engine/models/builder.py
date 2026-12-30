import bisect
import statistics
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fclusterdata

from runeocr.engine.io.elements import (
    Block,
    Document,
    Formula,
    KIEDocument,
    KIEPage,
    LayoutElement,
    Line,
    Page,
    Prediction,
    Table,
    TableCell,
    Word,
)
from runeocr.engine.models.table_structure.grid import assemble_page_table
from runeocr.engine.utils.geometry import (
    estimate_page_angle,
    resolve_enclosing_bbox,
    resolve_enclosing_rbbox,
    rotate_boxes,
)
from runeocr.engine.utils.repr import NestedObject

__all__ = ["DocumentBuilder"]

_BODY_WORD_HEIGHT = 0.02
_ROW_DISTANCE_WEIGHT = 0.02


class DocumentBuilder(NestedObject):
    def __init__(
        self,
        resolve_lines: bool = True,
        resolve_blocks: bool = False,
        paragraph_break: float = 0.035,
        export_as_straight_boxes: bool = False,
        keep_reading_order: bool = False,
    ) -> None:
        self.resolve_lines = resolve_lines
        self.resolve_blocks = resolve_blocks
        self.paragraph_break = paragraph_break
        self.export_as_straight_boxes = export_as_straight_boxes
        self.keep_reading_order = keep_reading_order

    @staticmethod
    def _sort_boxes(boxes: np.ndarray, shape: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
        if boxes.ndim == 3:
            height, width = shape if shape is not None else (1024, 1024)
            scale = np.array([width, height], dtype=boxes.dtype)
            angle = estimate_page_angle(boxes * scale)
            rotated = rotate_boxes(
                loc_preds=boxes,
                angle=-angle,
                orig_shape=(height, width),
                min_angle=1.0,
            )
            if abs(angle) >= 1.0:
                edges = (boxes[:, 1] - boxes[:, 0]) * scale
                own_angle = np.rad2deg(np.arctan2(-edges[:, 1], edges[:, 0]))
                keep = np.abs(own_angle) < abs(angle) / 2
                if keep.any():
                    centers = boxes.mean(axis=1, keepdims=True)
                    new_centers = rotated.mean(axis=1, keepdims=True)
                    rotated[keep] = boxes[keep] - centers[keep] + new_centers[keep]
            boxes = np.concatenate((rotated.min(1), rotated.max(1)), -1)
        med_height = float(np.median(boxes[:, 3] - boxes[:, 1]))
        if not np.isfinite(med_height) or med_height <= 0:
            med_height = 1.0
        return (boxes[:, 0] + 2 * boxes[:, 3] / med_height).argsort(), boxes

    def _resolve_sub_lines(
        self,
        boxes: np.ndarray,
        word_idcs: list[int],
        break_dist: float | None = None,
        word_regions: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> list[list[int]]:
        break_dist = self.paragraph_break if break_dist is None else break_dist
        groups, coverage = word_regions if word_regions is not None else (None, None)
        lines: list[list[int]] = []
        right, region, prev = 0.0, -1, -1
        for idx in [word_idcs[i] for i in boxes[word_idcs, 0].argsort().tolist()]:
            box_region = -1 if groups is None else int(groups[idx])
            if (
                not lines
                or not boxes[idx, 0] - right < break_dist
                or (
                    coverage is not None
                    and box_region >= 0
                    and region >= 0
                    and box_region != region
                    and coverage[idx, region] < 0.5
                    and coverage[prev, box_region] < 0.5
                )
            ):
                lines.append([])
                right, region = boxes[idx, 2], -1
            lines[-1].append(idx)
            right = max(right, boxes[idx, 2])
            region = box_region if region < 0 else region
            prev = idx
        return lines

    @staticmethod
    def _word_regions(
        boxes: np.ndarray,
        region_geoms: list[Any],
        region_labels: list[str],
        shape: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        from runeocr.engine.models.reading_order.base import (
            _box_areas,
            _covering_regions,
            _pairwise_overlaps,
            _region_groups,
            _to_boxes,
            deskew_reading_geometries,
        )

        if len(region_geoms) == 0 or boxes.shape[0] == 0:
            return None
        word_geoms: Any = boxes
        if boxes.ndim == 3:
            word_geoms, region_geoms = deskew_reading_geometries(
                list(boxes), region_geoms, page_shape=shape, angle_geoms=list(boxes)
            )
        regions, words = _to_boxes(region_geoms), _to_boxes(word_geoms)
        groups = np.asarray(_region_groups(regions, region_labels))
        covering = np.asarray(_covering_regions(words, regions, 0.5, region_labels))
        inter_w, inter_h = _pairwise_overlaps(words, regions)
        x_cov = inter_w / np.clip(words[:, 2:3] - words[:, 0:1], 1e-9, None)
        y_cov = inter_h / np.clip(words[:, 3:4] - words[:, 1:2], 1e-9, None)
        uncovered = np.flatnonzero(covering < 0)
        if (
            uncovered.size > 0
        ):
            holding = (x_cov[uncovered] >= 0.9) & (y_cov[uncovered] >= 0.3)
            smallest = np.where(holding, _box_areas(regions)[None, :], np.inf).argmin(axis=1)
            covering[uncovered] = np.where(holding.any(axis=1), smallest, -1)
        coverage = np.zeros((words.shape[0], regions.shape[0]))
        np.maximum.at(coverage.T, groups, (x_cov * y_cov).T)
        return np.where(covering >= 0, groups[covering], -1), coverage

    @staticmethod
    def _resolve_rows(boxes: np.ndarray, idxs: np.ndarray, y_med: float) -> list[list[int]]:
        if not y_med > 0:
            return [[idx] for idx in idxs.tolist()]
        lefts, rights = boxes[:, 0].tolist(), boxes[:, 2].tolist()
        centers = ((boxes[:, 1] + boxes[:, 3]) / 2).tolist()
        heights = (boxes[:, 3] - boxes[:, 1]).tolist()
        row_lefts: list[list[float]] = []
        row_boxes: list[list[int]] = []
        spans: list[list[float]] = []

        def _stacked(idx: int, other: int, median: float) -> bool:
            overlap = min(rights[idx], rights[other]) - max(lefts[idx], lefts[other])
            return (
                overlap >= 0.5 * min(rights[idx] - lefts[idx], rights[other] - lefts[other])
                and abs(centers[idx] - centers[other]) >= y_med / 2
                and abs(centers[other] - median) < y_med / 2
                and min(heights[idx], heights[other]) >= 0.75 * y_med
            )

        def _best_row(idx: int, rows: list[int]) -> int:
            center, left, right = centers[idx], lefts[idx], rights[idx]
            best, best_key = -1, (float("inf"), float("inf"))
            for row in rows:
                if spans[row][0] >= center + y_med / 2 or spans[row][1] <= center - y_med / 2 or not row_boxes[row]:
                    continue
                pos = bisect.bisect_left(row_lefts[row], left)
                nearest = sorted(
                    (max(lefts[other] - right, left - rights[other], 0.0), other)
                    for other in row_boxes[row][max(pos - 3, 0) : pos + 3]
                )[:3]
                median = statistics.median(centers[other] for _, other in nearest)
                stacked = [_stacked(idx, other, median) for _, other in nearest]
                if any(stacked) and all(dist >= y_med for (dist, _), flag in zip(nearest, stacked) if not flag):
                    continue
                offset = abs(median - center)
                key = (offset + _ROW_DISTANCE_WEIGHT * nearest[0][0], nearest[0][0])
                if offset < y_med / 2 and key < best_key:
                    best, best_key = row, key
            return best

        def _add(row: int, idx: int) -> None:
            if row == len(row_boxes):
                row_lefts.append([])
                row_boxes.append([])
                spans.append([centers[idx], centers[idx]])
            pos = bisect.bisect_right(row_lefts[row], lefts[idx])
            row_lefts[row].insert(pos, lefts[idx])
            row_boxes[row].insert(pos, idx)
            spans[row] = [min(spans[row][0], centers[idx]), max(spans[row][1], centers[idx])]

        row_of: dict[int, int] = {}
        active: list[int] = []
        for idx in idxs.tolist():
            active = [row for row in active if spans[row][1] > centers[idx] - 2 * y_med]
            row = _best_row(idx, active)
            if row < 0:
                row = len(row_boxes)
                active.append(row)
            _add(row, idx)
            row_of[idx] = row
        highest, lowest = np.asarray(spans).T
        for idx in idxs.tolist():
            own = row_of[idx]
            pos = row_boxes[own].index(idx)
            del row_boxes[own][pos], row_lefts[own][pos]
            candidates = np.flatnonzero((highest < centers[idx] + y_med / 2) & (lowest > centers[idx] - y_med / 2))
            row = _best_row(idx, candidates.tolist())
            row_of[idx] = own if row < 0 else row
            _add(row_of[idx], idx)

        return [row for row in row_boxes if row]

    def _resolve_lines(
        self,
        boxes: np.ndarray,
        shape: tuple[int, int] | None = None,
        word_regions: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> list[list[int]]:
        idxs, boxes = self._sort_boxes(boxes, shape)

        y_med = np.median(boxes[:, 3] - boxes[:, 1])

        rows = self._resolve_rows(boxes, idxs, float(y_med))

        gap_chunks = []
        n_pairs = 0
        for row in rows:
            if len(row) < 2:
                continue
            row_idcs = np.asarray(row)
            row_idcs = row_idcs[np.argsort(boxes[row_idcs, 0], kind="stable")]
            n_pairs += row_idcs.shape[0] - 1
            gap_chunks.append(boxes[row_idcs[1:], 0] - np.maximum.accumulate(boxes[row_idcs, 2])[:-1])
        all_gaps = np.concatenate(gap_chunks) if gap_chunks else np.empty(0, dtype=boxes.dtype)
        pos_gaps = all_gaps[all_gaps > 0]
        aspect = (shape[0] / shape[1]) if shape is not None else 1.0
        floor = float(y_med) * aspect
        cap = self.paragraph_break * max(1.0, floor / _BODY_WORD_HEIGHT)
        if pos_gaps.shape[0] >= 5 and pos_gaps.shape[0] >= 0.5 * n_pairs:
            break_dist = min(cap, max(3.0 * float(np.median(pos_gaps)), floor))
        elif n_pairs >= 5:
            break_dist = min(cap, floor)
        else:
            break_dist = self.paragraph_break

        lines = []
        for row in rows:
            lines.extend(self._resolve_sub_lines(boxes, row, break_dist, word_regions))

        return lines

    @staticmethod
    def _resolve_blocks(boxes: np.ndarray, lines: list[list[int]]) -> list[list[list[int]]]:
        if boxes.ndim == 3:
            box_lines: np.ndarray = np.asarray([
                resolve_enclosing_rbbox([tuple(boxes[idx, :, :]) for idx in line])  # type: ignore[misc]
                for line in lines
            ])
        else:
            _box_lines = [
                resolve_enclosing_bbox([(tuple(boxes[idx, :2]), tuple(boxes[idx, 2:])) for idx in line])
                for line in lines
            ]
            box_lines = np.asarray([(x1, y1, x2, y2) for ((x1, y1), (x2, y2)) in _box_lines])

        if boxes.ndim == 3:
            box_features: np.ndarray = np.stack(
                (
                    (box_lines[:, 0, 0] + box_lines[:, 0, 1]) / 2,
                    (box_lines[:, 0, 0] + box_lines[:, 2, 0]) / 2,
                    (box_lines[:, 0, 0] + box_lines[:, 2, 1]) / 2,
                    (box_lines[:, 0, 1] + box_lines[:, 2, 1]) / 2,
                    (box_lines[:, 0, 1] + box_lines[:, 2, 0]) / 2,
                    (box_lines[:, 2, 0] + box_lines[:, 2, 1]) / 2,
                ),
                axis=-1,
            )
        else:
            box_features = np.stack(
                (
                    (box_lines[:, 0] + box_lines[:, 3]) / 2,
                    (box_lines[:, 1] + box_lines[:, 2]) / 2,
                    (box_lines[:, 0] + box_lines[:, 2]) / 2,
                    (box_lines[:, 1] + box_lines[:, 3]) / 2,
                    box_lines[:, 0],
                    box_lines[:, 1],
                ),
                axis=-1,
            )
        clusters = fclusterdata(box_features, t=0.1, depth=4, criterion="distance", metric="euclidean")

        _blocks: dict[int, list[int]] = {}
        for line_idx, cluster_idx in enumerate(clusters):
            if cluster_idx in _blocks.keys():
                _blocks[cluster_idx].append(line_idx)
            else:
                _blocks[cluster_idx] = [line_idx]

        blocks = [[lines[idx] for idx in block] for block in _blocks.values()]

        return blocks

    @staticmethod
    def _build_layout_elements(regions: dict[str, Any] | None) -> list[LayoutElement]:
        if regions is None or len(regions.get("boxes", [])) == 0:
            return []
        boxes = np.asarray(regions["boxes"])
        class_names = regions.get("class_names") or ["" for _ in range(len(boxes))]
        scores = regions.get("scores")
        scores = scores if scores is not None else [1.0 for _ in range(len(boxes))]

        elements: list[LayoutElement] = []
        for box, cname, score in zip(boxes, class_names, scores):
            if box.ndim == 2:
                geometry: Any = tuple(tuple(float(c) for c in pt) for pt in box.tolist())
            else:
                geometry = ((float(box[0]), float(box[1])), (float(box[2]), float(box[3])))
            elements.append(LayoutElement(layout_type=str(cname), confidence=float(score), geometry=geometry))
        return elements

    def _build_tables(
        self,
        boxes: np.ndarray,
        word_preds: list[tuple[str, float]],
        page_table: dict[str, Any] | list[dict[str, Any]] | None,
        page_shape: tuple[int, int],
    ) -> tuple[list[Table], np.ndarray]:
        consumed = np.zeros(boxes.shape[0], dtype=bool)
        raw_tables = [] if page_table is None else [page_table] if isinstance(page_table, dict) else list(page_table)
        straight = boxes.ndim != 3
        tables: list[Table] = []
        for raw in raw_tables:
            if not raw or len(raw.get("cells", [])) == 0:
                continue
            cells, num_rows, num_cols = assemble_page_table(raw["cells"], boxes, page_shape, consumed)
            table_cells = []
            for cell in cells:
                words = [word_preds[idx] for idx in cell["words"]]
                table_cells.append(
                    TableCell(
                        value=" ".join(value for value, _ in words),
                        confidence=float(np.mean([conf for _, conf in words])) if words else float(cell["score"] or 0),
                        geometry=self._export_geometry(cell["geometry"], straight),
                        row_start=cell["row_start"],
                        row_end=cell["row_end"],
                        col_start=cell["col_start"],
                        col_end=cell["col_end"],
                        objectness_score=cell["score"],
                    )
                )
            pts = np.concatenate([cell["geometry"] for cell in cells])
            (xmin, ymin), (xmax, ymax) = pts.min(axis=0), pts.max(axis=0)
            scores = [cell["score"] for cell in cells if cell["score"] is not None]
            tables.append(
                Table(
                    cells=table_cells,
                    num_rows=num_rows,
                    num_cols=num_cols,
                    geometry=self._export_geometry(
                        np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]]), straight
                    ),
                    confidence=float(np.mean(scores)) if scores else 0.0,
                )
            )
        return tables, consumed

    def _build_formulas(self, page_formulas: list[dict[str, Any]] | None, straight: bool) -> list[Formula]:
        formulas: list[Formula] = []
        for raw in page_formulas or []:
            if not raw.get("value"):
                continue
            geom = np.asarray(raw["geometry"], dtype=np.float64)
            if geom.ndim == 1:
                geom = np.array([[geom[0], geom[1]], [geom[2], geom[1]], [geom[2], geom[3]], [geom[0], geom[3]]])
            formulas.append(
                Formula(
                    value=raw["value"],
                    confidence=float(raw["confidence"]),
                    geometry=self._export_geometry(geom, straight or self.export_as_straight_boxes),
                    objectness_score=None if raw.get("score") is None else float(raw["score"]),
                )
            )
        return formulas

    @staticmethod
    def _export_geometry(poly: np.ndarray, straight: bool) -> Any:
        if straight:
            return (
                (float(poly[:, 0].min()), float(poly[:, 1].min())),
                (float(poly[:, 0].max()), float(poly[:, 1].max())),
            )
        return tuple(tuple(float(c) for c in pt) for pt in poly.tolist())

    def _build_blocks(
        self,
        boxes: np.ndarray,
        objectness_scores: np.ndarray,
        word_preds: list[tuple[str, float]],
        crop_orientations: list[dict[str, Any]],
        shape: tuple[int, int] | None = None,
        layout: list[LayoutElement] | None = None,
    ) -> list[Block]:
        if boxes.shape[0] != len(word_preds):
            raise ValueError(f"Incompatible argument lengths: {boxes.shape[0]}, {len(word_preds)}")

        if boxes.shape[0] == 0:
            return []

        straight_or_rotated = boxes if boxes.ndim == 3 else boxes[:, :4]
        if not self.resolve_lines:
            lines = [self._sort_boxes(straight_or_rotated, shape)[0].tolist()]
        else:
            word_regions = (
                self._word_regions(boxes, [elt.geometry for elt in layout], [elt.type for elt in layout], shape)
                if layout
                else None
            )
            lines = self._resolve_lines(straight_or_rotated, shape, word_regions)
        blocks = (
            self._resolve_blocks(straight_or_rotated, lines)
            if self.resolve_lines and self.resolve_blocks and len(lines) > 1
            else [lines]
        )

        def _word(idx: int) -> Word:
            geometry = (
                tuple(tuple(pt) for pt in boxes[idx].tolist())
                if boxes.ndim == 3
                else ((boxes[idx, 0], boxes[idx, 1]), (boxes[idx, 2], boxes[idx, 3]))
            )
            return Word(*word_preds[idx], geometry, float(objectness_scores[idx]), crop_orientations[idx])  # type: ignore[arg-type]

        return [Block([Line([_word(idx) for idx in line]) for line in block]) for block in blocks]

    @staticmethod
    def _words_to_boxes(words: list[Word]) -> np.ndarray:
        geoms = [np.asarray(word.geometry, dtype=np.float32) for word in words]
        if len(geoms) > 0 and geoms[0].shape == (4, 2):
            return np.stack(geoms)
        return np.asarray(
            [[g[0][0], g[0][1], g[1][0], g[1][1]] for g in geoms], dtype=np.float32
        )

    def _apply_reading_order(self, page: Page) -> None:
        from runeocr.engine.io.exporters import _reading_order_signature, _store_reading_order, page_reading_order

        if not page.blocks:
            return

        collapse = not self.resolve_lines
        if collapse:
            words = [word for block in page.blocks for line in block.lines for word in line.words]
            if len(words) < 2:
                return
            word_boxes = self._words_to_boxes(words)
            word_regions = self._word_regions(
                word_boxes, [elt.geometry for elt in page.layout], [elt.type for elt in page.layout], page.dimensions
            )
            groups = self._resolve_lines(word_boxes, page.dimensions, word_regions)
            page.blocks = [Block([Line([words[idx] for idx in group]) for group in groups])]

        items, labels, direction = page_reading_order(page, include_figures=True)
        blocks = [item for item in items if isinstance(item, Block)]
        page.blocks = (
            [Block(lines=[Line([word for block in blocks for line in block.lines for word in line.words])])]
            if collapse
            else blocks
        )
        if not collapse:
            _store_reading_order(page, _reading_order_signature(page, "auto"), (items, labels, direction))

    def extra_repr(self) -> str:
        return (
            f"resolve_lines={self.resolve_lines}, resolve_blocks={self.resolve_blocks}, "
            f"paragraph_break={self.paragraph_break}, "
            f"export_as_straight_boxes={self.export_as_straight_boxes}, "
            f"keep_reading_order={self.keep_reading_order}"
        )

    def __call__(
        self,
        pages: list[np.ndarray],
        boxes: list[np.ndarray],
        objectness_scores: list[np.ndarray],
        text_preds: list[list[tuple[str, float]]],
        page_shapes: list[tuple[int, int]],
        crop_orientations: list[dict[str, Any]],
        orientations: list[dict[str, Any]] | None = None,
        languages: list[dict[str, Any]] | None = None,
        regions: list[dict[str, Any] | None] | None = None,
        tables: Sequence[dict[str, Any] | list[dict[str, Any]] | None] | None = None,
        formulas: Sequence[list[dict[str, Any]] | None] | None = None,
    ) -> Document:
        expected_len = len(boxes)
        if any(
            len(arg) != expected_len for arg in (pages, text_preds, crop_orientations, objectness_scores, page_shapes)
        ):
            raise ValueError("All arguments are expected to be lists of the same size")

        _orientations = orientations if isinstance(orientations, list) else [None] * len(boxes)
        _languages = languages if isinstance(languages, list) else [None] * len(boxes)
        _regions = regions if isinstance(regions, list) else [None] * len(boxes)
        _tables = tables if isinstance(tables, list) else [None] * len(boxes)
        _formulas = formulas if isinstance(formulas, list) else [None] * len(boxes)
        if self.export_as_straight_boxes and len(boxes) > 0:
            if boxes[0].ndim == 3:
                boxes = [np.concatenate((p_boxes.min(1), p_boxes.max(1)), 1) for p_boxes in boxes]

        _pages = []
        for (
            page,
            _idx,
            shape,
            page_boxes,
            loc_scores,
            word_preds,
            word_crop_orientations,
            orientation,
            language,
            page_regions,
            page_table,
            page_formulas,
        ) in zip(  # noqa: E501
            pages,
            range(len(boxes)),
            page_shapes,
            boxes,
            objectness_scores,
            text_preds,
            crop_orientations,
            _orientations,
            _languages,
            _regions,
            _tables,
            _formulas,
        ):
            page_tables, consumed = self._build_tables(page_boxes, word_preds, page_table, shape)
            if consumed.any():
                keep = ~consumed
                page_boxes = page_boxes[keep]
                loc_scores = loc_scores[keep]
                word_preds = [wp for wp, k in zip(word_preds, keep) if k]
                word_crop_orientations = [co for co, k in zip(word_crop_orientations, keep) if k]

            page_layout = self._build_layout_elements(page_regions)
            page_blocks = self._build_blocks(
                page_boxes,
                loc_scores,
                word_preds,
                word_crop_orientations,
                shape,
                page_layout,
            )
            _page = Page(
                page,
                page_blocks,
                _idx,
                shape,
                orientation,
                language,
                page_layout,
                page_tables,
                self._build_formulas(page_formulas, straight=page_boxes.ndim != 3),
            )
            if self.keep_reading_order:
                self._apply_reading_order(_page)

            _pages.append(_page)

        return Document(_pages)


class KIEDocumentBuilder(DocumentBuilder):
    def __call__(  # type: ignore[override]
        self,
        pages: list[np.ndarray],
        boxes: list[dict[str, np.ndarray]],
        objectness_scores: list[dict[str, np.ndarray]],
        text_preds: list[dict[str, list[tuple[str, float]]]],
        page_shapes: list[tuple[int, int]],
        crop_orientations: list[dict[str, list[dict[str, Any]]]],
        orientations: list[dict[str, Any]] | None = None,
        languages: list[dict[str, Any]] | None = None,
        regions: list[dict[str, Any] | None] | None = None,
        tables: Sequence[dict[str, Any] | list[dict[str, Any]] | None] | None = None,
        formulas: Sequence[list[dict[str, Any]] | None] | None = None,
    ) -> KIEDocument:
        expected_len = len(boxes)
        if any(
            len(arg) != expected_len for arg in (pages, text_preds, crop_orientations, objectness_scores, page_shapes)
        ):
            raise ValueError("All arguments are expected to be lists of the same size")
        _orientations = orientations if isinstance(orientations, list) else [None] * len(boxes)
        _languages = languages if isinstance(languages, list) else [None] * len(boxes)
        _regions = regions if isinstance(regions, list) else [None] * len(boxes)
        if self.export_as_straight_boxes and len(boxes) > 0:
            if next(iter(boxes[0].values())).ndim == 3:
                straight_boxes: list[dict[str, np.ndarray]] = []
                for p_boxes in boxes:
                    straight_boxes_dict = {}
                    for k, box in p_boxes.items():
                        straight_boxes_dict[k] = np.concatenate((box.min(1), box.max(1)), 1)
                    straight_boxes.append(straight_boxes_dict)
                boxes = straight_boxes

        _pages = [
            KIEPage(
                page,
                {
                    k: self._build_blocks(
                        page_boxes[k],
                        loc_scores[k],
                        word_preds[k],
                        word_crop_orientations[k],
                        shape,
                    )
                    for k in page_boxes.keys()
                },
                _idx,
                shape,
                orientation,
                language,
                self._build_layout_elements(page_regions),
            )
            for page, _idx, shape, page_boxes, loc_scores, word_preds, word_crop_orientations, orientation, language, page_regions in zip(  # noqa: E501
                pages,
                range(len(boxes)),
                page_shapes,
                boxes,
                objectness_scores,
                text_preds,
                crop_orientations,
                _orientations,
                _languages,
                _regions,
            )
        ]

        return KIEDocument(_pages)

    def _build_blocks(  # type: ignore[override]
        self,
        boxes: np.ndarray,
        objectness_scores: np.ndarray,
        word_preds: list[tuple[str, float]],
        crop_orientations: list[dict[str, Any]],
        shape: tuple[int, int] | None = None,
    ) -> list[Prediction]:
        if boxes.shape[0] != len(word_preds):
            raise ValueError(f"Incompatible argument lengths: {boxes.shape[0]}, {len(word_preds)}")

        if boxes.shape[0] == 0:
            return []

        _boxes = boxes
        idxs, _ = self._sort_boxes(_boxes if _boxes.ndim == 3 else _boxes[:, :4], shape)
        predictions = [
            Prediction(
                value=word_preds[idx][0],
                confidence=word_preds[idx][1],
                geometry=tuple(tuple(pt) for pt in boxes[idx].tolist()),  # type: ignore[arg-type]
                objectness_score=float(objectness_scores[idx]),
                crop_orientation=crop_orientations[idx],
            )
            if boxes.ndim == 3
            else Prediction(
                value=word_preds[idx][0],
                confidence=word_preds[idx][1],
                geometry=((boxes[idx, 0], boxes[idx, 1]), (boxes[idx, 2], boxes[idx, 3])),
                objectness_score=float(objectness_scores[idx]),
                crop_orientation=crop_orientations[idx],
            )
            for idx in idxs
        ]
        return predictions
