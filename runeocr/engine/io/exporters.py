import re
from html import escape as _html_escape
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, cast
from xml.etree import ElementTree as ET
from xml.etree.ElementTree import Element as ETElement
from xml.etree.ElementTree import SubElement

import numpy as np

import runeocr.engine
from runeocr.engine.io.figures import FigureEncoder, is_picture_label, picture_regions
from runeocr.engine.utils.common_types import BoundingBox

if TYPE_CHECKING:  # pragma: no cover
    from runeocr.engine.io.elements import Block, Formula, KIEPage, LayoutElement, Line, Page, Table

__all__ = [
    "AsciiDocExporter",
    "DocumentExportsMixin",
    "HTMLExporter",
    "KIEPageExportsMixin",
    "MarkdownExporter",
    "PageExportsMixin",
    "TextExporter",
    "XMLExporter",
    "page_reading_order",
]


def _export_as(exporters: dict[str, Any], format: str, **kwargs: Any) -> Any:
    fmt = format.strip().lower()
    if fmt not in exporters:
        raise ValueError(f"unsupported export format '{format}', should be one of {sorted(exporters)}")
    return exporters[fmt](**kwargs)


def to_json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.item() if value.ndim == 0 else tuple(to_json_safe(item) for item in value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_json_safe(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(to_json_safe(item) for item in value)
    if isinstance(value, (list, set, frozenset)):
        return [to_json_safe(item) for item in value]
    return value


_LIST_LABELS = {"list_item"}
_MD_SPECIAL_CHARS = "\\`*_[]|#<>"
_MD_LINE_MARKERS = "-+>#=`"
_MD_ORDERED_MARKER = re.compile(r"^(\s*\d{1,9})([.)])(?=\s|$)")
_ADOC_SPECIAL_CHARS = "\\`*_#^~|+{}<>"
_ADOC_LINE_MARKERS = "=*.-/+"


def _covering_region_indices(
    geoms: list[Any],
    region_geoms: list[Any],
    min_coverage: float = 0.5,
    region_labels: list[str] | None = None,
) -> list[int]:
    from runeocr.engine.models.reading_order.base import _covering_regions, _to_boxes

    if len(region_geoms) == 0 or len(geoms) == 0:
        return [-1] * len(geoms)
    return _covering_regions(_to_boxes(geoms), _to_boxes(region_geoms), min_coverage, region_labels)


def _merge_overlapping_regions(elt_regions: list[int], region_geoms: list[Any], region_labels: list[str]) -> list[int]:
    from runeocr.engine.models.reading_order.base import _region_groups, _to_boxes

    if len(region_geoms) < 2:
        return list(elt_regions)
    groups = _region_groups(_to_boxes(region_geoms), region_labels)
    return [groups[reg] if reg >= 0 else reg for reg in elt_regions]


def _is_atomic(element: Any) -> bool:
    from runeocr.engine.io.elements import Formula, LayoutElement, Table

    return isinstance(element, (Table, Formula, LayoutElement))


def _xyxy(geometry: Any) -> tuple[float, float, float, float]:
    pts = np.asarray(geometry, dtype=np.float64).reshape(-1, 2)
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def _join_caption_lines(lines: list[str]) -> str:
    text = ""
    for line in (line.strip() for line in lines):
        if not line:
            continue
        if text.endswith("-") and line[0].islower():
            fragment = text[:-1].rsplit(" ", 1)[-1]
            text = text[:-1] + line if fragment.isalpha() and fragment.islower() else text + line
        else:
            text = f"{text} {line}" if text else line
    return text


def _reading_order_signature(page: "Page", direction: str) -> tuple[Any, ...]:
    return (
        direction,
        tuple((id(block), len(block.lines)) for block in page.blocks),
        tuple(id(table) for table in getattr(page, "tables", ()) or ()),
        tuple(id(formula) for formula in getattr(page, "formulas", ()) or ()),
        tuple(id(region) for region in getattr(page, "layout", ()) or ()),
    )


def _store_reading_order(page: "Page", signature: tuple[Any, ...], result: tuple[Any, ...]) -> None:
    try:
        page._reading_order_cache = (signature, result)  # type: ignore[attr-defined]
    except AttributeError:  # pragma: no cover
        pass


def page_reading_order(
    page: "Page", direction: str = "auto", include_figures: bool = False
) -> tuple[list[Any], list[str | None], str]:
    from runeocr.engine.models.reading_order import ReadingOrderPredictor, deskew_reading_geometries, resolve_reading_segments

    signature = _reading_order_signature(page, direction)
    cached = getattr(page, "_reading_order_cache", None)
    if cached is not None and cached[0] == signature:
        cached_items, cached_labels, resolved = cached[1]
        return _select_items(list(cached_items), list(cached_labels), resolved, include_figures)

    lines = [line for block in page.blocks for line in block.lines]
    words = [word for line in lines for word in line.words]
    language = page.language.get("value") if isinstance(page.language, dict) else None
    direction = ReadingOrderPredictor(direction=direction).resolve_direction(
        [word.value for word in words], language=language
    )
    elements: list[Any] = [*lines, *page.tables, *getattr(page, "formulas", []), *picture_regions(page)]
    items: list[Any] = []
    labels: list[str | None] = []
    if len(elements) > 0:
        elt_geoms, region_geoms = deskew_reading_geometries(
            [elt.geometry for elt in elements],
            [region.geometry for region in page.layout],
            page_shape=page.dimensions,
            angle_geoms=[word.geometry for word in words],
        )
        region_labels = [region.type for region in page.layout]
        elt_regions = _covering_region_indices(elt_geoms, region_geoms, region_labels=region_labels)
        elt_labels = _element_labels(page, elements, elt_geoms, elt_regions, region_geoms)
        segments = resolve_reading_segments(
            elt_geoms,
            direction=direction,
            labels=[_order_label(elt, label) for elt, label in zip(elements, elt_labels)],
            page_shape=page.dimensions,
            column_voters=_column_voters(elements, elt_geoms, elt_regions, region_geoms, region_labels),
            region_groups=_merge_overlapping_regions(elt_regions, region_geoms, region_labels),
        )
        items, labels = _segments_to_items(page, elements, segments, elt_labels, elt_regions)
    _store_reading_order(page, signature, (items, labels, direction))
    return _select_items(list(items), list(labels), direction, include_figures)


def _element_labels(
    page: "Page", elements: list[Any], elt_geoms: list[Any], elt_regions: list[int], region_geoms: list[Any]
) -> list[str | None]:
    from runeocr.engine.io.elements import Formula, LayoutElement, Table
    from runeocr.engine.models.reading_order import layout_label_role
    from runeocr.engine.models.reading_order.base import _FURNITURE_ROLES

    region_labels = [str(region.type) for region in page.layout]
    labels: list[str | None] = [region_labels[reg] if reg >= 0 else None for reg in elt_regions]
    furniture = [reg for reg, label in enumerate(region_labels) if layout_label_role(label) in _FURNITURE_ROLES]
    figures = [idx for idx, elt in enumerate(elements) if isinstance(elt, LayoutElement)]
    in_furniture = _covering_region_indices(
        [elt_geoms[idx] for idx in figures], [region_geoms[reg] for reg in furniture]
    )
    region_index = {id(region): reg for reg, region in enumerate(page.layout)}
    furniture_of_figure: dict[int, str] = {}
    for idx, reg in zip(figures, in_furniture):
        labels[idx] = region_labels[furniture[reg]] if reg >= 0 else elements[idx].type
        if reg >= 0:
            furniture_of_figure[region_index[id(elements[idx])]] = region_labels[furniture[reg]]
    for idx, elt in enumerate(elements):
        if isinstance(elt, Table):
            labels[idx] = "Table"
        elif isinstance(elt, Formula):
            labels[idx] = "Formula"
        elif not isinstance(elt, LayoutElement) and elt_regions[idx] in furniture_of_figure:
            labels[idx] = furniture_of_figure[elt_regions[idx]]
    return labels


def _order_label(element: Any, label: str | None) -> str | None:
    from runeocr.engine.io.elements import LayoutElement, Table
    from runeocr.engine.models.reading_order import layout_label_role
    from runeocr.engine.models.reading_order.base import _float_text_label

    if not isinstance(element, (Table, LayoutElement)) and layout_label_role(label) == "float":
        return _float_text_label(str(label))
    return label


def _column_voters(
    elements: list[Any], elt_geoms: list[Any], elt_regions: list[int], region_geoms: list[Any], region_labels: list[str]
) -> list[bool]:
    from runeocr.engine.io.elements import LayoutElement, Table
    from runeocr.engine.models.reading_order import normalize_layout_label
    from runeocr.engine.models.reading_order.base import _to_boxes

    boxes = _to_boxes(elt_geoms)
    span = float(boxes[:, 2].max() - boxes[:, 0].min()) or 1.0
    region_boxes = _to_boxes(region_geoms)
    wide_tables = {
        reg
        for reg, (label, box) in enumerate(zip(region_labels, region_boxes))
        if normalize_layout_label(label) == "table" and box[2] - box[0] > 0.5 * span
    }
    return [
        not (box[2] - box[0] > 0.5 * span) if isinstance(elt, (LayoutElement, Table)) else reg not in wide_tables
        for elt, box, reg in zip(elements, boxes, elt_regions)
    ]


def _segments_to_items(
    page: "Page", elements: list[Any], segments: list[list[int]], elt_labels: list[str | None], elt_regions: list[int]
) -> tuple[list[Any], list[str | None]]:
    from runeocr.engine.io.elements import Formula, Table
    from runeocr.engine.models.reading_order import normalize_layout_label

    artefacts = _ArtefactClaims(page.blocks)
    items: list[Any] = []
    labels: list[str | None] = []
    list_region: int | None = None
    for run in (run for segment in segments for run in _float_runs(elements, segment)):
        first, label = elements[run[0]], elt_labels[run[0]]
        if _is_atomic(first):
            items.append(first)
            labels.append("Table" if isinstance(first, Table) else "Formula" if isinstance(first, Formula) else label)
            list_region = None
        elif normalize_layout_label(label) in _LIST_LABELS:
            for idx in run:
                region = elt_regions[idx]
                if region != -1 and region == list_region:
                    items[-1] = artefacts.block([*items[-1].lines, elements[idx]], items[-1].artefacts)
                else:
                    items.append(artefacts.block([elements[idx]]))
                    labels.append(label)
                    list_region = region
        else:
            items.append(artefacts.block([elements[idx] for idx in run]))
            labels.append(label)
            list_region = None
    artefacts.attach_leftovers(items)
    return items, labels


class _ArtefactClaims:
    def __init__(self, blocks: list[Any]) -> None:
        self.owner = {id(line): idx for idx, block in enumerate(blocks) for line in block.lines}
        self.pending = {idx: list(block.artefacts) for idx, block in enumerate(blocks) if block.artefacts}

    def block(self, lines: list[Any], artefacts: list[Any] | None = None) -> Any:
        from runeocr.engine.io.elements import Block

        claimed = list(artefacts or [])
        for line in lines:
            owner = self.owner.get(id(line))
            if owner is not None and owner in self.pending:
                claimed.extend(self.pending.pop(owner))
        return Block(lines=lines, artefacts=claimed)

    def attach_leftovers(self, items: list[Any]) -> None:
        from runeocr.engine.io.elements import Block

        leftover = [artefact for artefacts in self.pending.values() for artefact in artefacts]
        last_block = next((item for item in reversed(items) if isinstance(item, Block)), None)
        if leftover and last_block is not None:
            last_block.artefacts = [*last_block.artefacts, *leftover]


def _float_runs(elements: list[Any], segment: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    for idx in segment:
        is_atomic = _is_atomic(elements[idx])
        if runs and not is_atomic and not _is_atomic(elements[runs[-1][-1]]):
            runs[-1].append(idx)
        else:
            runs.append([idx])
    return runs


def _select_items(
    items: list[Any], labels: list[str | None], direction: str, include_figures: bool
) -> tuple[list[Any], list[str | None], str]:
    from runeocr.engine.io.elements import LayoutElement

    if include_figures:
        return items, labels, direction
    kept = [(item, label) for item, label in zip(items, labels) if not isinstance(item, LayoutElement)]
    return [item for item, _ in kept], [label for _, label in kept], direction


def _line_render_direction(line: "Line", page_direction: str, auto: bool) -> str:
    if page_direction in ("ttb-rtl", "ttb-ltr") or not auto or len(line.words) <= 1:
        return page_direction
    from runeocr.engine.models.reading_order import detect_text_direction

    return detect_text_direction([word.render() for word in line.words])


def ordered_line_words(line: "Line", direction: str = "ltr", auto: bool = False) -> list[Any]:
    direction = _line_render_direction(line, direction, auto)
    if direction in ("ttb-rtl", "ttb-ltr"):
        return sorted(line.words, key=lambda word: float(np.asarray(word.geometry, dtype=np.float64)[..., 1].mean()))
    if direction == "rtl":
        return sorted(line.words, key=lambda word: -float(np.asarray(word.geometry, dtype=np.float64)[..., 0].mean()))
    return list(line.words)


def predictions_in_reading_order(page: "KIEPage", predictions: list[Any], direction: str = "auto") -> list[Any]:
    from runeocr.engine.models.reading_order import ReadingOrderPredictor

    if len(predictions) < 2:
        return list(predictions)
    language = page.language.get("value") if isinstance(page.language, dict) else None
    order = ReadingOrderPredictor(direction=direction)(
        [prediction.geometry for prediction in predictions],
        texts=[prediction.value for prediction in predictions],
        language=language,
        page_shape=page.dimensions,
    )
    return [predictions[idx] for idx in order]


class _FigurePlan(NamedTuple):
    markup: dict[int, str]
    captions: set[int]
    hidden: set[int]


class _PageFigures:
    def __init__(self, page: "Page", items: list[Any], labels: list[str | None]) -> None:
        from runeocr.engine.io.elements import Block
        from runeocr.engine.models.reading_order import deskew_reading_geometries

        self.items, self.labels = items, labels
        block_lines = [(idx, line) for idx, item in enumerate(items) if isinstance(item, Block) for line in item.lines]
        upright, upright_regions = deskew_reading_geometries(
            [item.geometry for item in items] + [line.geometry for _, line in block_lines],
            [region.geometry for region in page.layout],
            page_shape=page.dimensions,
            angle_geoms=[word.geometry for block in page.blocks for line in block.lines for word in line.words],
        )
        self.boxes = [_xyxy(geom) for geom in upright[: len(items)]]
        self.line_boxes: dict[int, list[tuple[float, ...]]] = {}
        for (owner, _), geom in zip(block_lines, upright[len(items) :]):
            self.line_boxes.setdefault(owner, []).append(_xyxy(geom))
        self.region_of = _covering_region_indices(
            upright[: len(items)], upright_regions, region_labels=[region.type for region in page.layout]
        )

    def in_furniture(self, fig: int) -> bool:
        from runeocr.engine.models.reading_order import layout_label_role
        from runeocr.engine.models.reading_order.base import _FURNITURE_ROLES

        return layout_label_role(self.labels[fig]) in _FURNITURE_ROLES

    def without_furniture(self, figs: list[int]) -> tuple[list[int], set[int]]:
        furniture = [fig for fig in figs if self.in_furniture(fig)]
        return [fig for fig in figs if fig not in furniture], {text for fig in furniture for text in self.text_of(fig)}

    def _inside(self, idx: int, fig: int) -> bool:
        target = self.boxes[fig]

        def _coverage(box: tuple[float, ...]) -> float:
            inter = max(min(box[2], target[2]) - max(box[0], target[0]), 0.0) * max(
                min(box[3], target[3]) - max(box[1], target[1]), 0.0
            )
            return inter / max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)

        return all(_coverage(box) >= 0.5 for box in self.line_boxes.get(idx, [self.boxes[idx]]))

    def _is_block(self, idx: int) -> bool:
        from runeocr.engine.io.elements import Block

        return 0 <= idx < len(self.items) and isinstance(self.items[idx], Block)

    def _is_caption(self, idx: int) -> bool:
        from runeocr.engine.models.reading_order import normalize_layout_label

        return self._is_block(idx) and normalize_layout_label(self.labels[idx]) == "caption"

    def text_of(self, fig: int) -> set[int]:
        from runeocr.engine.models.reading_order import layout_label_role
        from runeocr.engine.models.reading_order.base import _FURNITURE_ROLES

        in_furniture = self.in_furniture(fig)
        return {
            idx
            for idx in range(len(self.items))
            if self._is_block(idx)
            and (
                is_picture_label(self.labels[idx])
                or (in_furniture and layout_label_role(self.labels[idx]) in _FURNITURE_ROLES)
            )
            and self._inside(idx, fig)
        }

    def _caption_run(self, start: int) -> tuple[int, ...]:
        if self.region_of[start] == -1:
            return (start,)
        return tuple(
            idx
            for idx in range(len(self.items))
            if self._is_caption(idx) and self.region_of[idx] == self.region_of[start]
        )

    def _distance(self, run: tuple[int, ...], target: int) -> float:
        from runeocr.engine.models.reading_order.base import _caption_distance

        run_box = tuple(func(self.boxes[idx][k] for idx in run) for k, func in enumerate((min, min, max, max)))
        return _caption_distance(run_box, self.boxes[target])

    def _table_without_caption(self, idx: int, run: tuple[int, ...]) -> bool:
        from runeocr.engine.io.elements import Table

        if not (0 <= idx < len(self.items) and isinstance(self.items[idx], Table)):
            return False
        return not self._is_caption(idx + 1 if idx > run[-1] else idx - 1)

    def captions(self, figures: list[int]) -> dict[int, tuple[int, ...]]:
        claims: dict[tuple[int, ...], list[int]] = {}
        for fig in figures:
            after = fig + 1
            while self._is_block(after) and not self._is_caption(after) and self._inside(after, fig):
                after += 1
            for cap in (fig - 1, after):
                if self._is_caption(cap):
                    claims.setdefault(self._caption_run(cap), []).append(fig)
        captions: dict[int, tuple[int, ...]] = {}
        for run, candidates in claims.items():
            tables = [idx for idx in (run[0] - 1, run[-1] + 1) if self._table_without_caption(idx, run)]
            best = min([*candidates, *tables], key=lambda target: self._distance(run, target))
            if best in tables or (
                best in captions and self._distance(captions[best], best) <= self._distance(run, best)
            ):
                continue
            captions[best] = run
        return captions


class _PageTextExporter:
    headings: ClassVar[dict[str, str]] = {}
    bullet: ClassVar[str] = "- "
    block_break: ClassVar[str] = "\n\n"
    page_break: ClassVar[str] = "\n\n"
    supports_figures: ClassVar[bool] = False
    figure_placeholder: ClassVar[str] = ""

    def escape_text(self, text: str) -> str:
        return text

    def finalize_line(self, line: str) -> str:
        return line

    def render_table(self, table: "Table", escape: bool = True) -> str:
        raise NotImplementedError

    def render_formula(self, formula: "Formula", escape: bool = True) -> str:
        return formula.value

    def render_figure(self, source: str | None, caption: str | None = None, escape: bool = True) -> str:
        return self.figure_placeholder

    def render_heading(self, norm_label: str, lines: list[str], escape: bool = True) -> str:
        return self.headings[norm_label] + " ".join(lines)

    def render_list_item(self, lines: list[str], escape: bool = True) -> str:
        text = " ".join(lines)
        return self.bullet + (self.finalize_line(text) if escape else text)

    def render_list(self, items: list[str]) -> str:
        return "\n".join(items)

    def render_paragraph(self, lines: list[str], escape: bool = True) -> str:
        return "\n".join(self.finalize_line(line) if escape else line for line in lines)

    def class_header(self, class_name: str, escape: bool = True) -> str:
        raise NotImplementedError

    def _line_text(self, line: "Line", direction: str, escape: bool) -> str:
        text = " ".join(word.render() for word in ordered_line_words(line, direction))
        return self.escape_text(text) if escape else text

    def _block_lines(self, block: "Block", direction: str, escape: bool, auto: bool) -> list[str]:
        lines = [self._line_text(line, _line_render_direction(line, direction, auto), escape) for line in block.lines]
        return [line for line in lines if line.strip()]

    def _plan_figures(
        self,
        page: "Page",
        items: list[Any],
        labels: list[str | None],
        encoder: FigureEncoder,
        direction: str,
        escape: bool,
        auto: bool,
        include_furniture: bool = True,
    ) -> "_FigurePlan":
        from runeocr.engine.io.elements import LayoutElement

        figure_idcs = [idx for idx, item in enumerate(items) if isinstance(item, LayoutElement)]
        render = self.supports_figures and encoder.enabled
        if not figure_idcs or not (render or not include_furniture):
            return _FigurePlan({}, set(), set())

        figures = _PageFigures(page, items, labels)
        hidden: set[int] = set()
        if not include_furniture:
            figure_idcs, hidden = figures.without_furniture(figure_idcs)
        if not render or not figure_idcs:
            return _FigurePlan({}, set(), hidden)

        sources = {idx: encoder.source(page, items[idx], rank) for rank, idx in enumerate(figure_idcs, start=1)}
        shown = [idx for idx in figure_idcs if sources[idx] is not None]
        hidden |= {text for idx in shown for text in figures.text_of(idx)}
        captions = figures.captions(shown)
        markup: dict[int, str] = {}
        consumed: set[int] = set()
        for idx in figure_idcs:
            caption = self._caption_text([items[cap] for cap in captions.get(idx, ())], direction, auto)
            if caption is not None:
                consumed.update(captions[idx])
            markup[idx] = self.render_figure(sources[idx], caption, escape=escape)
        return _FigurePlan(markup, consumed, hidden)

    def _caption_text(self, blocks: list[Any], direction: str, auto: bool) -> str | None:
        lines = [line for block in blocks for line in self._block_lines(block, direction, False, auto)]
        return _join_caption_lines(lines) or None

    def export_page(
        self,
        page: "Page",
        direction: str = "auto",
        escape: bool = True,
        include_furniture: bool = True,
        block_break: str | None = None,
        images: "str | FigureEncoder | None" = "placeholder",
    ) -> str:
        from runeocr.engine.io.elements import Formula, LayoutElement, Table
        from runeocr.engine.models.reading_order import layout_label_role, normalize_layout_label
        from runeocr.engine.models.reading_order.base import _FURNITURE_ROLES

        auto = direction == "auto"
        encoder = FigureEncoder.resolve(images)
        items, labels, direction = page_reading_order(page, direction, include_figures=True)
        figures, absorbed_captions, figure_text = self._plan_figures(
            page, items, labels, encoder, direction, escape, auto, include_furniture=include_furniture
        )
        parts: list[str] = []
        list_group: list[str] = []

        def _flush_list() -> None:
            if list_group:
                parts.append(self.render_list(list_group))
                list_group.clear()

        for index, (item, label) in enumerate(zip(items, labels)):
            if not include_furniture and layout_label_role(label) in _FURNITURE_ROLES:
                continue
            if isinstance(item, LayoutElement):
                if figures.get(index):
                    _flush_list()
                    parts.append(figures[index])
                continue
            if index in absorbed_captions or index in figure_text:
                continue
            if isinstance(item, (Table, Formula)):
                _flush_list()
                rendered = (
                    self.render_table(item, escape=escape)
                    if isinstance(item, Table)
                    else self.render_formula(item, escape=escape)
                )
                if rendered:
                    parts.append(rendered)
                continue
            item_lines = self._block_lines(item, direction, escape, auto)
            if len(item_lines) == 0:
                continue
            norm_label = normalize_layout_label(label)
            if layout_label_role(label) == "float":
                _flush_list()
                parts.extend(self.render_paragraph([line], escape) for line in item_lines)
            elif norm_label in self.headings:
                _flush_list()
                parts.append(self.render_heading(norm_label, item_lines, escape))
            elif norm_label in _LIST_LABELS:
                list_group.append(self.render_list_item(item_lines, escape))
            else:
                _flush_list()
                parts.append(self.render_paragraph(item_lines, escape))
        _flush_list()
        return (self.block_break if block_break is None else block_break).join(parts)

    def export_kie_page(self, page: "KIEPage", direction: str = "auto", escape: bool = True) -> str:
        parts: list[str] = []
        for class_name, predictions in page.predictions.items():
            if len(predictions) == 0:
                continue
            values = "\n".join(
                self.bullet + (self.finalize_line(self.escape_text(prediction.value)) if escape else prediction.value)
                for prediction in predictions_in_reading_order(page, predictions, direction)
            )
            parts.append(f"{self.class_header(class_name, escape)}\n\n{values}")
        return "\n\n".join(parts)

    def export_document(self, document: Any, page_break: str | None = None, **kwargs: Any) -> str:
        from runeocr.engine.io.elements import KIEPage

        page_break = self.page_break if page_break is None else page_break
        return page_break.join(
            self.export_kie_page(page, **kwargs) if isinstance(page, KIEPage) else self.export_page(page, **kwargs)
            for page in document.pages
        )


class TextExporter(_PageTextExporter):
    headings: ClassVar[dict[str, str]] = {}
    bullet: ClassVar[str] = ""
    block_break: ClassVar[str] = "\n\n"
    page_break: ClassVar[str] = "\n\n\n\n"

    def render_table(self, table: "Table", escape: bool = True) -> str:
        return table.render()

    def class_header(self, class_name: str, escape: bool = True) -> str:
        return f"{class_name}:"


class MarkdownExporter(_PageTextExporter):
    headings: ClassVar[dict[str, str]] = {"title": "# ", "section_header": "## "}
    bullet: ClassVar[str] = "- "
    page_break: ClassVar[str] = "\n\n---\n\n"
    supports_figures: ClassVar[bool] = True
    figure_placeholder: ClassVar[str] = "<!-- image -->"

    def escape_text(self, text: str) -> str:
        return "".join(f"\\{char}" if char in _MD_SPECIAL_CHARS else char for char in text)

    def finalize_line(self, line: str) -> str:
        stripped = line.lstrip()
        if stripped and stripped[0] in _MD_LINE_MARKERS:
            return f"\\{line}" if line[0] != "\\" else line
        return _MD_ORDERED_MARKER.sub(r"\1\\\2", line)

    def render_table(self, table: "Table", escape: bool = True) -> str:
        grid = table.to_grid()
        if len(grid) == 0 or len(grid[0]) == 0:
            return ""

        def _cell(value: str) -> str:
            value = self.escape_text(value) if escape else value.replace("|", "\\|")
            return value.replace("\n", " ").strip()

        rows = ["| " + " | ".join(_cell(value) for value in row) + " |" for row in grid]
        separator = "| " + " | ".join("---" for _ in grid[0]) + " |"
        return "\n".join([rows[0], separator, *rows[1:]])

    def render_formula(self, formula: "Formula", escape: bool = True) -> str:
        return f"$$\n{formula.value}\n$$" if formula.value else ""

    def render_figure(self, source: str | None, caption: str | None = None, escape: bool = True) -> str:
        if source is None:
            return self.figure_placeholder
        caption = caption or ""
        if escape:
            alt = self.escape_text(caption)
        else:
            alt = caption.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
        image = f"![{alt}]({source})"
        if not caption:
            return image
        return f"{image}\n\n*{self.escape_text(caption) if escape else caption}*"

    def class_header(self, class_name: str, escape: bool = True) -> str:
        return f"**{self.escape_text(class_name) if escape else class_name}**"


class AsciiDocExporter(_PageTextExporter):
    headings: ClassVar[dict[str, str]] = {"title": "== ", "section_header": "=== "}
    bullet: ClassVar[str] = "* "
    page_break: ClassVar[str] = "\n\n<<<\n\n"
    supports_figures: ClassVar[bool] = True
    figure_placeholder: ClassVar[str] = "// image"

    def escape_text(self, text: str) -> str:
        return "".join(f"\\{char}" if char in _ADOC_SPECIAL_CHARS else char for char in text)

    def finalize_line(self, line: str) -> str:
        stripped = line.lstrip()
        if stripped and stripped[0] in _ADOC_LINE_MARKERS:
            return f"{{empty}}{line}"
        return line

    def render_table(self, table: "Table", escape: bool = True) -> str:
        grid = table.to_grid()
        if len(grid) == 0 or len(grid[0]) == 0:
            return ""

        def _row(row: list[str]) -> str:
            return " ".join(
                "|" + (self.escape_text(value) if escape else value.replace("|", "\\|")).replace("\n", " ").strip()
                for value in row
            )

        return "\n".join(["|===", _row(grid[0]), "", *[_row(row) for row in grid[1:]], "|==="])

    def render_formula(self, formula: "Formula", escape: bool = True) -> str:
        return f"[latexmath]\n++++\n{formula.value}\n++++" if formula.value else ""

    def render_figure(self, source: str | None, caption: str | None = None, escape: bool = True) -> str:
        if source is None:
            return self.figure_placeholder
        if not caption:
            return f"image::{source}[]"
        title = self.escape_text(caption) if escape else caption
        if title.startswith("."):
            title = "{empty}" + title
        alt = caption.replace('"', '\\"')
        if escape:
            alt = alt.replace("{", "\\{").replace("}", "\\}")
        return f'[caption=""]\n.{title}\nimage::{source}["{alt}"]'

    def class_header(self, class_name: str, escape: bool = True) -> str:
        return f"*{self.escape_text(class_name) if escape else class_name}*"


class HTMLExporter(_PageTextExporter):
    headings: ClassVar[dict[str, str]] = {"title": "h1", "section_header": "h2"}
    block_break: ClassVar[str] = "\n"
    page_break: ClassVar[str] = "\n<hr>\n"
    supports_figures: ClassVar[bool] = True
    figure_placeholder: ClassVar[str] = "<!-- image -->"

    def escape_text(self, text: str) -> str:
        return _html_escape(text, quote=False)

    def render_heading(self, norm_label: str, lines: list[str], escape: bool = True) -> str:
        tag = self.headings[norm_label]
        return f"<{tag}>{' '.join(lines)}</{tag}>"

    def render_list_item(self, lines: list[str], escape: bool = True) -> str:
        return f"<li>{' '.join(lines)}</li>"

    def render_list(self, items: list[str]) -> str:
        return "<ul>\n" + "\n".join(items) + "\n</ul>"

    def render_paragraph(self, lines: list[str], escape: bool = True) -> str:
        return "<p>" + "<br>\n".join(lines) + "</p>"

    def render_figure(self, source: str | None, caption: str | None = None, escape: bool = True) -> str:
        if source is None:
            return self.figure_placeholder
        alt = _html_escape(caption or "", quote=True)
        figcaption = f"\n<figcaption>{self.escape_text(caption) if escape else caption}</figcaption>" if caption else ""
        return f'<figure><img src="{_html_escape(source, quote=True)}" alt="{alt}">{figcaption}</figure>'

    def render_formula(self, formula: "Formula", escape: bool = True) -> str:
        if not formula.value:
            return ""
        return f'<div class="formula">$${self.escape_text(formula.value) if escape else formula.value}$$</div>'

    def render_table(self, table: "Table", escape: bool = True) -> str:
        grid = table.to_grid()
        if len(grid) == 0 or len(grid[0]) == 0:
            return ""
        num_rows, num_cols = len(grid), len(grid[0])

        spans: dict[tuple[int, int], tuple[int, int]] = {}
        covered: set[tuple[int, int]] = set()
        for cell in sorted(table.cells, key=lambda cell: (cell.row_start, cell.col_start, cell.row_end, cell.col_end)):
            r0, c0 = cell.row_start, cell.col_start
            r1, c1 = min(cell.row_end, num_rows - 1), min(cell.col_end, num_cols - 1)
            if r0 < 0 or c0 < 0 or r1 < r0 or c1 < c0 or (r1 == r0 and c1 == c0):
                continue
            area = {(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)}
            others = area - {(r0, c0)}
            if area & covered or any(pos in spans for pos in area) or any(grid[r][c].strip() for r, c in others):
                continue
            spans[(r0, c0)] = (r1 - r0 + 1, c1 - c0 + 1)
            covered |= others

        dropped = {r for r in range(num_rows) if all((r, c) in covered for c in range(num_cols))}
        if dropped:
            spans = {
                (r0, c0): (row_span - sum(r in dropped for r in range(r0, r0 + row_span)), col_span)
                for (r0, c0), (row_span, col_span) in spans.items()
            }

        def _cell(value: str, tag: str, position: tuple[int, int]) -> str:
            content = self.escape_text(value) if escape else value
            row_span, col_span = spans.get(position, (1, 1))
            attrs = (f' rowspan="{row_span}"' if row_span > 1 else "") + (
                f' colspan="{col_span}"' if col_span > 1 else ""
            )
            return f"<{tag}{attrs}>{content.strip()}</{tag}>"

        rows = [
            "<tr>"
            + "".join(_cell(value, "td" if r else "th", (r, c)) for c, value in enumerate(row) if (r, c) not in covered)
            + "</tr>"
            for r, row in enumerate(grid)
            if r not in dropped
        ]
        return "<table>\n" + "\n".join(rows) + "\n</table>"

    def export_kie_page(self, page: "KIEPage", direction: str = "auto", escape: bool = True) -> str:
        parts: list[str] = []
        for class_name, predictions in page.predictions.items():
            if len(predictions) == 0:
                continue
            values = "\n".join(
                f"<li>{self.escape_text(prediction.value) if escape else prediction.value}</li>"
                for prediction in predictions_in_reading_order(page, predictions, direction)
            )
            header = self.escape_text(class_name) if escape else class_name
            parts.append(f"<h3>{header}</h3>\n<ul>\n{values}\n</ul>")
        return "\n".join(parts)


def _resolve_hocr_language(language: dict[str, Any]) -> str:
    lang_value = language.get("value") if isinstance(language, dict) else None
    return lang_value if isinstance(lang_value, str) and len(lang_value) > 0 else "en"


def _hocr_bbox(geometry: BoundingBox, width: int, height: int) -> str:
    (xmin, ymin), (xmax, ymax) = geometry
    return (
        f"bbox {int(round(xmin * width))} {int(round(ymin * height))} "
        f"{int(round(xmax * width))} {int(round(ymax * height))}"
    )


def _hocr_text_size(geometry: BoundingBox, height: int, dpi: int = 72) -> tuple[int, int]:
    (_, ymin), (_, ymax) = geometry
    x_size = int(round((ymax - ymin) * height))
    return x_size, int(round(x_size * 72 / dpi))


class XMLExporter:
    ocr_capabilities: ClassVar[str] = "ocr_page ocr_carea ocr_par ocr_line ocrx_word ocr_photo ocr_math"

    def _new_document(self, file_title: str, language: str) -> tuple[ETElement, ETElement]:
        root = ETElement("html", attrib={"xmlns": "http://www.w3.org/1999/xhtml", "xml:lang": str(language)})
        head = SubElement(root, "head")
        SubElement(head, "title").text = file_title
        SubElement(head, "meta", attrib={"http-equiv": "Content-Type", "content": "text/html; charset=utf-8"})
        SubElement(
            head,
            "meta",
            attrib={"name": "ocr-system", "content": f"the OCR engine {runeocr.engine.__version__}"},  # type: ignore[attr-defined]
        )
        SubElement(head, "meta", attrib={"name": "ocr-capabilities", "content": self.ocr_capabilities})
        return root, SubElement(root, "body")

    def _add_table(
        self, page_div: ETElement, table: "Table", width: int, height: int, table_count: int, dpi: int = 72
    ) -> int:
        if len(table.geometry) != 2 or any(len(cell.geometry) != 2 for cell in table.cells):
            raise TypeError("XML export is only available for straight bounding boxes for now.")
        table_bbox = _hocr_bbox(table.geometry, width, height)  # type: ignore[arg-type]
        table_div = SubElement(
            page_div, "div", attrib={"class": "ocr_carea", "id": f"table_{table_count}", "title": table_bbox}
        )
        paragraph = SubElement(
            table_div, "p", attrib={"class": "ocr_par", "id": f"table_par_{table_count}", "title": table_bbox}
        )
        rows: dict[int, list[Any]] = {}
        for cell in table.cells:
            rows.setdefault(cell.row_start, []).append(cell)
        for row_idx in sorted(rows):
            cells = sorted(rows[row_idx], key=lambda cell: cell.col_start)
            xs = [coord for cell in cells for coord in (cell.geometry[0][0], cell.geometry[1][0])]
            ys = [coord for cell in cells for coord in (cell.geometry[0][1], cell.geometry[1][1])]
            row_geometry = ((min(xs), min(ys)), (max(xs), max(ys)))
            row_bbox = _hocr_bbox(row_geometry, width, height)
            row_x_size, row_x_fsize = _hocr_text_size(row_geometry, height, dpi)
            line_span = SubElement(
                paragraph,
                "span",
                attrib={
                    "class": "ocr_line",
                    "id": f"table_{table_count}_row_{row_idx + 1}",
                    "title": (
                        f"{row_bbox}; baseline 0 0; x_size {row_x_size}; x_fsize {row_x_fsize}; "
                        "x_descenders 0; x_ascenders 0"
                    ),
                },
            )
            for col_idx, cell in enumerate(cells):
                cell_span = SubElement(
                    line_span,
                    "span",
                    attrib={
                        "class": "ocrx_word",
                        "id": f"table_{table_count}_cell_{row_idx + 1}_{col_idx + 1}",
                        "title": (
                            f"{_hocr_bbox(cell.geometry, width, height)}; x_wconf {int(round(cell.confidence * 100))}"
                        ),
                    },
                )
                cell_span.text = cell.value
        return table_count + 1

    def _add_formula(self, page_div: ETElement, formula: "Formula", width: int, height: int, formula_count: int) -> int:
        xmin, ymin, xmax, ymax = _xyxy(formula.geometry)
        bbox = _hocr_bbox(((xmin, ymin), (xmax, ymax)), width, height)
        area = SubElement(
            page_div, "div", attrib={"class": "ocr_carea", "id": f"formula_area_{formula_count}", "title": bbox}
        )
        paragraph = SubElement(
            area, "p", attrib={"class": "ocr_par", "id": f"formula_par_{formula_count}", "title": bbox}
        )
        math = SubElement(
            paragraph,
            "span",
            attrib={
                "class": "ocr_math",
                "id": f"formula_{formula_count}",
                "title": f"{bbox}; x_wconf {int(round(formula.confidence * 100))}",
            },
        )
        math.text = formula.value
        return formula_count + 1

    def _add_figure(
        self, page_div: ETElement, region: "LayoutElement", width: int, height: int, figure_count: int
    ) -> int:
        xmin, ymin, xmax, ymax = _xyxy(region.geometry)
        SubElement(
            page_div,
            "div",
            attrib={
                "class": "ocr_photo",
                "id": f"figure_{figure_count}",
                "title": _hocr_bbox(((xmin, ymin), (xmax, ymax)), width, height),
            },
        )
        return figure_count + 1

    def export_page(
        self,
        page: "Page",
        file_title: str = "the OCR engine - XML export (hOCR)",
        direction: str = "auto",
        reading_order: bool = True,
        dpi: int = 72,
    ) -> tuple[bytes, ET.ElementTree]:
        from runeocr.engine.io.elements import Formula, LayoutElement, Table

        block_count: int = 1
        line_count: int = 1
        word_count: int = 1
        table_count: int = 1
        figure_count: int = 1
        formula_count: int = 1
        height, width = page.dimensions
        page_hocr, body = self._new_document(file_title, _resolve_hocr_language(page.language))
        page_div = SubElement(
            body,
            "div",
            attrib={
                "class": "ocr_page",
                "id": f"page_{page.page_idx + 1}",
                "title": f"image; bbox 0 0 {width} {height}; ppageno 0",
            },
        )
        auto = direction == "auto"
        if reading_order:
            items, _, direction = page_reading_order(page, direction, include_figures=True)
        else:
            items = [*page.blocks, *page.tables, *page.formulas, *picture_regions(page)]
        for item in items:
            if isinstance(item, Table):
                table_count = self._add_table(page_div, item, width, height, table_count, dpi=dpi)
                continue
            if isinstance(item, LayoutElement):
                figure_count = self._add_figure(page_div, item, width, height, figure_count)
                continue
            if isinstance(item, Formula):
                formula_count = self._add_formula(page_div, item, width, height, formula_count)
                continue
            block = item
            if len(block.geometry) != 2:
                raise TypeError("XML export is only available for straight bounding boxes for now.")
            block_bbox = _hocr_bbox(block.geometry, width, height)
            block_div = SubElement(
                page_div,
                "div",
                attrib={"class": "ocr_carea", "id": f"block_{block_count}", "title": block_bbox},
            )
            paragraph = SubElement(
                block_div,
                "p",
                attrib={"class": "ocr_par", "id": f"par_{block_count}", "title": block_bbox},
            )
            block_count += 1
            for line in block.lines:
                x_size, x_fsize = _hocr_text_size(line.geometry, height, dpi)
                line_span = SubElement(
                    paragraph,
                    "span",
                    attrib={
                        "class": "ocr_line",
                        "id": f"line_{line_count}",
                        "title": (
                            f"{_hocr_bbox(line.geometry, width, height)}; "
                            f"baseline 0 0; x_size {x_size}; x_fsize {x_fsize}; x_descenders 0; x_ascenders 0"
                        ),
                    },
                )
                line_count += 1
                for word in ordered_line_words(line, direction, auto):
                    word_div = SubElement(
                        line_span,
                        "span",
                        attrib={
                            "class": "ocrx_word",
                            "id": f"word_{word_count}",
                            "title": (
                                f"{_hocr_bbox(word.geometry, width, height)}; "
                                f"x_wconf {int(round(word.confidence * 100))}"
                            ),
                        },
                    )
                    word_div.text = word.value
                    word_count += 1
        return ET.tostring(page_hocr, encoding="utf-8", method="xml"), ET.ElementTree(page_hocr)

    def export_kie_page(
        self,
        page: "KIEPage",
        file_title: str = "the OCR engine - XML export (hOCR)",
        direction: str = "auto",
        reading_order: bool = True,
        dpi: int = 72,
    ) -> tuple[bytes, ET.ElementTree]:
        prediction_count: int = 1
        height, width = page.dimensions
        page_hocr, body = self._new_document(file_title, _resolve_hocr_language(page.language))
        page_div = SubElement(
            body,
            "div",
            attrib={
                "class": "ocr_page",
                "id": f"page_{page.page_idx + 1}",
                "title": f"image; bbox 0 0 {width} {height}; ppageno 0",
            },
        )
        for class_name, predictions in page.predictions.items():
            ordered = predictions_in_reading_order(page, predictions, direction) if reading_order else predictions
            for prediction in ordered:
                if len(prediction.geometry) != 2:
                    raise TypeError("XML export is only available for straight bounding boxes for now.")
                prediction_bbox = _hocr_bbox(prediction.geometry, width, height)  # type: ignore[arg-type]
                x_size, x_fsize = _hocr_text_size(prediction.geometry, height, dpi)  # type: ignore[arg-type]
                prediction_div = SubElement(
                    page_div,
                    "div",
                    attrib={
                        "class": "ocr_carea",
                        "id": f"{class_name}_prediction_{prediction_count}",
                        "title": prediction_bbox,
                    },
                )
                par_div = SubElement(
                    prediction_div,
                    "p",
                    attrib={
                        "class": "ocr_par",
                        "id": f"{class_name}_par_{prediction_count}",
                        "title": prediction_bbox,
                    },
                )
                line_span = SubElement(
                    par_div,
                    "span",
                    attrib={
                        "class": "ocr_line",
                        "id": f"{class_name}_line_{prediction_count}",
                        "title": (
                            f"{prediction_bbox}; baseline 0 0; x_size {x_size}; x_fsize {x_fsize}; "
                            "x_descenders 0; x_ascenders 0"
                        ),
                    },
                )
                word_div = SubElement(
                    line_span,
                    "span",
                    attrib={
                        "class": "ocrx_word",
                        "id": f"{class_name}_word_{prediction_count}",
                        "title": f"{prediction_bbox}; x_wconf {int(round(prediction.confidence * 100))}",
                    },
                )
                word_div.text = prediction.value
                prediction_count += 1
        return ET.tostring(page_hocr, encoding="utf-8", method="xml"), ET.ElementTree(page_hocr)

    def export_document(self, document: Any, **kwargs: Any) -> list[tuple[bytes, ET.ElementTree]]:
        from runeocr.engine.io.elements import KIEPage

        return [
            self.export_kie_page(page, **kwargs) if isinstance(page, KIEPage) else self.export_page(page, **kwargs)
            for page in document.pages
        ]


class PageExportsMixin:
    if TYPE_CHECKING:
        page: np.ndarray
        blocks: list["Block"]
        page_idx: int
        dimensions: tuple[int, int]
        orientation: dict[str, Any]
        language: dict[str, Any]
        layout: list[Any]
        tables: list["Table"]
        formulas: list["Formula"]

    def render(self, block_break: str = "\n\n", direction: str = "auto", include_furniture: bool = True) -> str:
        return TextExporter().export_page(
            cast("Page", self), direction=direction, include_furniture=include_furniture, block_break=block_break
        )

    def export(self, reading_order: bool = True) -> dict[str, Any]:
        from runeocr.engine.io.elements import Block, Element

        export_dict = Element.export(cast("Element", self))
        if reading_order:
            blocks = [item for item in page_reading_order(cast("Page", self))[0] if isinstance(item, Block)]
            if blocks:
                export_dict["blocks"] = [block.export() for block in blocks]
        return export_dict

    def export_as_xml(
        self,
        file_title: str = "the OCR engine - XML export (hOCR)",
        direction: str = "auto",
        reading_order: bool = True,
        dpi: int = 72,
    ) -> tuple[bytes, ET.ElementTree]:
        return XMLExporter().export_page(
            cast("Page", self), file_title=file_title, direction=direction, reading_order=reading_order, dpi=dpi
        )

    def items_in_reading_order(
        self, direction: str = "auto", include_figures: bool = False
    ) -> list["Block | Table | Formula | LayoutElement"]:
        return page_reading_order(cast("Page", self), direction, include_figures=include_figures)[0]

    def export_as_markdown(
        self,
        direction: str = "auto",
        escape: bool = True,
        include_furniture: bool = True,
        images: "str | FigureEncoder | None" = "placeholder",
    ) -> str:
        return MarkdownExporter().export_page(
            cast("Page", self),
            direction=direction,
            escape=escape,
            include_furniture=include_furniture,
            images=images,
        )

    def export_as_asciidoc(
        self,
        direction: str = "auto",
        escape: bool = True,
        include_furniture: bool = True,
        images: "str | FigureEncoder | None" = "placeholder",
    ) -> str:
        return AsciiDocExporter().export_page(
            cast("Page", self),
            direction=direction,
            escape=escape,
            include_furniture=include_furniture,
            images=images,
        )

    def export_as_html(
        self,
        direction: str = "auto",
        include_furniture: bool = True,
        images: "str | FigureEncoder | None" = "placeholder",
    ) -> str:
        return HTMLExporter().export_page(
            cast("Page", self), direction=direction, include_furniture=include_furniture, images=images
        )

    def export_as(self, format: str, **kwargs: Any) -> Any:
        exporters: dict[str, Any] = {
            "markdown": self.export_as_markdown,
            "md": self.export_as_markdown,
            "asciidoc": self.export_as_asciidoc,
            "adoc": self.export_as_asciidoc,
            "html": self.export_as_html,
            "text": self.render,
            "txt": self.render,
            "json": self.export,
            "dict": self.export,
            "xml": self.export_as_xml,
            "hocr": self.export_as_xml,
        }
        return _export_as(exporters, format, **kwargs)


class KIEPageExportsMixin:
    if TYPE_CHECKING:
        page: np.ndarray
        predictions: dict[str, list[Any]]
        page_idx: int
        dimensions: tuple[int, int]
        orientation: dict[str, Any]
        language: dict[str, Any]

    def export(self, reading_order: bool = True) -> dict[str, Any]:
        from runeocr.engine.io.elements import Element

        export_dict = Element.export(cast("Element", self))
        if reading_order:
            export_dict["predictions"] = {
                class_name: [
                    prediction.export()
                    for prediction in predictions_in_reading_order(cast("KIEPage", self), predictions)
                ]
                for class_name, predictions in self.predictions.items()
            }
        return export_dict

    def render(self, prediction_break: str = "\n\n", direction: str = "auto") -> str:
        parts: list[str] = []
        for class_name, predictions in self.predictions.items():
            parts.extend(
                f"{class_name}: {prediction.render()}"
                for prediction in predictions_in_reading_order(cast("KIEPage", self), predictions, direction)
            )
        return prediction_break.join(parts)

    def export_as_xml(
        self,
        file_title: str = "the OCR engine - XML export (hOCR)",
        direction: str = "auto",
        reading_order: bool = True,
        dpi: int = 72,
    ) -> tuple[bytes, ET.ElementTree]:
        return XMLExporter().export_kie_page(
            cast("KIEPage", self), file_title=file_title, direction=direction, reading_order=reading_order, dpi=dpi
        )

    def export_as_markdown(self, direction: str = "auto", escape: bool = True) -> str:
        return MarkdownExporter().export_kie_page(cast("KIEPage", self), direction=direction, escape=escape)

    def export_as_asciidoc(self, direction: str = "auto", escape: bool = True) -> str:
        return AsciiDocExporter().export_kie_page(cast("KIEPage", self), direction=direction, escape=escape)

    def export_as_html(self, direction: str = "auto") -> str:
        return HTMLExporter().export_kie_page(cast("KIEPage", self), direction=direction)

    def export_as(self, format: str, **kwargs: Any) -> Any:
        exporters: dict[str, Any] = {
            "markdown": self.export_as_markdown,
            "md": self.export_as_markdown,
            "asciidoc": self.export_as_asciidoc,
            "adoc": self.export_as_asciidoc,
            "html": self.export_as_html,
            "text": self.render,
            "txt": self.render,
            "json": self.export,
            "dict": self.export,
            "xml": self.export_as_xml,
            "hocr": self.export_as_xml,
        }
        return _export_as(exporters, format, **kwargs)


class DocumentExportsMixin:
    if TYPE_CHECKING:
        pages: list[Any]
        _exported_keys: list[str]

    def render(self, page_break: str = "\n\n\n\n", **kwargs: Any) -> str:
        return page_break.join(page.render(**kwargs) for page in self.pages)

    def export(self, reading_order: bool = True) -> dict[str, Any]:
        export_dict: dict[str, Any] = {key: to_json_safe(getattr(self, key)) for key in self._exported_keys}
        export_dict["pages"] = [page.export(reading_order=reading_order) for page in self.pages]
        return export_dict

    def export_as_xml(self, **kwargs: Any) -> list[tuple[bytes, ET.ElementTree]]:
        return XMLExporter().export_document(self, **kwargs)

    def export_as_markdown(self, page_break: str = "\n\n---\n\n", **kwargs: Any) -> str:
        return page_break.join(page.export_as_markdown(**kwargs) for page in self.pages)

    def export_as_asciidoc(self, page_break: str = "\n\n<<<\n\n", **kwargs: Any) -> str:
        return page_break.join(page.export_as_asciidoc(**kwargs) for page in self.pages)

    def export_as_html(self, page_break: str = "<hr>", **kwargs: Any) -> str:
        return page_break.join(page.export_as_html(**kwargs) for page in self.pages)

    def export_as(self, format: str, **kwargs: Any) -> Any:
        exporters: dict[str, Any] = {
            "markdown": self.export_as_markdown,
            "md": self.export_as_markdown,
            "asciidoc": self.export_as_asciidoc,
            "adoc": self.export_as_asciidoc,
            "html": self.export_as_html,
            "text": self.render,
            "txt": self.render,
            "json": self.export,
            "dict": self.export,
            "xml": self.export_as_xml,
            "hocr": self.export_as_xml,
        }
        return _export_as(exporters, format, **kwargs)
