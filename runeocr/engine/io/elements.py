from collections.abc import Callable
from functools import cmp_to_key
from typing import Any

import numpy as np

from runeocr.engine.file_utils import requires_package
from runeocr.engine.io.exporters import DocumentExportsMixin, KIEPageExportsMixin, PageExportsMixin, to_json_safe
from runeocr.engine.utils.common_types import BoundingBox
from runeocr.engine.utils.geometry import resolve_enclosing_bbox, resolve_enclosing_rbbox
from runeocr.engine.utils.reconstitution import synthesize_kie_page, synthesize_page
from runeocr.engine.utils.repr import NestedObject

try:
    from runeocr.engine.utils.visualization import visualize_kie_page, visualize_page
except ModuleNotFoundError:  # pragma: no cover
    pass

__all__ = [
    "Element",
    "Word",
    "Artefact",
    "Line",
    "Prediction",
    "Block",
    "Page",
    "KIEPage",
    "KIEDocument",
    "Document",
    "LayoutElement",
    "TableCell",
    "Table",
    "Formula",
]


def _empty_page_image(page: np.ndarray | None) -> np.ndarray:
    return page if page is not None else np.zeros((0, 0, 3), dtype=np.uint8)


PageImage = np.ndarray | Callable[[], np.ndarray]


def _get_page_image(self: Any) -> np.ndarray:
    state = self.__dict__
    if "_page" in state:
        image = state["_page"]
    elif "page" in state:
        image = state["page"]
    else:
        raise AttributeError(f"'{type(self).__name__}' object has no attribute 'page'")
    return image() if callable(image) else image


def _set_page_image(self: Any, image: PageImage) -> None:
    self.__dict__.pop("page", None)
    self._page = image


_page_image_property = property(
    _get_page_image,
    _set_page_image,
    doc="the page image as a numpy array (decoded on access when the page was predicted from a lazy page source)",
)


def _reading_order(a: "TableCell", b: "TableCell") -> int:
    (ax0, ay0), (ax1, ay1) = (pts := np.asarray(a.geometry).reshape(-1, 2)).min(axis=0), pts.max(axis=0)
    (bx0, by0), (bx1, by1) = (pts := np.asarray(b.geometry).reshape(-1, 2)).min(axis=0), pts.max(axis=0)
    overlap = min(ay1, by1) - max(ay0, by0)
    if overlap >= 0.5 * min(ay1 - ay0, by1 - by0):
        delta = (ax0 + ax1) - (bx0 + bx1)
    else:
        delta = (ay0 + ay1) - (by0 + by1)
    return int(np.sign(delta))


class Element(NestedObject):
    _children_names: list[str] = []
    _exported_keys: list[str] = []

    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            if k in self._children_names:
                setattr(self, k, v)
            else:
                raise KeyError(f"{self.__class__.__name__} object does not have any attribute named '{k}'")

    def export(self) -> dict[str, Any]:
        export_dict = {k: to_json_safe(getattr(self, k)) for k in self._exported_keys}
        for children_name in self._children_names:
            if children_name in ["predictions"]:
                export_dict[children_name] = {
                    k: [item.export() for item in c] for k, c in getattr(self, children_name).items()
                }
            else:
                export_dict[children_name] = [c.export() for c in getattr(self, children_name)]

        return export_dict

    @classmethod
    def from_dict(cls, save_dict: dict[str, Any], **kwargs):
        raise NotImplementedError

    def render(self) -> str:
        raise NotImplementedError


class Word(Element):
    _exported_keys: list[str] = ["value", "confidence", "geometry", "objectness_score", "crop_orientation"]
    _children_names: list[str] = []

    def __init__(
        self,
        value: str,
        confidence: float,
        geometry: BoundingBox | np.ndarray,
        objectness_score: float,
        crop_orientation: dict[str, Any],
    ) -> None:
        super().__init__()
        self.value = value
        self.confidence = confidence
        self.geometry = geometry
        self.objectness_score = objectness_score
        self.crop_orientation = crop_orientation

    def render(self) -> str:
        return self.value

    def extra_repr(self) -> str:
        return f"value='{self.value}', confidence={self.confidence:.2}"

    @classmethod
    def from_dict(cls, save_dict: dict[str, Any], **kwargs):
        kwargs = {k: save_dict[k] for k in cls._exported_keys}
        return cls(**kwargs)


class Artefact(Element):
    _exported_keys: list[str] = ["geometry", "type", "confidence"]
    _children_names: list[str] = []

    def __init__(self, artefact_type: str, confidence: float, geometry: BoundingBox) -> None:
        super().__init__()
        self.geometry = geometry
        self.type = artefact_type
        self.confidence = confidence

    def render(self) -> str:
        return f"<[{self.type.upper()}]>"

    def extra_repr(self) -> str:
        return f"type='{self.type}', confidence={self.confidence:.2}"

    @classmethod
    def from_dict(cls, save_dict: dict[str, Any], **kwargs):
        return cls(artefact_type=save_dict["type"], confidence=save_dict["confidence"], geometry=save_dict["geometry"])


class LayoutElement(Element):
    _exported_keys: list[str] = ["geometry", "type", "confidence"]
    _children_names: list[str] = []

    def __init__(self, layout_type: str, confidence: float, geometry: BoundingBox | np.ndarray) -> None:
        super().__init__()
        self.geometry = geometry
        self.type = layout_type
        self.confidence = confidence

    def render(self) -> str:
        return f"<[{self.type.upper()}]>"

    def extra_repr(self) -> str:
        return f"type='{self.type}', confidence={self.confidence:.2}"

    @classmethod
    def from_dict(cls, save_dict: dict[str, Any], **kwargs):
        kwargs = {k: save_dict[k] for k in cls._exported_keys}
        return cls(layout_type=kwargs["type"], confidence=kwargs["confidence"], geometry=kwargs["geometry"])


class TableCell(Element):
    _exported_keys: list[str] = [
        "geometry",
        "value",
        "confidence",
        "row_start",
        "row_end",
        "col_start",
        "col_end",
        "objectness_score",
    ]
    _children_names: list[str] = []

    def __init__(
        self,
        value: str,
        confidence: float,
        geometry: BoundingBox | np.ndarray,
        row_start: int,
        row_end: int,
        col_start: int,
        col_end: int,
        objectness_score: float | None = None,
    ) -> None:
        super().__init__()
        self.value = value
        self.confidence = confidence
        self.geometry = geometry
        self.row_start = row_start
        self.row_end = row_end
        self.col_start = col_start
        self.col_end = col_end
        self.objectness_score = objectness_score

    @property
    def row_span(self) -> int:
        return self.row_end - self.row_start + 1

    @property
    def col_span(self) -> int:
        return self.col_end - self.col_start + 1

    def render(self) -> str:
        return self.value

    def extra_repr(self) -> str:
        return f"value='{self.value}', rows=({self.row_start}, {self.row_end}), cols=({self.col_start}, {self.col_end})"

    @classmethod
    def from_dict(cls, save_dict: dict[str, Any], **kwargs):
        kwargs = {k: save_dict[k] for k in cls._exported_keys if k != "objectness_score"}
        return cls(**kwargs, objectness_score=save_dict.get("objectness_score"))


class Table(Element):
    _exported_keys: list[str] = ["geometry", "num_rows", "num_cols", "confidence"]
    _children_names: list[str] = ["cells"]
    cells: list[TableCell] = []

    def __init__(
        self,
        cells: list[TableCell],
        num_rows: int,
        num_cols: int,
        geometry: BoundingBox | np.ndarray,
        confidence: float = 1.0,
    ) -> None:
        super().__init__(cells=cells)
        self.num_rows = num_rows
        self.num_cols = num_cols
        self.geometry = geometry
        self.confidence = confidence

    def to_grid(self) -> list[list[str]]:
        grid = [["" for _ in range(self.num_cols)] for _ in range(self.num_rows)]
        for cell in sorted(self.cells, key=cmp_to_key(_reading_order)):
            if 0 <= cell.row_start < self.num_rows and 0 <= cell.col_start < self.num_cols and cell.value:
                current = grid[cell.row_start][cell.col_start]
                grid[cell.row_start][cell.col_start] = f"{current} {cell.value}" if current else cell.value
        return grid

    def render(self, row_break: str = "\n", col_break: str = "\t") -> str:
        return row_break.join(col_break.join(row) for row in self.to_grid())

    def extra_repr(self) -> str:
        return f"num_rows={self.num_rows}, num_cols={self.num_cols}, confidence={self.confidence:.2}"

    @classmethod
    def from_dict(cls, save_dict: dict[str, Any], **kwargs):
        kwargs = {k: save_dict[k] for k in cls._exported_keys}
        kwargs["cells"] = [TableCell.from_dict(cell) for cell in save_dict["cells"]]
        return cls(**kwargs)


class Formula(Element):
    _exported_keys: list[str] = ["geometry", "value", "confidence", "objectness_score"]
    _children_names: list[str] = []

    def __init__(
        self,
        value: str,
        confidence: float,
        geometry: BoundingBox | np.ndarray,
        objectness_score: float | None = None,
    ) -> None:
        super().__init__()
        self.value = value
        self.confidence = confidence
        self.geometry = geometry
        self.objectness_score = objectness_score

    def render(self) -> str:
        return self.value

    def extra_repr(self) -> str:
        return f"value='{self.value}', confidence={self.confidence:.2}"

    @classmethod
    def from_dict(cls, save_dict: dict[str, Any], **kwargs):
        kwargs = {k: save_dict[k] for k in cls._exported_keys if k != "objectness_score"}
        return cls(**kwargs, objectness_score=save_dict.get("objectness_score"))


class Line(Element):
    _exported_keys: list[str] = ["geometry", "objectness_score"]
    _children_names: list[str] = ["words"]
    words: list[Word] = []

    def __init__(
        self,
        words: list[Word],
        geometry: BoundingBox | np.ndarray | None = None,
        objectness_score: float | None = None,
    ) -> None:
        if geometry is None and not words:
            raise ValueError("the geometry of a line without any word can not be resolved, please pass it")
        if objectness_score is None:
            objectness_score = float(np.mean([w.objectness_score for w in words]))
        if geometry is None:
            box_resolution_fn = resolve_enclosing_rbbox if len(words[0].geometry) == 4 else resolve_enclosing_bbox
            geometry = box_resolution_fn([w.geometry for w in words])  # type: ignore[misc]

        super().__init__(words=words)
        self.geometry = geometry
        self.objectness_score = objectness_score

    def render(self) -> str:
        return " ".join(w.render() for w in self.words)

    @classmethod
    def from_dict(cls, save_dict: dict[str, Any], **kwargs):
        kwargs = {k: save_dict[k] for k in cls._exported_keys}
        kwargs.update({
            "words": [Word.from_dict(_dict) for _dict in save_dict["words"]],
        })
        return cls(**kwargs)


class Prediction(Word):
    def render(self) -> str:
        return self.value

    def extra_repr(self) -> str:
        return f"value='{self.value}', confidence={self.confidence:.2}, bounding_box={self.geometry}"


class Block(Element):
    _exported_keys: list[str] = ["geometry", "objectness_score"]
    _children_names: list[str] = ["lines", "artefacts"]
    lines: list[Line] = []
    artefacts: list[Artefact] = []

    def __init__(
        self,
        lines: list[Line] | None = None,
        artefacts: list[Artefact] | None = None,
        geometry: BoundingBox | np.ndarray | None = None,
        objectness_score: float | None = None,
    ) -> None:
        if lines is None:
            lines = []
        if artefacts is None:
            artefacts = []
        if geometry is None and not lines and not artefacts:
            raise ValueError("the geometry of a block without any line or artefact can not be resolved, please pass it")
        if objectness_score is None:
            scores = [w.objectness_score for line in lines for w in line.words] or [a.confidence for a in artefacts]
            objectness_score = float(np.mean(scores))
        if geometry is None:
            line_boxes = [word.geometry for line in lines for word in line.words]
            artefact_boxes = [artefact.geometry for artefact in artefacts]
            first_geometry = lines[0].geometry if lines else artefacts[0].geometry
            box_resolution_fn = resolve_enclosing_rbbox if len(first_geometry) == 4 else resolve_enclosing_bbox
            geometry = box_resolution_fn(line_boxes + artefact_boxes)  # type: ignore

        super().__init__(lines=lines, artefacts=artefacts)
        self.geometry = geometry
        self.objectness_score = objectness_score

    def render(self, line_break: str = "\n") -> str:
        return line_break.join(line.render() for line in self.lines)

    @classmethod
    def from_dict(cls, save_dict: dict[str, Any], **kwargs):
        kwargs = {k: save_dict[k] for k in cls._exported_keys}
        kwargs.update({
            "lines": [Line.from_dict(_dict) for _dict in save_dict["lines"]],
            "artefacts": [Artefact.from_dict(_dict) for _dict in save_dict["artefacts"]],
        })
        return cls(**kwargs)


class Page(PageExportsMixin, Element):
    _exported_keys: list[str] = ["page_idx", "dimensions", "orientation", "language"]
    _children_names: list[str] = ["blocks", "layout", "tables", "formulas"]
    blocks: list[Block] = []
    layout: list[LayoutElement] = []
    tables: list[Table] = []
    formulas: list[Formula] = []

    page = _page_image_property

    def __init__(
        self,
        page: PageImage,
        blocks: list[Block],
        page_idx: int,
        dimensions: tuple[int, int],
        orientation: dict[str, Any] | None = None,
        language: dict[str, Any] | None = None,
        layout: list[LayoutElement] | None = None,
        tables: list[Table] | None = None,
        formulas: list[Formula] | None = None,
    ) -> None:
        super().__init__(
            blocks=blocks,
            layout=layout if layout is not None else [],
            tables=tables if tables is not None else [],
            formulas=formulas if formulas is not None else [],
        )
        self.page = page
        self.page_idx = page_idx
        self.dimensions = dimensions
        self.orientation = orientation if isinstance(orientation, dict) else dict(value=None, confidence=None)
        self.language = language if isinstance(language, dict) else dict(value=None, confidence=None)

    def extra_repr(self) -> str:
        return f"dimensions={self.dimensions}"

    def show(self, interactive: bool = True, preserve_aspect_ratio: bool = False, **kwargs) -> None:
        requires_package("matplotlib", "`.show()` requires matplotlib & mplcursors installed")
        requires_package("mplcursors", "`.show()` requires matplotlib & mplcursors installed")
        import matplotlib.pyplot as plt

        show_kwargs = {k: kwargs.pop(k) for k in ("words_only", "display_artefacts", "display_layout") if k in kwargs}
        visualize_page(
            self.export(),
            self.page,
            interactive=interactive,
            preserve_aspect_ratio=preserve_aspect_ratio,
            **show_kwargs,
        )
        plt.show(**kwargs)

    def synthesize(self, **kwargs) -> np.ndarray:
        return synthesize_page(self.export(), **kwargs)

    @classmethod
    def from_dict(cls, save_dict: dict[str, Any], page: np.ndarray | None = None, **kwargs):
        _kwargs: dict[str, Any] = {k: save_dict[k] for k in cls._exported_keys}
        _kwargs.update({
            "blocks": [Block.from_dict(block_dict) for block_dict in save_dict["blocks"]],
            "layout": [LayoutElement.from_dict(region_dict) for region_dict in save_dict.get("layout", [])],
            "tables": [Table.from_dict(table_dict) for table_dict in save_dict.get("tables", [])],
            "formulas": [Formula.from_dict(formula_dict) for formula_dict in save_dict.get("formulas", [])],
        })
        return cls(page=_empty_page_image(page), **_kwargs)


class KIEPage(KIEPageExportsMixin, Element):
    _exported_keys: list[str] = ["page_idx", "dimensions", "orientation", "language"]
    _children_names: list[str] = ["predictions", "layout"]
    predictions: dict[str, list[Prediction]] = {}
    layout: list[LayoutElement] = []

    page = _page_image_property

    def __init__(
        self,
        page: PageImage,
        predictions: dict[str, list[Prediction]],
        page_idx: int,
        dimensions: tuple[int, int],
        orientation: dict[str, Any] | None = None,
        language: dict[str, Any] | None = None,
        layout: list[LayoutElement] | None = None,
    ) -> None:
        super().__init__(predictions=predictions, layout=layout if layout is not None else [])
        self.page = page
        self.page_idx = page_idx
        self.dimensions = dimensions
        self.orientation = orientation if isinstance(orientation, dict) else dict(value=None, confidence=None)
        self.language = language if isinstance(language, dict) else dict(value=None, confidence=None)

    def extra_repr(self) -> str:
        return f"dimensions={self.dimensions}"

    def show(self, interactive: bool = True, preserve_aspect_ratio: bool = False, **kwargs) -> None:
        requires_package("matplotlib", "`.show()` requires matplotlib & mplcursors installed")
        requires_package("mplcursors", "`.show()` requires matplotlib & mplcursors installed")
        import matplotlib.pyplot as plt

        show_kwargs = {k: kwargs.pop(k) for k in ("words_only", "display_artefacts", "display_layout") if k in kwargs}
        visualize_kie_page(
            self.export(),
            self.page,
            interactive=interactive,
            preserve_aspect_ratio=preserve_aspect_ratio,
            **show_kwargs,
        )
        plt.show(**kwargs)

    def synthesize(self, **kwargs) -> np.ndarray:
        return synthesize_kie_page(self.export(), **kwargs)

    @classmethod
    def from_dict(cls, save_dict: dict[str, Any], page: np.ndarray | None = None, **kwargs):
        _kwargs: dict[str, Any] = {k: save_dict[k] for k in cls._exported_keys}
        _kwargs.update({
            "predictions": {
                class_name: [Prediction.from_dict(pred) for pred in preds]
                for class_name, preds in save_dict["predictions"].items()
            },
            "layout": [LayoutElement.from_dict(region_dict) for region_dict in save_dict.get("layout", [])],
        })
        return cls(page=_empty_page_image(page), **_kwargs)


class Document(DocumentExportsMixin, Element):
    _children_names: list[str] = ["pages"]
    pages: list[Page] = []

    def __init__(
        self,
        pages: list[Page],
    ) -> None:
        super().__init__(pages=pages)

    def show(self, **kwargs) -> None:
        for result in self.pages:
            result.show(**kwargs)

    def synthesize(self, **kwargs) -> list[np.ndarray]:
        return [page.synthesize(**kwargs) for page in self.pages]

    _page_cls: Any = Page

    @classmethod
    def from_dict(cls, save_dict: dict[str, Any], pages: list[np.ndarray] | None = None, **kwargs):
        _kwargs: dict[str, Any] = {k: save_dict[k] for k in cls._exported_keys}
        _kwargs.update({
            "pages": [
                cls._page_cls.from_dict(page_dict, page=None if pages is None else pages[idx])
                for idx, page_dict in enumerate(save_dict["pages"])
            ]
        })
        return cls(**_kwargs)


class KIEDocument(Document):
    _children_names: list[str] = ["pages"]
    _page_cls: Any = KIEPage
    pages: list[KIEPage] = []  # type: ignore[assignment]

    def __init__(
        self,
        pages: list[KIEPage],
    ) -> None:
        super().__init__(pages=pages)  # type: ignore[arg-type]
