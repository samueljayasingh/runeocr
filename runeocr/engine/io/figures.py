import hashlib
import os
import weakref
from base64 import b64encode
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import cv2
import numpy as np

from runeocr.engine.utils.geometry import extract_crops, extract_rcrops

if TYPE_CHECKING:  # pragma: no cover
    from runeocr.engine.io.elements import LayoutElement, Page

__all__ = [
    "IMAGE_FORMATS",
    "IMAGE_MODES",
    "FigureEncoder",
    "crop_layout_region",
    "encode_crop",
    "is_picture_label",
    "is_picture_region",
    "picture_regions",
]

IMAGE_MODES = ("none", "placeholder", "embedded", "referenced")
IMAGE_FORMATS = ("png", "jpg", "jpeg", "webp")


def is_picture_label(label: str | None) -> bool:
    from runeocr.engine.models.reading_order import layout_label_role, normalize_layout_label

    return layout_label_role(label) == "float" and normalize_layout_label(label) != "table"


def is_picture_region(region: "LayoutElement") -> bool:
    return is_picture_label(getattr(region, "type", None))


def picture_regions(page: "Page") -> list["LayoutElement"]:
    from runeocr.engine.models.reading_order.base import _box_areas, _pairwise_overlaps, _to_boxes

    regions = [region for region in (getattr(page, "layout", None) or []) if is_picture_region(region)]
    if len(regions) < 2:
        return regions
    boxes = _to_boxes([region.geometry for region in regions])
    inter_w, inter_h = _pairwise_overlaps(boxes, boxes)
    areas = _box_areas(boxes)
    inside = inter_w * inter_h >= 0.5 * areas[:, None]
    rank = np.empty(len(regions), dtype=int)
    rank[np.argsort(-areas, kind="stable")] = np.arange(len(regions))
    nested = (inside & (rank[None, :] < rank[:, None])).any(axis=1)
    return [region for region, skip in zip(regions, nested) if not skip]


def _check_padding(padding: float) -> None:
    if not padding >= 0:
        raise ValueError(f"the padding should be a non-negative relative margin, got {padding}")


def _check_quality(quality: int) -> None:
    if not 0 <= quality <= 100:
        raise ValueError(f"the encoding quality should be between 0 and 100, got {quality}")


def _normalize_path_prefix(path_prefix: "str | os.PathLike[str]") -> str:
    prefix = os.fspath(path_prefix).replace("\\", "/")
    if prefix and not prefix.endswith("/"):
        prefix += "/"
    return prefix


def _pad_geometry(points: np.ndarray, padding: float) -> np.ndarray:
    if padding == 0:
        return points
    center = points.mean(axis=0, keepdims=True)
    return np.clip(center + (points - center) * (1 + 2 * padding), 0, 1)


def crop_layout_region(
    page_img: np.ndarray | None,
    geometry: Any,
    padding: float = 0.0,
) -> np.ndarray | None:
    _check_padding(padding)
    if page_img is None or page_img.size == 0:
        return None
    points = np.asarray(geometry, dtype=np.float32).reshape(-1, 2)
    if points.shape[0] not in (2, 4):
        return None
    points = _pad_geometry(points, padding)
    if points.shape[0] == 2:
        box = np.array(
            [[points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()]], dtype=np.float32
        )
        crops = extract_crops(page_img, box)
    else:
        crops = extract_rcrops(page_img, points[None, ...].astype(np.float32))
    if len(crops) == 0 or crops[0].size == 0 or min(crops[0].shape[:2]) < 2:
        return None
    return crops[0]


def encode_crop(crop: np.ndarray, image_format: str = "png", quality: int = 95) -> bytes:
    if image_format not in IMAGE_FORMATS:
        raise ValueError(f"unsupported image format '{image_format}', should be one of {list(IMAGE_FORMATS)}")
    _check_quality(quality)
    extension = ".jpg" if image_format in ("jpg", "jpeg") else f".{image_format}"
    params: list[int] = []
    if extension == ".jpg":
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    elif extension == ".webp":
        params = [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)]
    array = crop
    if np.issubdtype(array.dtype, np.floating):
        array = (array * 255).round().clip(0, 255).astype(np.uint8)
    if array.ndim == 3 and array.shape[2] == 3:
        array = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    elif array.ndim == 3 and array.shape[2] == 4:
        array = cv2.cvtColor(array, cv2.COLOR_RGBA2BGRA)
    success, buffer = cv2.imencode(extension, array, params)
    if not success:  # pragma: no cover
        raise RuntimeError(f"failed to encode a figure crop as '{image_format}'")
    return buffer.tobytes()


class FigureEncoder:
    def __init__(
        self,
        mode: str = "placeholder",
        image_dir: str | Path | None = None,
        path_prefix: "str | os.PathLike[str] | None" = None,
        image_format: str = "png",
        quality: int = 95,
        padding: float = 0.0,
    ) -> None:
        if mode not in IMAGE_MODES:
            raise ValueError(f"unsupported image mode '{mode}', should be one of {list(IMAGE_MODES)}")
        if image_format not in IMAGE_FORMATS:
            raise ValueError(f"unsupported image format '{image_format}', should be one of {list(IMAGE_FORMATS)}")
        if mode == "referenced" and image_dir is None:
            raise ValueError("an 'image_dir' is required to export the figures in 'referenced' mode")
        _check_quality(quality)
        _check_padding(padding)
        self.mode = mode
        self.image_dir = Path(image_dir) if image_dir is not None else None
        if path_prefix is None:
            path_prefix = image_dir if image_dir is not None else ""
        self.path_prefix = _normalize_path_prefix(path_prefix)
        self.image_format = image_format
        self.quality = quality
        self.padding = padding
        self.written: list[Path] = []
        self._sources: "weakref.WeakKeyDictionary[Page, dict[int, tuple[weakref.ref[LayoutElement], str | None]]]" = (
            weakref.WeakKeyDictionary()
        )

    @classmethod
    def resolve(cls, images: "str | FigureEncoder | None") -> "FigureEncoder":
        if isinstance(images, FigureEncoder):
            return images
        if images == "referenced":
            raise ValueError(
                "the 'referenced' mode writes the figures to a directory, pass a configured encoder instead: "
                "images=FigureEncoder('referenced', image_dir='assets')"
            )
        return cls(mode="none" if images is None else images)

    @property
    def enabled(self) -> bool:
        return self.mode != "none"

    @property
    def materializes(self) -> bool:
        return self.mode in ("embedded", "referenced")

    def source(self, page: "Page", region: "LayoutElement", index: int) -> str | None:
        if not self.materializes:
            return None
        cache = self._sources.setdefault(page, {})
        cached = cache.get(id(region))
        if cached is not None and cached[0]() is region:
            return cached[1]
        source = self._encode(page, region, index)
        cache[id(region)] = (weakref.ref(region), source)
        return source

    def _encode(self, page: "Page", region: "LayoutElement", index: int) -> str | None:
        crop = crop_layout_region(getattr(page, "page", None), region.geometry, self.padding)
        if crop is None:
            return None
        payload = encode_crop(crop, self.image_format, self.quality)
        mime = "jpeg" if self.image_format in ("jpg", "jpeg") else self.image_format
        if self.mode == "embedded":
            return f"data:image/{mime};base64,{b64encode(payload).decode('ascii')}"
        extension = "jpg" if mime == "jpeg" else mime
        digest = hashlib.sha256(payload).hexdigest()[:8]
        name = f"page{getattr(page, 'page_idx', 0) + 1}_figure{index}-{digest}.{extension}"
        assert self.image_dir is not None
        self.image_dir.mkdir(parents=True, exist_ok=True)
        path = self.image_dir / name
        path.write_bytes(payload)
        if path not in self.written:
            self.written.append(path)
        return quote(f"{self.path_prefix}{name}", safe="/:")

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(mode='{self.mode}', image_dir={self.image_dir}, "
            f"image_format='{self.image_format}')"
        )
