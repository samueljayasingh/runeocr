import heapq
from collections.abc import Callable, Iterable, Sequence
from math import ceil, floor, isnan
from statistics import median_low
from typing import Any, Literal, TypeAlias, TypeVar

import cv2
import numpy as np
from langdetect import LangDetectException, detect_langs

from runeocr.engine.utils.geometry import rotate_image
from runeocr.engine.utils.multithreading import prefetch_chunks

__all__ = [
    "ConfidenceAggregation",
    "aggregate_confidence",
    "estimate_orientation",
    "get_language",
    "invert_data_structure",
    "mask_boxes",
    "rectify_crops",
    "rectify_loc_preds",
]

ConfidenceAggregation: TypeAlias = (
    Literal["mean", "min", "max", "median", "geometric_mean", "harmonic_mean"] | Callable[[np.ndarray], float]
)


def _geometric_mean(scores: np.ndarray) -> float:
    with np.errstate(divide="ignore"):
        return float(np.exp(np.mean(np.log(scores, dtype=np.float64))))


def _harmonic_mean(scores: np.ndarray) -> float:
    with np.errstate(divide="ignore"):
        return float(scores.size / np.sum(1.0 / scores.astype(np.float64)))


_CONFIDENCE_AGGREGATIONS: dict[str, Callable[[np.ndarray], Any]] = {
    "mean": np.mean,
    "min": np.min,
    "max": np.max,
    "median": np.median,
    "geometric_mean": _geometric_mean,
    "harmonic_mean": _harmonic_mean,
}


def _resolve_confidence_aggregation(method: ConfidenceAggregation) -> Callable[[np.ndarray], Any]:
    if callable(method):
        return method
    if not isinstance(method, str) or method not in _CONFIDENCE_AGGREGATIONS:
        raise ValueError(
            f"Unknown confidence aggregation {method!r}, expected a callable or one of {list(_CONFIDENCE_AGGREGATIONS)}"
        )
    return _CONFIDENCE_AGGREGATIONS[method]


def _confidence_aggregation_repr(method: ConfidenceAggregation) -> str:
    return repr(method) if isinstance(method, str) else getattr(method, "__name__", type(method).__name__)


def aggregate_confidence(
    scores: np.ndarray | Sequence[float],
    method: ConfidenceAggregation = "mean",
) -> float:
    aggregate = _resolve_confidence_aggregation(method)
    scores = np.asarray(scores).ravel()
    if scores.size == 0:
        return 0.0
    value = float(np.asarray(aggregate(scores)).squeeze())
    return 0.0 if isnan(value) else min(max(value, 0.0), 1.0)


def get_max_width_length_ratio(contour: np.ndarray) -> float:
    _, (w, h), _ = cv2.minAreaRect(contour)
    if w == 0 or h == 0:
        return 0.0
    return max(w / h, h / w)


def estimate_orientation(
    img: np.ndarray,
    general_page_orientation: tuple[int, float] | None = None,
    n_ct: int = 70,
    ratio_threshold_for_lines: float = 3,
    min_confidence: float = 0.2,
    lower_area: int = 100,
) -> int:
    assert len(img.shape) == 3 and img.shape[-1] in [1, 3], f"Image shape {img.shape} not supported"

    if img.shape[-1] == 3:
        if np.issubdtype(img.dtype, np.floating):
            img = (img * 255).round().clip(0, 255).astype(np.uint8)
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray_img = cv2.medianBlur(gray_img, 5)
        thresh = cv2.threshold(gray_img, thresh=0, maxval=255, type=cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    else:
        thresh = img.astype(np.uint8)

    page_orientation, orientation_confidence = general_page_orientation or (0, 0.0)
    is_confident = page_orientation is not None and orientation_confidence >= min_confidence
    base_angle = page_orientation if is_confident else 0

    if is_confident:
        thresh = rotate_image(thresh, -base_angle)
    else:
        (h, w) = img.shape[:2]
        k_x = max(1, (floor(w / 100)))
        k_y = max(1, (floor(h / 100)))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_x, k_y))
        thresh = cv2.dilate(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    contours = heapq.nlargest(
        n_ct,
        (contour for contour in contours if cv2.contourArea(contour) > lower_area),
        key=get_max_width_length_ratio,
    )

    angles = []
    for contour in contours:
        _, (w, h), angle = cv2.minAreaRect(contour)

        if w < h:
            w, h = h, w
            angle -= 90

        while angle <= -90:
            angle += 180
        while angle > 90:
            angle -= 180

        if h > 0:
            if w / h > ratio_threshold_for_lines:
                angles.append(angle)
            elif w / h < 1 / ratio_threshold_for_lines:
                angles.append(angle - 90)

    if len(angles) == 0:
        skew_angle = 0
    else:
        median = -median_low(angles)
        skew_angle = -round(median) if abs(median) != 0 else 0

        if abs(skew_angle) == 90:
            skew_angle = 0

    final_angle = base_angle + skew_angle

    while final_angle > 180:
        final_angle -= 360
    while final_angle <= -180:
        final_angle += 360

    if is_confident:
        if abs(skew_angle) % 90 == 0:
            return page_orientation

        if abs(skew_angle) == abs(page_orientation) and page_orientation != 0:
            return page_orientation

    return int(
        final_angle
    )


def rectify_crops(
    crops: list[np.ndarray],
    orientations: list[int],
) -> list[np.ndarray]:
    orientations = [4 - pred if pred != 0 else 0 for pred in orientations]
    return (
        [crop if orientation == 0 else np.rot90(crop, orientation) for orientation, crop in zip(orientations, crops)]
        if len(orientations) > 0
        else []
    )


def rectify_loc_preds(
    page_loc_preds: np.ndarray,
    orientations: list[int],
) -> np.ndarray | None:
    return (
        np.stack(
            [
                np.roll(page_loc_pred, orientation, axis=0)
                for orientation, page_loc_pred in zip(orientations, page_loc_preds)
            ],
            axis=0,
        )
        if len(orientations) > 0
        else None
    )


def get_language(text: str) -> tuple[str, float]:
    try:
        lang = detect_langs(text.lower())[0]
    except LangDetectException:
        return "unknown", 0.0
    if len(text) <= 1 or (len(text) <= 5 and lang.prob <= 0.2):
        return "unknown", 0.0
    return lang.lang, lang.prob


def mask_boxes(img: np.ndarray, boxes: np.ndarray, fill_value: int = 255) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0:
        return img

    h, w = img.shape[:2]
    if boxes.ndim == 2:
        polys = np.empty((boxes.shape[0], 4, 2), dtype=np.float32)
        polys[:, 0] = boxes[:, [0, 1]]
        polys[:, 1] = boxes[:, [2, 1]]
        polys[:, 2] = boxes[:, [2, 3]]
        polys[:, 3] = boxes[:, [0, 3]]
    else:
        polys = boxes.copy()

    polys[..., 0] = np.clip(polys[..., 0] * w, 0, w)
    polys[..., 1] = np.clip(polys[..., 1] * h, 0, h)
    polys = polys.round().astype(np.int32)

    img = img.copy()
    color = (int(fill_value),) * (img.shape[2] if img.ndim == 3 else 1)
    cv2.fillPoly(img, list(polys), color=color)
    return img


def invert_data_structure(
    x: list[dict[str, Any]] | dict[str, list[Any]],
) -> list[dict[str, Any]] | dict[str, list[Any]]:
    if isinstance(x, dict):
        assert len({len(v) for v in x.values()}) <= 1, "All the lists in the dictionary should have the same length."
        return [dict(zip(x, t)) for t in zip(*x.values())]
    elif isinstance(x, list):
        return {k: [dic[k] for dic in x] for k in x[0]} if x else {}
    else:
        raise TypeError(f"Expected input to be either a dict or a list, got {type(x)} instead.")


_Output = TypeVar("_Output")


def merge_items(outputs: list[list[Any]]) -> list[Any]:
    return [item for output in outputs for item in output]


def merge_columns(outputs: list[Any]) -> Any:
    columns = [merge_items([output[col] for output in outputs]) for col in range(len(outputs[0]))]
    return tuple(columns) if isinstance(outputs[0], tuple) else columns


def predict_by_chunks(
    predict: Callable[[list[np.ndarray]], _Output],
    inputs: Sequence[np.ndarray] | Iterable[np.ndarray],
    chunk_size: int,
    batch_size: int = 1,
    merge: Callable[[list[_Output]], _Output] = merge_items,  # type: ignore[assignment]
) -> _Output:
    if isinstance(inputs, np.ndarray):
        return predict(inputs)  # type: ignore[arg-type]
    if isinstance(inputs, (list, tuple)) and len(inputs) <= chunk_size:
        return predict(list(inputs))
    size = ceil(chunk_size / batch_size) * batch_size
    outputs = []
    chunks = prefetch_chunks(inputs, size)
    try:
        for chunk in chunks:
            outputs.append(predict(chunk))
    finally:
        chunks.close()
    return merge(outputs) if outputs else predict([])
