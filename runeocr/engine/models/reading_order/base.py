import unicodedata
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from runeocr.engine.utils.geometry import estimate_page_angle, order_points
from runeocr.engine.utils.repr import NestedObject

__all__ = [
    "ReadingOrderPredictor",
    "assign_layout_labels",
    "deskew_reading_geometries",
    "detect_text_direction",
    "layout_label_role",
    "normalize_layout_label",
    "resolve_reading_segments",
    "sort_reading_order",
]

SUPPORTED_DIRECTIONS = ("auto", "ltr", "rtl", "ttb-rtl", "ttb-ltr")

RTL_LANGUAGES = {"ar", "arc", "ckb", "dv", "fa", "he", "iw", "ks", "ku", "nqo", "ps", "sd", "syr", "ug", "ur", "yi"}

_RTL_BIDI_CATEGORIES = {"R", "AL"}

_LABEL_ROLES = {
    **dict.fromkeys(("page_header", "header", "running_header"), "header"),
    **dict.fromkeys(("page_footer", "footer", "running_footer"), "footer"),
    "footnote": "footnote",
    "caption": "caption",
    **dict.fromkeys(("table", "picture", "figure", "image", "chart", "graphic"), "float"),
}
_FLOAT_LABELS = {label for label, role in _LABEL_ROLES.items() if role == "float"}
_FURNITURE_ROLES = ("header", "footer", "footnote")
_FLOAT_TEXT_LABELS = {f"{label}_text" for label in _FLOAT_LABELS}

_KEY_VALUE_MAX_VOTERS = 60
_KEY_VALUE_MAX_ASPECT = 8.0
_KEY_VALUE_MIN_GAP = 4.0


def normalize_layout_label(label: str | None) -> str:
    if label is None:
        return ""
    return "".join(c if c.isalnum() else "_" for c in label.strip().lower())


def layout_label_role(label: str | None) -> str:
    return _LABEL_ROLES.get(normalize_layout_label(label), "body")


def _float_text_label(label: str) -> str:
    return f"{label} text"


def detect_text_direction(texts: Iterable[str], language: str | None = None) -> str:
    rtl_count = ltr_count = 0
    for text in texts:
        if not isinstance(text, str):
            continue
        for char in text:
            bidi = unicodedata.bidirectional(char)
            rtl_count += bidi in _RTL_BIDI_CATEGORIES
            ltr_count += bidi == "L"
    if rtl_count == 0 and ltr_count == 0:
        rtl_hint = isinstance(language, str) and language.split("-")[0].lower() in RTL_LANGUAGES
        return "rtl" if rtl_hint else "ltr"
    return "rtl" if rtl_count > ltr_count else "ltr"


def _geometry_to_xyxy(geometry: Any) -> tuple[float, float, float, float]:
    pts = np.asarray(geometry, dtype=np.float64).reshape(-1, 2)
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def _to_boxes(geoms: Sequence[Any] | np.ndarray) -> np.ndarray:
    if isinstance(geoms, np.ndarray) and geoms.ndim == 2 and geoms.shape[1] >= 4:
        return geoms[:, :4].astype(np.float64)
    if isinstance(geoms, np.ndarray) and geoms.ndim == 3:
        return np.concatenate((geoms.min(axis=1), geoms.max(axis=1)), axis=-1).astype(np.float64)
    if len(geoms) == 0:
        return np.zeros((0, 4), dtype=np.float64)
    return np.asarray([_geometry_to_xyxy(geom) for geom in geoms], dtype=np.float64)


def _box_areas(boxes: np.ndarray) -> np.ndarray:
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def _pairwise_overlaps(boxes: np.ndarray, others: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inter_w = np.minimum(boxes[:, None, 2], others[None, :, 2]) - np.maximum(boxes[:, None, 0], others[None, :, 0])
    inter_h = np.minimum(boxes[:, None, 3], others[None, :, 3]) - np.maximum(boxes[:, None, 1], others[None, :, 1])
    return np.clip(inter_w, 0, None), np.clip(inter_h, 0, None)


def _is_inside(boxes: np.ndarray, idx: int, target: int, min_coverage: float = 0.5) -> bool:
    x0, y0, x1, y1 = boxes[idx]
    tx0, ty0, tx1, ty1 = boxes[target]
    inter = max(min(x1, tx1) - max(x0, tx0), 0.0) * max(min(y1, ty1) - max(y0, ty0), 0.0)
    return inter >= min_coverage * max((x1 - x0) * (y1 - y0), 1e-9)


def _to_canonical_ltr(boxes: np.ndarray, direction: str) -> np.ndarray:
    if direction == "ltr" or boxes.shape[0] == 0:
        return boxes
    x0, y0, x1, y1 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    pivot = float(x0.min() + x1.max())
    if direction == "rtl":
        return np.stack([pivot - x1, y0, pivot - x0, y1], axis=1)
    if direction == "ttb-ltr":
        return np.stack([y0, x0, y1, x1], axis=1)
    if direction == "ttb-rtl":
        return np.stack([y0, pivot - x1, y1, pivot - x0], axis=1)
    raise ValueError(f"invalid reading direction '{direction}', should be one of {SUPPORTED_DIRECTIONS[1:]}")


def _overlap_ratios(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    starts = starts.astype(np.float32, copy=False)
    ends = ends.astype(np.float32, copy=False)
    lengths = ends - starts
    inter = np.minimum(ends[:, None], ends[None, :])
    inter -= np.maximum(starts[:, None], starts[None, :])
    np.clip(inter, 0, None, out=inter)
    min_len = np.minimum(lengths, lengths[:, None])
    np.clip(min_len, 1e-9, None, out=min_len)
    inter /= min_len
    return inter


def _strict_rank(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    order = np.lexsort((np.arange(primary.shape[0]), secondary, primary))
    ranks = np.empty_like(order)
    ranks[order] = np.arange(order.shape[0])
    return ranks


def deskew_reading_geometries(
    geoms: Sequence[Any] | np.ndarray,
    region_geoms: Sequence[Any] | np.ndarray | None = None,
    page_shape: tuple[int, int] | None = None,
    angle_geoms: Sequence[Any] | np.ndarray | None = None,
    min_angle: float = 1.0,
) -> tuple[list[Any], list[Any]]:
    region_geoms = list(region_geoms) if region_geoms is not None else []
    pts = [np.asarray(geom, dtype=np.float64).reshape(-1, 2) for geom in geoms]
    if len(pts) == 0 or any(p.shape[0] != 4 for p in pts):
        return list(geoms), region_geoms
    height, width = page_shape if page_shape is not None else (1, 1)
    scale = np.array([width, height], dtype=np.float64)
    angle_pts = [
        np.asarray(geom, dtype=np.float64).reshape(-1, 2) for geom in (angle_geoms if angle_geoms is not None else [])
    ]
    if len(angle_pts) > 0 and all(p.shape[0] == 4 for p in angle_pts):
        angle = estimate_page_angle(np.stack(angle_pts) * scale)
    else:
        angle = estimate_page_angle(np.stack([order_points(p * scale) for p in pts]))
    if not np.isfinite(angle) or abs(angle) < min_angle or abs(angle) >= 45:
        return list(geoms), region_geoms
    theta = np.deg2rad(angle)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    center = (np.concatenate(pts, axis=0) * scale).mean(axis=0)

    def _rotate(points: np.ndarray) -> np.ndarray:
        if points.shape[0] != 4:
            (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0)
            points = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        return ((points * scale - center) @ rot.T + center) / scale

    regions = [_rotate(np.asarray(geom, dtype=np.float64).reshape(-1, 2)) for geom in region_geoms]
    return [_rotate(p) for p in pts], regions


def _covering_regions(
    boxes: np.ndarray,
    regions: np.ndarray,
    min_coverage: float,
    region_labels: Sequence[str | None] | None = None,
) -> list[int]:
    inter_w, inter_h = _pairwise_overlaps(boxes, regions)
    coverage = inter_w * inter_h / np.clip(_box_areas(boxes), 1e-9, None)[:, None]
    region_areas = _box_areas(regions)
    qualifies = coverage >= np.maximum(coverage.max(axis=1, keepdims=True) - 0.1, min_coverage)
    reg_w, reg_h = _pairwise_overlaps(regions, regions)
    nested = reg_w * reg_h >= 0.9 * np.clip(region_areas, 1e-9, None)[:, None]
    qualifies |= (coverage >= max(min_coverage, 0.75)) & nested[:, coverage.argmax(axis=1)].T
    ranked = np.where(qualifies, region_areas[None, :], np.inf)
    best = ranked.argmin(axis=1)
    result = [int(reg) if np.isfinite(ranked[idx, reg]) else -1 for idx, reg in enumerate(best)]
    if region_labels is None or len(region_labels) != regions.shape[0]:
        return result

    roles = [layout_label_role(label) for label in region_labels]
    is_float = np.array([role == "float" for role in roles], dtype=bool)
    is_furniture = np.array([role in _FURNITURE_ROLES for role in roles], dtype=bool)
    if not (is_float.any() and is_furniture.any()):
        return result
    furniture_ranked = np.where(qualifies & is_furniture[None, :], region_areas[None, :], np.inf)
    for idx, reg in enumerate(result):
        if reg >= 0 and is_float[reg] and np.isfinite(furniture_ranked[idx].min()):
            result[idx] = int(furniture_ranked[idx].argmin())
    return result


def _region_groups(regions: np.ndarray, labels: Sequence[str | None], min_overlap: float = 0.1) -> list[int]:
    norm = [normalize_layout_label(label) for label in labels]
    areas = _box_areas(regions)
    parent = list(range(regions.shape[0]))

    def _find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    for i, j in ((i, j) for i in range(len(parent)) for j in range(i + 1, len(parent)) if norm[i] == norm[j]):
        inter = max(min(regions[i, 2], regions[j, 2]) - max(regions[i, 0], regions[j, 0]), 0.0) * max(
            min(regions[i, 3], regions[j, 3]) - max(regions[i, 1], regions[j, 1]), 0.0
        )
        if inter > min_overlap * min(areas[i], areas[j]):
            parent[_find(i)] = _find(j)
    return [_find(idx) for idx in range(len(parent))]


def assign_layout_labels(
    geoms: Sequence[Any] | np.ndarray,
    layout_geoms: Sequence[Any] | np.ndarray,
    layout_labels: Sequence[str],
    min_coverage: float = 0.5,
    page_shape: tuple[int, int] | None = None,
    angle_geoms: Sequence[Any] | np.ndarray | None = None,
) -> list[str | None]:
    geoms, layout_geoms = deskew_reading_geometries(geoms, layout_geoms, page_shape=page_shape, angle_geoms=angle_geoms)
    boxes, regions = _to_boxes(geoms), _to_boxes(layout_geoms)
    if len(layout_labels) != regions.shape[0]:
        raise ValueError(f"Incompatible number of labels ({len(layout_labels)}) and regions ({regions.shape[0]})")
    if boxes.shape[0] == 0 or regions.shape[0] == 0:
        return [None] * boxes.shape[0]
    covering = _covering_regions(boxes, regions, min_coverage, layout_labels)
    return [str(layout_labels[reg]) if reg >= 0 else None for reg in covering]


def _key_value_rows(
    boxes: np.ndarray, voters: np.ndarray, split: float, y_overlap: np.ndarray, y_overlap_threshold: float, span: float
) -> bool:
    if np.count_nonzero(voters) > _KEY_VALUE_MAX_VOTERS:
        return False
    x0, y0, x1, y1 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    on_left = voters & ((x0 + x1) / 2 <= split)
    left, right = np.flatnonzero(on_left), np.flatnonzero(voters & ~on_left)
    height = float(np.median(y1[voters] - y0[voters]))
    if right.size == 0 or left.size == 0 or not height > 0:
        return False
    aspect = float(np.median((x1[right] - x0[right]) / np.maximum(y1[right] - y0[right], 1e-9)))
    if aspect >= _KEY_VALUE_MAX_ASPECT:
        return False
    level = y_overlap[np.ix_(right, left)] > y_overlap_threshold
    level &= x1[left][None, :] <= x0[right][:, None] + 0.02 * span
    paired = level.any(axis=1)
    if np.count_nonzero(paired) < 0.5 * right.size:
        return False
    ends = np.where(level, x1[left][None, :], -np.inf).max(axis=1)
    return float(np.median((x0[right][paired] - ends[paired]) / height)) >= _KEY_VALUE_MIN_GAP


def _column_gutter(
    boxes: np.ndarray, voters: np.ndarray, y_overlap: np.ndarray, y_overlap_threshold: float
) -> float | None:
    if np.count_nonzero(voters) < 3:
        voters = np.ones(boxes.shape[0], dtype=bool)
    x0, x1 = boxes[:, 0], boxes[:, 2]
    vx0, vx1, num_voters = x0[voters], x1[voters], int(np.count_nonzero(voters))
    if num_voters < 3:
        return None
    vy = (boxes[voters, 1] + boxes[voters, 3]) / 2
    left_edge = float(vx0.min())
    span = float(vx1.max()) - left_edge or 1.0
    tolerance = max(1, int(0.05 * num_voters))
    centers = (vx0 + vx1) / 2
    lo, hi = left_edge + 0.25 * span, left_edge + 0.75 * span
    for split in np.unique(vx1[(vx1 >= lo) & (vx1 <= hi)]):
        across = np.minimum(vx1 - split, split - vx0) > 0.02 * span
        on_left, on_right = ~across & (centers <= split), ~across & (centers > split)
        if not on_left.any() or not on_right.any():
            continue
        columns_y = vy[on_left | on_right]
        crossing = int(np.count_nonzero(across & (vy > columns_y.min()) & (vy < columns_y.max())))
        left = int(np.count_nonzero(centers <= split))
        if crossing <= tolerance and left >= 0.25 * num_voters and num_voters - left >= 0.25 * num_voters:
            beside = voters.copy()
            beside[np.flatnonzero(voters)[across]] = False
            if _key_value_rows(boxes, beside, float(split), y_overlap, y_overlap_threshold, span):
                return None
            return float(split)
    return None


def _detached_above(y0: np.ndarray, y1: np.ndarray, column: np.ndarray, top: float) -> np.ndarray:
    column = column[np.argsort(y0[column], kind="stable")]
    level = np.flatnonzero(y1[column] > top)
    if level.size == 0 or level[0] == 0:
        return column[:0]
    first = int(level[0])
    bottoms = np.maximum.accumulate(y1[column])
    gaps = y0[column[1:]] - bottoms[:-1]
    limit = max(3 * float(np.median(gaps[first:])) if gaps[first:].size else 0.0, float(np.median(y1 - y0)))
    while first > 0 and gaps[first - 1] <= limit:
        first -= 1
    return column[:first] if first > 0 and top - bottoms[first - 1] > limit else column[:0]


def _topological_order(
    boxes: np.ndarray, x_overlap_threshold: float, y_overlap_threshold: float, voters: np.ndarray | None = None
) -> list[int]:
    num_boxes = boxes.shape[0]
    if num_boxes <= 1:
        return list(range(num_boxes))

    x0, y0, x1, y1 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x_overlap = _overlap_ratios(x0, x1)
    y_overlap = _overlap_ratios(y0, y1)
    x_rank, y_rank = _strict_rank(x0, x1), _strict_rank(y0, y1)

    x_linked = x_overlap > x_overlap_threshold
    edges = y_rank[:, None] < y_rank[None, :]
    edges &= x_linked
    same_row = y_overlap > y_overlap_threshold
    same_row &= ~x_linked
    same_row &= x_rank[:, None] < x_rank[None, :]
    best_left = np.max(y_overlap, axis=0, where=same_row, initial=0.0)
    weak_i, weak_j = np.nonzero(same_row & (y_overlap < best_left[None, :] - 0.1))
    if weak_i.size > 0:
        cols = np.unique(weak_j)
        best = np.argmax(np.where(same_row[:, cols], y_overlap[:, cols], -1.0), axis=0)
        other_row = y_overlap[weak_i, best[np.searchsorted(cols, weak_j)]] <= y_overlap_threshold
        same_row[weak_i[other_row], weak_j[other_row]] = False
    edges |= same_row
    del same_row
    np.fill_diagonal(edges, False)

    span = float(x1.max() - x0.min()) or 1.0
    spanning = (x1 - x0) > 0.5 * span
    gutter = _column_gutter(
        boxes, np.ones(num_boxes, dtype=bool) if voters is None else voters, y_overlap, y_overlap_threshold
    )
    multi_column = gutter is not None
    crossing = np.zeros(num_boxes, dtype=bool)
    after_gutter = np.zeros(num_boxes, dtype=int)
    if gutter is not None:
        crossing = np.minimum(x1 - gutter, gutter - x0) > 0.02 * span
        after = x0 >= gutter - 0.02 * span
        before = ~after & ~crossing
        if np.count_nonzero(after) >= 2 and np.count_nonzero(before) >= 2:
            after_gutter = after.astype(int)
            after_gutter[_detached_above(y0, y1, np.flatnonzero(after), float(y0[before].min()))] = 0
    bridging = spanning | crossing
    col_edges = np.triu(x_linked, 1)
    col_edges &= ~bridging[:, None]
    col_edges &= ~bridging[None, :]
    component = connected_components(csr_matrix(col_edges), directed=False, return_labels=True)[1]

    def _continuation(last: int, ready: np.ndarray) -> np.ndarray:
        if multi_column:
            below = ready[(x_overlap[last, ready] > x_overlap_threshold) & (y0[ready] >= y0[last])]
            if below.size > 0:
                return below
        level = ready[y_overlap[last, ready] > y_overlap_threshold]
        if level.size > 0 or spanning[last]:
            return level if level.size > 0 else ready
        same_column = ready[component[ready] == component[last]]
        return same_column if same_column.size > 0 else ready

    in_degree = edges.sum(axis=0)
    emitted = np.zeros(num_boxes, dtype=bool)
    order: list[int] = []
    while len(order) < num_boxes:
        ready = np.flatnonzero((in_degree == 0) & ~emitted)
        if ready.size == 0:
            candidates = np.flatnonzero(~emitted)
        else:
            ready = ready[after_gutter[ready] == after_gutter[ready].min()]
            candidates = _continuation(order[-1], ready) if order else ready
        next_idx = int(candidates[np.lexsort((x0[candidates], y0[candidates], after_gutter[candidates]))[0]])
        order.append(next_idx)
        emitted[next_idx] = True
        in_degree = in_degree - edges[next_idx]
    return order


def _outer_floats(idcs: list[int], boxes: np.ndarray, labels: list[str]) -> list[int]:
    areas = _box_areas(boxes)
    floats = [idx for idx in idcs if labels[idx] in _FLOAT_LABELS]
    return [
        idx
        for idx in floats
        if not any(areas[other] > areas[idx] and _is_inside(boxes, idx, other) for other in floats)
    ]


def _float_members(idcs: list[int], boxes: np.ndarray, labels: list[str]) -> dict[int, list[int]]:
    areas = _box_areas(boxes)
    outer = _outer_floats(idcs, boxes, labels)
    members: dict[int, list[int]] = {}
    for idx in idcs:
        if idx in outer:
            continue
        containers = [flt for flt in outer if areas[flt] > areas[idx] and _is_inside(boxes, idx, flt)]
        if containers:
            members.setdefault(min(containers, key=lambda flt: areas[flt]), []).append(idx)
    return members


def _stands_beside(boxes: np.ndarray, run: list[int], region: list[int]) -> bool:
    rx0, ry0 = boxes[run, 0].min(), boxes[run, 1].min()
    rx1, ry1 = boxes[run, 2].max(), boxes[run, 3].max()
    for x0, y0, x1, y1 in boxes[region]:
        if min(y1, ry1) - max(y0, ry0) < 0.5 * max(y1 - y0, 1e-9):
            continue
        if min(x1, rx1) - max(x0, rx0) <= 0.1 * max(min(x1 - x0, rx1 - rx0), 1e-9):
            return True
    return False


def _defer_floats(
    order: list[int],
    labels: list[str],
    members: dict[int, list[int]],
    groups: Sequence[int],
    boxes: np.ndarray | None = None,
) -> list[int]:
    inner = {idx for idcs in members.values() for idx in idcs}

    def _is_float(idx: int) -> bool:
        return labels[idx] in _FLOAT_LABELS or labels[idx] in _FLOAT_TEXT_LABELS or idx in inner

    out = list(order)
    pos = 0
    while pos < len(out):
        if not _is_float(out[pos]):
            pos += 1
            continue
        end = pos
        while end < len(out) and _is_float(out[end]):
            end += 1
        group = int(groups[out[pos - 1]]) if pos > 0 else -1
        interrupts = group >= 0 and end < len(out) and int(groups[out[end]]) == group
        if interrupts and boxes is not None:
            region = [idx for idx in out if int(groups[idx]) == group and not _is_float(idx)]
            interrupts = _stands_beside(boxes, out[pos:end], region)
        if not interrupts:
            pos = end
            continue
        stop = end
        while stop < len(out) and not _is_float(out[stop]) and int(groups[out[stop]]) == group:
            stop += 1
        out[pos:stop] = out[end:stop] + out[pos:end]
        pos = stop - (end - pos)
    return out


def _caption_distance(caption: Sequence[float], target: Sequence[float]) -> float:
    x_gap = max(target[0] - caption[2], caption[0] - target[2], 0.0)
    y_gap = max(target[1] - caption[3], caption[1] - target[3], 0.0)
    return y_gap + 2 * x_gap


def _caption_units(caption_idcs: list[int], region_groups: Sequence[int] | None) -> list[list[int]]:
    units: list[list[int]] = []
    by_group: dict[int, list[int]] = {}
    for cap in caption_idcs:
        group = -1 if region_groups is None else int(region_groups[cap])
        if group < 0:
            units.append([cap])
        elif group in by_group:
            by_group[group].append(cap)
        else:
            by_group[group] = [cap]
            units.append(by_group[group])
    return units


def _attach_captions(
    order: list[int],
    caption_idcs: list[int],
    boxes: np.ndarray,
    labels: list[str],
    max_distance: float,
    region_groups: Sequence[int] | None = None,
) -> list[int]:
    captions = set(caption_idcs)
    float_idcs = _outer_floats(order, boxes, labels)
    below: dict[int, set[int]] = {}

    def _read_after(target: int, unit: list[int]) -> int:
        attached = below.setdefault(target, set())
        pos = order.index(target) + 1
        while pos < len(order) and (
            order[pos] in attached or (order[pos] not in captions and _is_inside(boxes, order[pos], target))
        ):
            pos += 1
        attached.update(unit)
        return pos

    for unit in _caption_units(caption_idcs, region_groups):
        cx0, cy0 = boxes[unit, 0].min(), boxes[unit, 1].min()
        cx1, cy1 = boxes[unit, 2].max(), boxes[unit, 3].max()
        target, best_dist = -1, float("inf")
        for flt in float_idcs:
            dist = _caption_distance((cx0, cy0, cx1, cy1), boxes[flt])
            if dist < best_dist:
                target, best_dist = flt, dist
        if target >= 0 and best_dist <= max_distance:
            above = (cy0 + cy1) / 2 <= (boxes[target, 1] + boxes[target, 3]) / 2
            pos = order.index(target) if above else _read_after(target, unit)
        else:
            in_column = [idx for idx in order if min(boxes[idx, 2], cx1) - max(boxes[idx, 0], cx0) > 0]
            above_idcs = [idx for idx in in_column if (boxes[idx, 1] + boxes[idx, 3]) / 2 < cy0]
            if above_idcs:
                pos = _read_after(max(above_idcs, key=lambda idx: boxes[idx, 3]), unit)
            else:
                fallback = next((i for i, idx in enumerate(order) if boxes[idx, 1] >= cy0), len(order))
                pos = min((order.index(idx) for idx in in_column), default=fallback)
        order[pos:pos] = unit
    return order


def _canonical_boxes(
    geoms: Sequence[Any] | np.ndarray,
    direction: str,
    labels: Sequence[str | None] | None,
    region_groups: Sequence[int] | None,
    page_shape: tuple[int, int] | None,
    angle_geoms: Sequence[Any] | np.ndarray | None,
) -> np.ndarray:
    if direction not in SUPPORTED_DIRECTIONS[1:]:
        raise ValueError(f"invalid reading direction '{direction}', should be one of {SUPPORTED_DIRECTIONS[1:]}")
    geoms, _ = deskew_reading_geometries(geoms, page_shape=page_shape, angle_geoms=angle_geoms)
    boxes = _to_boxes(geoms)
    if labels is not None and len(labels) != boxes.shape[0]:
        raise ValueError(f"Incompatible number of labels ({len(labels)}) and geometries ({boxes.shape[0]})")
    if region_groups is not None and len(region_groups) != boxes.shape[0]:
        raise ValueError(
            f"Incompatible number of region groups ({len(region_groups)}) and geometries ({boxes.shape[0]})"
        )
    return _to_canonical_ltr(boxes, direction)


def _sort(
    canonical: np.ndarray,
    labels: Sequence[str | None] | None,
    x_overlap_threshold: float,
    y_overlap_threshold: float,
    caption_max_distance: float,
    column_voters: Sequence[bool] | None,
    region_groups: Sequence[int] | None,
) -> list[int]:
    num_boxes = canonical.shape[0]
    if num_boxes <= 1:
        return list(range(num_boxes))
    voters = np.ones(num_boxes, dtype=bool) if column_voters is None else np.asarray(column_voters, dtype=bool)

    def _order(idcs: list[int]) -> list[int]:
        sub_order = _topological_order(canonical[idcs], x_overlap_threshold, y_overlap_threshold, voters[idcs])
        return [idcs[i] for i in sub_order]

    if labels is None:
        return _order(list(range(num_boxes)))

    norm_labels = [normalize_layout_label(label) for label in labels]
    groups: dict[str, list[int]] = {"header": [], "body": [], "caption": [], "footnote": [], "footer": []}
    for idx, label in enumerate(norm_labels):
        role = layout_label_role(label)
        groups["body" if role == "float" else role].append(idx)

    members = _float_members(groups["body"], canonical, norm_labels)
    owner = {idx: flt for flt, idcs in members.items() for idx in idcs}
    body_order = _order(groups["body"])
    inside = {flt: [idx for idx in body_order if owner.get(idx) == flt] for flt in members}
    body_order = [elt for idx in body_order if idx not in owner for elt in (idx, *inside.get(idx, []))]
    if region_groups is not None:
        body_order = _defer_floats(body_order, norm_labels, members, region_groups, canonical)
    body_order = _attach_captions(
        body_order, _order(groups["caption"]), canonical, norm_labels, caption_max_distance, region_groups
    )
    return _order(groups["header"]) + body_order + _order(groups["footnote"]) + _order(groups["footer"])


def sort_reading_order(
    geoms: Sequence[Any] | np.ndarray,
    direction: str = "ltr",
    labels: Sequence[str | None] | None = None,
    x_overlap_threshold: float = 0.2,
    y_overlap_threshold: float = 0.5,
    caption_max_distance: float = 0.1,
    page_shape: tuple[int, int] | None = None,
    angle_geoms: Sequence[Any] | np.ndarray | None = None,
    column_voters: Sequence[bool] | None = None,
    region_groups: Sequence[int] | None = None,
) -> list[int]:
    canonical = _canonical_boxes(geoms, direction, labels, region_groups, page_shape, angle_geoms)
    return _sort(
        canonical, labels, x_overlap_threshold, y_overlap_threshold, caption_max_distance, column_voters, region_groups
    )


class _SegmentJoins:
    def __init__(
        self,
        boxes: np.ndarray,
        norm_labels: list[str],
        region_groups: Sequence[int] | None,
        x_overlap_threshold: float,
        y_overlap_threshold: float,
    ) -> None:
        self.boxes, self.labels, self.groups = boxes, norm_labels, region_groups
        self.roles = [layout_label_role(label) for label in norm_labels]
        self.median_height = float(np.median(boxes[:, 3] - boxes[:, 1]))
        self.x_overlap_threshold, self.y_overlap_threshold = x_overlap_threshold, y_overlap_threshold

    @staticmethod
    def _overlap(start: float, end: float, other_start: float, other_end: float) -> float:
        inter = min(end, other_end) - max(start, other_start)
        return inter / max(min(end - start, other_end - other_start), 1e-9)

    def _same_region(self, prev: int, cur: int) -> bool:
        return self.groups is None or self.groups[prev] == self.groups[cur]

    def compatible(self, prev: int, cur: int) -> bool:
        return self.labels[prev] == self.labels[cur] and self.roles[cur] != "float" and self._same_region(prev, cur)

    def stacked(self, row: np.ndarray, cur: int, paragraph_gap: float) -> bool:
        box = self.boxes[cur]
        return (
            self._overlap(row[0], row[2], box[0], box[2]) > self.x_overlap_threshold
            and box[1] - row[3] <= paragraph_gap * self.median_height
        )

    def same_row(self, prev: int, cur: int, row_gap: float, aspect: float) -> bool:
        box, prev_box = self.boxes[cur], self.boxes[prev]
        return (
            self._overlap(prev_box[1], prev_box[3], box[1], box[3]) > self.y_overlap_threshold
            and box[0] > prev_box[0]
            and (
                (box[0] - prev_box[2]) * aspect <= row_gap * self.median_height
                or (
                    self.groups is not None
                    and self.groups[cur] >= 0
                    and self._same_region(prev, cur)
                    and self.roles[cur] == "body"
                )
            )
        )


def resolve_reading_segments(
    geoms: Sequence[Any] | np.ndarray,
    direction: str = "ltr",
    labels: Sequence[str | None] | None = None,
    x_overlap_threshold: float = 0.2,
    y_overlap_threshold: float = 0.5,
    caption_max_distance: float = 0.1,
    paragraph_gap: float = 0.8,
    page_shape: tuple[int, int] | None = None,
    angle_geoms: Sequence[Any] | np.ndarray | None = None,
    column_voters: Sequence[bool] | None = None,
    region_groups: Sequence[int] | None = None,
    row_gap: float = 1.5,
) -> list[list[int]]:
    upright, _ = deskew_reading_geometries(geoms, page_shape=page_shape, angle_geoms=angle_geoms)
    order = sort_reading_order(
        upright,
        direction=direction,
        labels=labels,
        x_overlap_threshold=x_overlap_threshold,
        y_overlap_threshold=y_overlap_threshold,
        caption_max_distance=caption_max_distance,
        column_voters=column_voters,
        region_groups=region_groups,
    )
    if len(order) == 0:
        return []
    canonical = _to_canonical_ltr(_to_boxes(upright), direction)
    aspect = 1.0
    if page_shape is not None and page_shape[0] > 0 and page_shape[1] > 0:
        aspect = page_shape[0] / page_shape[1] if direction.startswith("ttb") else page_shape[1] / page_shape[0]
    norm_labels = [normalize_layout_label(labels[idx] if labels is not None else None) for idx in range(len(order))]
    joins = _SegmentJoins(canonical, norm_labels, region_groups, x_overlap_threshold, y_overlap_threshold)
    segments: list[list[int]] = [[order[0]]]
    row = canonical[order[0]].copy()
    for prev, cur in zip(order[:-1], order[1:]):
        stacked, same_row = joins.stacked(row, cur, paragraph_gap), joins.same_row(prev, cur, row_gap, aspect)
        joined = joins.compatible(prev, cur) and (stacked or same_row)
        if joined:
            segments[-1].append(cur)
        else:
            segments.append([cur])
        box = canonical[cur]
        row = (
            np.concatenate((np.minimum(row[:2], box[:2]), np.maximum(row[2:], box[2:])))
            if joined and same_row and not stacked
            else box.copy()
        )
    return segments


class ReadingOrderPredictor(NestedObject):
    def __init__(
        self,
        direction: str = "auto",
        x_overlap_threshold: float = 0.2,
        y_overlap_threshold: float = 0.5,
        caption_max_distance: float = 0.1,
    ) -> None:
        if direction not in SUPPORTED_DIRECTIONS:
            raise ValueError(f"invalid reading direction '{direction}', should be one of {SUPPORTED_DIRECTIONS}")
        self.direction = direction
        self.x_overlap_threshold = x_overlap_threshold
        self.y_overlap_threshold = y_overlap_threshold
        self.caption_max_distance = caption_max_distance

    def resolve_direction(self, texts: Iterable[str] | None = None, language: str | None = None) -> str:
        if self.direction != "auto":
            return self.direction
        return detect_text_direction(texts if texts is not None else [], language=language)

    def extra_repr(self) -> str:
        return f"direction='{self.direction}'"

    def __call__(
        self,
        geoms: Sequence[Any] | np.ndarray,
        texts: Sequence[str] | None = None,
        labels: Sequence[str | None] | None = None,
        language: str | None = None,
        page_shape: tuple[int, int] | None = None,
        angle_geoms: Sequence[Any] | np.ndarray | None = None,
    ) -> list[int]:
        return sort_reading_order(
            geoms,
            direction=self.resolve_direction(texts, language=language),
            labels=labels,
            x_overlap_threshold=self.x_overlap_threshold,
            y_overlap_threshold=self.y_overlap_threshold,
            caption_max_distance=self.caption_max_distance,
            page_shape=page_shape,
            angle_geoms=angle_geoms,
        )
