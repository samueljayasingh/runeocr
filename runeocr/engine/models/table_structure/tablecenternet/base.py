# Credits: decode logic ported from https://github.com/dreamy-xay/TableCenterNet

import math

import numpy as np
from scipy.interpolate import griddata
from shapely import contains_xy, prepare
from shapely.geometry import Polygon

from runeocr.engine.models.core import BaseModel
from runeocr.engine.utils import order_points

__all__ = ["_TableCenterNet", "TableCenterNetPostProcessor"]


def _get_logic_coords(lc_logic: np.ndarray, col_span: int, row_span: int) -> tuple[int, int, int, int]:
    col_span = max(1, col_span)
    row_span = max(1, row_span)
    col_lc = [max(1, int(round(float(p)))) for p in lc_logic[:, 0]]
    row_lc = [max(1, int(round(float(p)))) for p in lc_logic[:, 1]]
    cols, rows = lc_logic[:, 0], lc_logic[:, 1]

    if col_lc[0] == col_lc[3]:
        start_col = col_lc[0]
        end_col = start_col + col_span - 1
    elif col_lc[1] == col_lc[2]:
        end_col = max(col_span + 1, col_lc[1]) - 1
        start_col = end_col + 1 - col_span
    elif abs(cols[0] - cols[3]) <= abs(cols[1] - cols[2]):
        start_col = max(1, int(round((cols[0] + cols[3]) / 2.0)))
        end_col = start_col + col_span - 1
    else:
        end_col = max(col_span + 1, int(round((cols[1] + cols[2]) / 2.0))) - 1
        start_col = end_col + 1 - col_span

    if row_lc[0] == row_lc[1]:
        start_row = row_lc[0]
        end_row = start_row + row_span - 1
    elif row_lc[2] == row_lc[3]:
        end_row = max(row_span + 1, row_lc[2]) - 1
        start_row = end_row + 1 - row_span
    elif abs(rows[0] - rows[1]) <= abs(rows[2] - rows[3]):
        start_row = max(1, int(round((rows[0] + rows[1]) / 2.0)))
        end_row = start_row + row_span - 1
    else:
        end_row = max(row_span + 1, int(round((rows[2] + rows[3]) / 2.0))) - 1
        start_row = end_row + 1 - row_span

    return start_col, end_col, start_row, end_row


def _bbox_overlap_query(center_polys: np.ndarray, corner_polys: np.ndarray) -> list[np.ndarray]:
    c_xmin, c_xmax = center_polys[:, 0::2].min(1), center_polys[:, 0::2].max(1)
    c_ymin, c_ymax = center_polys[:, 1::2].min(1), center_polys[:, 1::2].max(1)
    k_xmin, k_xmax = corner_polys[:, 0::2].min(1), corner_polys[:, 0::2].max(1)
    k_ymin, k_ymax = corner_polys[:, 1::2].min(1), corner_polys[:, 1::2].max(1)
    out = []
    for i in range(center_polys.shape[0]):
        x_ok = (k_xmin <= c_xmax[i]) & (k_xmax >= c_xmin[i])
        y_ok = (k_ymin <= c_ymax[i]) & (k_ymax >= c_ymin[i])
        out.append(np.nonzero(x_ok & y_ok)[0])
    return out


def _deskew_cells(polys: np.ndarray) -> np.ndarray:
    top_edges = polys[:, 1] - polys[:, 0]
    theta = np.arctan2(top_edges[:, 1], top_edges[:, 0])
    angle = float(np.arctan2(np.sin(4 * theta).mean(), np.cos(4 * theta).mean()) / 4)
    cos_a, sin_a = math.cos(-angle), math.sin(-angle)
    pts = polys.reshape(-1, 2) - polys.reshape(-1, 2).mean(axis=0)
    rotated = np.stack([pts[:, 0] * cos_a - pts[:, 1] * sin_a, pts[:, 0] * sin_a + pts[:, 1] * cos_a], axis=1)
    return rotated.reshape(polys.shape)


def _cell_edges(polys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return polys[..., 0].min(axis=1), polys[..., 0].max(axis=1), polys[..., 1].min(axis=1), polys[..., 1].max(axis=1)


def _suppress_overlapping_cells(polys: np.ndarray, scores: np.ndarray, thresh: float = 0.7) -> np.ndarray:
    left, right, top, bottom = _cell_edges(_deskew_cells(polys))
    areas = np.maximum(right - left, 0) * np.maximum(bottom - top, 0)
    keep: list[int] = []
    for i in np.argsort(-scores, kind="stable"):
        if keep:
            k = np.asarray(keep)
            inter_w = np.minimum(right[i], right[k]) - np.maximum(left[i], left[k])
            inter_h = np.minimum(bottom[i], bottom[k]) - np.maximum(top[i], top[k])
            inter = np.maximum(inter_w, 0) * np.maximum(inter_h, 0)
            if np.any(inter > thresh * np.maximum(np.minimum(areas[i], areas[k]), 1e-9)):
                continue
        keep.append(int(i))
    return np.asarray(keep, dtype=np.int64)


def _cluster_lines(values: np.ndarray, tol: float) -> np.ndarray:
    values = np.sort(values)
    half = tol / 2

    def window(lo: np.ndarray | float, hi: np.ndarray | float):
        return np.searchsorted(values, lo, "left"), np.searchsorted(values, hi, "right")

    lo, hi = window(values - half, values + half)
    support = hi - lo
    taken = np.zeros(values.size, dtype=bool)
    lines: list[float] = []
    order = np.argsort(-support, kind="stable")
    for shared in (True, False):
        for i in order:
            if taken[i] or (shared and support[i] < 2):
                continue
            if not shared and lines and np.min(np.abs(np.asarray(lines) - values[i])) <= 1.5 * tol:
                taken[i] = True
                continue
            near = values[lo[i] : hi[i]][~taken[lo[i] : hi[i]]]
            center = float(np.median(near))
            start, end = window(center - tol, center + tol)
            taken[start:end] = True
            taken[i] = True
            lines.append(center)
    return np.sort(np.asarray(lines))


def _index_lines(lines: np.ndarray, start: np.ndarray, end: np.ndarray, cell_size: float) -> np.ndarray:
    values = np.zeros(lines.size, dtype=np.int64)
    for k in range(1, lines.size):
        value = values[k - 1]
        if not np.any((start <= k - 1) & (end >= k)):
            value += int(round((lines[k] - lines[k - 1]) / max(cell_size, 1e-9)))
        ending = start[end == k]
        values[k] = max(value, int(values[ending].max()) + 1) if ending.size else value
    return values


def _align_table_logic(edges: tuple[np.ndarray, ...], logic: np.ndarray) -> np.ndarray:
    left, right, top, bottom = edges
    logic = logic.copy()
    geo_axes = [(left, right), (top, bottom)]
    corr = np.zeros((2, 2))
    for g, (lo, hi) in enumerate(geo_axes):
        for a, offset in enumerate((0, 2)):
            pos, idx = lo + hi, logic[:, offset] + logic[:, offset + 1]
            if pos.std() > 0 and idx.std() > 0:
                corr[g, a] = float(np.corrcoef(pos, idx)[0, 1])
    swap = abs(corr[1, 0]) + abs(corr[0, 1]) > abs(corr[0, 0]) + abs(corr[1, 1])
    for a, offset in enumerate((0, 2)):
        g = 1 - a if swap else a
        start_edge, end_edge = geo_axes[g]
        if corr[g, a] < 0:
            start_edge, end_edge = -end_edge, -start_edge
        tol = max(0.4 * float(np.percentile(end_edge - start_edge, 10)), 1e-6)
        lines = _cluster_lines(np.concatenate([start_edge, end_edge]), tol)
        if lines.size < 2:
            continue
        start = np.abs(start_edge[:, None] - lines[None]).argmin(axis=1)
        end = np.abs(end_edge[:, None] - lines[None]).argmin(axis=1)
        end = np.clip(end, 1, lines.size - 1)
        start = np.minimum(start, end - 1)
        values = _index_lines(lines, start, end, float(np.median(end_edge - start_edge)))
        values += max(int(round(float(np.median(logic[:, offset] - values[start])))), 0)
        logic[:, offset] = values[start]
        logic[:, offset + 1] = values[end] - 1
    return logic


def _logic_from_geometry(polys: np.ndarray, model_logic: np.ndarray) -> np.ndarray:
    logic = np.asarray(model_logic, dtype=np.int64)
    if logic.shape[0] == 0:
        return logic.copy()
    return _align_table_logic(_cell_edges(_deskew_cells(polys)), logic)


def _lookup_logic(lc_map: np.ndarray, x: float, y: float) -> np.ndarray:
    h, w = lc_map.shape[1:]
    xi = 0 if x < 0 else (w - 1 if x >= w else int(x))
    yi = 0 if y < 0 else (h - 1 if y >= h else int(y))
    return lc_map[:, yi, xi]


class TableCenterNetPostProcessor:
    def __init__(
        self,
        center_thresh: float = 0.3,
        corner_thresh: float = 0.3,
        not_relocate: bool = False,
        assume_straight_pages: bool = True,
        geometric_logic: bool = True,
    ) -> None:
        self.center_thresh = center_thresh
        self.corner_thresh = corner_thresh
        self.not_relocate = not_relocate
        self.assume_straight_pages = assume_straight_pages
        self.geometric_logic = geometric_logic
        self.cell_min_optimize_count = 2
        self.cell_decay_thresh = 0.4

    def _relocate(self, decoded: dict[str, np.ndarray], b: int):
        cp = decoded["center_polygons"][b].copy()
        cs = decoded["center_scores"][b].copy()
        spans = decoded["center_spans"][b]
        corner_polys = decoded["corner_polygons"][b]
        corner_scores = decoded["corner_scores"][b]
        corner_pts = decoded["corner_points"][b]
        corner_logics = decoded["corner_logics"][b]
        lc_map = decoded["lc"][b]

        valid_c = np.nonzero(cs >= self.center_thresh)[0]
        valid_k = np.nonzero(corner_scores >= self.corner_thresh)[0]
        queries = (
            _bbox_overlap_query(cp[valid_c], corner_polys[valid_k])
            if valid_k.size
            else [np.array([], int)] * valid_c.size
        )

        logic = np.zeros((cp.shape[0], 4), dtype=np.int32)
        corner_count = np.zeros(cp.shape[0], dtype=np.int32)
        for qi, i in enumerate(valid_c):
            center_poly = Polygon(cp[i].reshape(4, 2))
            prepare(center_poly)
            cell = cp[i].reshape(4, 2)
            origin = decoded["center_polygons"][b][i].reshape(4, 2)
            lc_logic: list[np.ndarray | None] = [None, None, None, None]
            n_used = n_repeat = 0
            for j in valid_k[queries[qi]]:
                cx, cy = corner_pts[j]
                candidate_pts = corner_polys[j].reshape(4, 2)
                if not contains_xy(center_poly, candidate_pts[:, 0], candidate_pts[:, 1]).any():
                    continue
                idx = int(np.argmin(((origin - [cx, cy]) ** 2).sum(1)))
                ox, oy = origin[idx]
                px, py = cell[idx]
                if px == ox and py == oy:
                    n_used += 1
                    cell[idx] = [cx, cy]
                    lc_logic[idx] = corner_logics[j]
                elif (ox - px) ** 2 + (oy - py) ** 2 >= (ox - cx) ** 2 + (oy - cy) ** 2:
                    n_repeat += 1
                    cell[idx] = [cx, cy]
                    lc_logic[idx] = corner_logics[j]
            corner_count[i] = n_used + n_repeat
            for k in range(4):
                if lc_logic[k] is None:
                    lc_logic[k] = _lookup_logic(lc_map, cell[k][0], cell[k][1])
            col_span, row_span = int(round(float(spans[i][0]))), int(round(float(spans[i][1])))
            logic[i] = _get_logic_coords(np.stack(lc_logic), col_span, row_span)  # type: ignore[arg-type]
            cp[i] = cell.reshape(8)

        keep_high = cs >= self.center_thresh
        decay = keep_high & (corner_count <= self.cell_min_optimize_count)
        cs[decay] *= self.cell_decay_thresh
        order = np.argsort(-cs)
        return cp[order], cs[order], logic[order]

    def _simple(self, decoded: dict[str, np.ndarray], b: int):
        cp = decoded["center_polygons"][b]
        cs = decoded["center_scores"][b]
        spans = decoded["center_spans"][b]
        lc_map = decoded["lc"][b]
        logic = np.zeros((cp.shape[0], 4), dtype=np.int32)
        for i in np.nonzero(cs >= self.center_thresh)[0]:
            cell = cp[i].reshape(4, 2)
            lc_logic = np.stack([_lookup_logic(lc_map, cell[k][0], cell[k][1]) for k in range(4)])
            col_span, row_span = int(round(float(spans[i][0]))), int(round(float(spans[i][1])))
            logic[i] = _get_logic_coords(lc_logic, col_span, row_span)
        return cp, cs, logic

    def __call__(self, decoded: dict[str, np.ndarray]) -> list[dict[str, np.ndarray]]:
        feat_h, feat_w = decoded["feat_size"]
        scale = np.array([feat_w, feat_h], dtype=np.float32)
        results: list[dict[str, np.ndarray]] = []
        for b in range(decoded["center_polygons"].shape[0]):
            cp, cs, logic = self._simple(decoded, b) if self.not_relocate else self._relocate(decoded, b)
            keep = cs >= self.center_thresh
            polys = cp[keep].reshape(-1, 4, 2) / scale
            polys = np.clip(polys.astype(np.float32), 0, 1)
            scores = cs[keep].astype(np.float32)
            logic = (logic[keep] - 1).astype(np.int32)
            if self.geometric_logic and polys.shape[0] > 0:
                kept = _suppress_overlapping_cells(polys, scores)
                polys, scores, logic = polys[kept], scores[kept], logic[kept]
            if self.assume_straight_pages:
                cells = np.concatenate([polys.min(axis=1), polys.max(axis=1)], axis=1).astype(np.float32)
            else:
                cells = (
                    np.stack([order_points(poly) for poly in polys]).astype(np.float32)
                    if polys.shape[0]
                    else polys.reshape(0, 4, 2).astype(np.float32)
                )
            results.append({
                "polygons": cells,
                "scores": scores,
                "logical": logic,
            })
        return results


def _gaussian_radius(det_size: tuple[float, float], min_overlap: float = 0.7) -> float:
    height, width = det_size
    a1, b1, c1 = 1, height + width, width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(max(b1**2 - 4 * a1 * c1, 0))) / 2
    a2, b2, c2 = 4, 2 * (height + width), (1 - min_overlap) * width * height
    r2 = (b2 + math.sqrt(max(b2**2 - 4 * a2 * c2, 0))) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (height + width), (min_overlap - 1) * width * height
    r3 = (b3 + math.sqrt(max(b3**2 - 4 * a3 * c3, 0))) / 2
    return min(r1, r2, r3)


def _gaussian_2d(shape: tuple[int, int], sigma: float = 1.0) -> np.ndarray:
    m, n = ((s - 1) / 2 for s in shape)
    y, x = np.ogrid[-m : m + 1, -n : n + 1]
    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    return h


def _draw_umich_gaussian(heatmap: np.ndarray, center: np.ndarray, radius: int, k: float = 1.0) -> None:
    diameter = 2 * radius + 1
    gaussian = _gaussian_2d((diameter, diameter), sigma=diameter / 6)
    x, y = int(center[0]), int(center[1])
    height, width = heatmap.shape[:2]
    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)
    masked_heatmap = heatmap[y - top : y + bottom, x - left : x + right]
    masked_gaussian = gaussian[radius - top : radius + bottom, radius - left : radius + right]
    if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:
        np.maximum(masked_heatmap, masked_gaussian * k, out=masked_heatmap)


def _polygon_area(points: list[tuple[float, float]]) -> float:
    n = len(points)
    area = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _interpolate_polygons(polygons: list[list[tuple]], img_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    final_image = np.zeros(img_size, dtype=np.float32)
    mask = np.zeros(img_size, dtype=bool)
    areas = [_polygon_area([(x, y) for x, y, _ in poly]) for poly in polygons]
    for _, poly in sorted(zip(areas, polygons), key=lambda t: t[0]):
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        x_min, y_min = math.floor(min(xs)), math.floor(min(ys))
        x_max, y_max = math.ceil(max(xs)), math.ceil(max(ys))
        bw, bh = x_max - x_min + 1, y_max - y_min + 1
        if bw <= 0 or bh <= 0:
            continue
        points = np.array([(x - x_min, y - y_min) for x, y, _ in poly], dtype=np.float32)
        values = np.array([v for _, _, v in poly], dtype=np.float32)
        gx, gy = np.meshgrid(np.arange(bw), np.arange(bh))
        grid_points = np.vstack((gx.ravel(), gy.ravel())).T
        try:
            interp = griddata(points, values, grid_points, method="linear", fill_value=-1)
        except Exception:
            continue
        cols = grid_points[:, 0] + x_min
        rows = grid_points[:, 1] + y_min
        valid = (interp >= 0) & (rows >= 0) & (rows < img_size[0]) & (cols >= 0) & (cols < img_size[1])
        rows, cols, vals = rows[valid], cols[valid], interp[valid]
        free = ~mask[rows, cols]
        final_image[rows[free], cols[free]] = vals[free]
        mask[rows[free], cols[free]] = True
    return final_image, mask


def _interpolate_logical_map(cells_logic_coords: list, output_size: tuple[int, int]):
    if not cells_logic_coords:
        return np.zeros((2, *output_size), np.float32), np.zeros((2, *output_size), np.float32)
    cols = [[(x, y, col) for (x, y, col, _row) in cell] for cell in cells_logic_coords]
    rows = [[(x, y, row) for (x, y, _col, row) in cell] for cell in cells_logic_coords]
    col_img, col_mask = _interpolate_polygons(cols, output_size)
    row_img, row_mask = _interpolate_polygons(rows, output_size)
    lc = np.stack([col_img, row_img], axis=0)
    lc_mask = np.stack([col_mask, row_mask], axis=0).astype(np.float32)
    return lc, lc_mask


def _build_table_target(
    cells: np.ndarray,
    logic: np.ndarray,
    output_size: tuple[int, int],
    max_objects: int = 3000,
    max_corners: int = 12000,
) -> dict[str, np.ndarray]:
    out_h, out_w = output_size
    hm = np.zeros((2, out_h, out_w), np.float32)
    reg = np.zeros((max_objects + max_corners, 2), np.float32)
    ct2cn = np.zeros((max_objects, 8), np.float32)
    cn2ct = np.zeros((max_corners, 8), np.float32)
    reg_ind = np.zeros((max_objects + max_corners,), np.int64)
    reg_mask = np.zeros((max_objects + max_corners,), np.float32)
    ct_ind = np.zeros((max_objects,), np.int64)
    ct_mask = np.zeros((max_objects,), np.float32)
    cn_ind = np.zeros((max_corners,), np.int64)
    cn_mask = np.zeros((max_corners,), np.float32)
    ct_cn_ind = np.zeros((max_objects * 4,), np.int64)
    lc_ind = np.zeros((max_objects, 4), np.int64)
    lc_span = np.zeros((max_objects, 2), np.float32)

    corner_dict: dict[str, int] = {}
    drawn_corners: set[str] = set()
    cells_logic_coords: list = []

    for i in range(len(cells)):
        slotted = i < max_objects
        corners = cells[i].reshape(8).astype(np.float32).copy()
        corners[0::2] = np.clip(corners[0::2], 0, out_w - 1)
        corners[1::2] = np.clip(corners[1::2], 0, out_h - 1)
        if len(set(corners[0::2].tolist())) < 2 or len(set(corners[1::2].tolist())) < 2:
            continue
        xs, ys = corners[0::2], corners[1::2]
        max_x, min_x, max_y, min_y = xs.max(), xs.min(), ys.max(), ys.min()
        bbox_h, bbox_w = max_y - min_y, max_x - min_x
        if bbox_h <= 0 or bbox_w <= 0:
            continue

        radius = max(0, int(_gaussian_radius((math.ceil(bbox_h), math.ceil(bbox_w)))))
        center = np.array([(max_x + min_x) / 2.0, (max_y + min_y) / 2.0], np.float32)
        ci = center.astype(np.int32)
        flat = ci[1] * out_w + ci[0]
        _draw_umich_gaussian(hm[0], ci, radius)
        if slotted:
            reg[i] = center - ci
            reg_ind[i], reg_mask[i] = flat, 1
            ct_ind[i], ct_mask[i] = flat, 1
            ct2cn[i] = center[[0, 1, 0, 1, 0, 1, 0, 1]] - corners

        start_col, end_col, start_row, end_row = (int(v) + 1 for v in logic[i])
        x1, y1, x2, y2, x3, y3, x4, y4 = corners.tolist()
        clc = [
            (x1, y1, start_col, start_row),
            (x2, y2, end_col + 1, start_row),
            (x3, y3, end_col + 1, end_row + 1),
            (x4, y4, start_col, end_row + 1),
        ]
        cells_logic_coords.append(clc)
        if not slotted:
            for j in range(4):
                cint = corners[j * 2 : j * 2 + 2].astype(np.int32)
                key = f"{cint[0]}_{cint[1]}"
                if key not in drawn_corners:
                    drawn_corners.add(key)
                    _draw_umich_gaussian(hm[1], cint, 2)
            continue
        for j, (x, y, _c, _r) in enumerate(clc):
            lc_ind[i, j] = int(y) * out_w + int(x)
        lc_span[i] = (end_col - start_col + 1, end_row - start_row + 1)

        for j in range(4):
            si = j * 2
            corner = corners[si : si + 2]
            cint = corner.astype(np.int32)
            key = f"{cint[0]}_{cint[1]}"
            if key not in corner_dict:
                nc = len(corner_dict)
                if nc >= max_corners:
                    if key not in drawn_corners:
                        drawn_corners.add(key)
                        _draw_umich_gaussian(hm[1], cint, 2)
                    continue
                corner_dict[key] = nc
                reg[max_objects + nc] = np.abs(corner - cint)
                reg_ind[max_objects + nc] = cint[1] * out_w + cint[0]
                reg_mask[max_objects + nc] = 1
                cn_ind[nc] = cint[1] * out_w + cint[0]
                cn_mask[nc] = 1
                if key not in drawn_corners:
                    drawn_corners.add(key)
                    _draw_umich_gaussian(hm[1], cint, 2)
                cn2ct[nc][si : si + 2] = corner - center
                ct_cn_ind[4 * i + j] = nc * 4 + j
            else:
                idx = corner_dict[key]
                cn2ct[idx][si : si + 2] = corner - center
                ct_cn_ind[4 * i + j] = idx * 4 + j

    lc, lc_mask = _interpolate_logical_map(cells_logic_coords, (out_h, out_w))
    return {
        "hm": hm,
        "reg": reg,
        "reg_ind": reg_ind,
        "reg_mask": reg_mask,
        "ct_ind": ct_ind,
        "ct_mask": ct_mask,
        "cn_ind": cn_ind,
        "cn_mask": cn_mask,
        "ct2cn": ct2cn,
        "cn2ct": cn2ct,
        "ct_cn_ind": ct_cn_ind,
        "lc": lc,
        "lc_mask": lc_mask,
        "lc_ind": lc_ind,
        "lc_span": lc_span,
    }


def _cells_to_polygons(cells: np.ndarray) -> np.ndarray:
    if cells.ndim == 3 and cells.shape[1:] == (4, 2):
        return cells
    if cells.ndim == 2 and cells.shape[1:] == (4,):
        xmin, ymin, xmax, ymax = cells.T
        return np.stack(
            [
                np.stack([xmin, ymin], axis=-1),
                np.stack([xmax, ymin], axis=-1),
                np.stack([xmax, ymax], axis=-1),
                np.stack([xmin, ymax], axis=-1),
            ],
            axis=1,
        ).astype(np.float32, copy=False)
    raise ValueError(f"cells are expected to have shape (N, 4) or (N, 4, 2), got {cells.shape}")


class _TableCenterNet(BaseModel):
    max_objects: int = 3000
    max_corners: int = 12000
    assume_straight_pages: bool = False

    def build_target(
        self,
        target: list[dict[str, np.ndarray]],
        output_shape: tuple[int, int],
    ) -> dict[str, np.ndarray]:
        cells_per_image: list[np.ndarray] = []
        for t in target:
            cells = np.asarray(t["cells"])
            if cells.dtype != np.float32:
                raise AssertionError("the expected dtype of target 'cells' entry is 'np.float32'.")
            cells = _cells_to_polygons(cells)
            if np.any((cells > 1) | (cells < 0)):
                raise ValueError("the 'cells' entry of the target is expected to take values between 0 & 1.")
            cells_per_image.append(cells)

        out_h, out_w = output_shape
        scale = np.array([out_w, out_h], dtype=np.float32)
        per_image = [
            _build_table_target(
                cells * scale,
                np.asarray(t["logic"], dtype=np.int64).reshape(-1, 4),
                (out_h, out_w),
                self.max_objects,
                self.max_corners,
            )
            for t, cells in zip(target, cells_per_image)
        ]
        return {k: np.stack([img[k] for img in per_image], axis=0) for k in per_image[0]}
