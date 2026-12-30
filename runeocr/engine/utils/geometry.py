from math import ceil

import cv2
import numpy as np

from .common_types import BoundingBox, Polygon4P

__all__ = [
    "bbox_to_polygon",
    "polygon_to_bbox",
    "order_points",
    "resolve_enclosing_bbox",
    "resolve_enclosing_rbbox",
    "rotate_boxes",
    "compute_expanded_shape",
    "rotate_image",
    "remove_image_padding",
    "straighten_page",
    "estimate_page_angle",
    "convert_to_relative_coords",
    "rotate_abs_geoms",
    "extract_crops",
    "extract_rcrops",
    "detach_scores",
]


def bbox_to_polygon(bbox: BoundingBox) -> Polygon4P:
    return bbox[0], (bbox[1][0], bbox[0][1]), bbox[1], (bbox[0][0], bbox[1][1])


def polygon_to_bbox(polygon: Polygon4P) -> BoundingBox:
    x, y = zip(*polygon)
    return (min(x), min(y)), (max(x), max(y))


def order_points(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts)

    if pts.shape == (4,):
        xmin, ymin, xmax, ymax = pts
        return np.array(
            [
                [xmin, ymin],
                [xmax, ymin],
                [xmax, ymax],
                [xmin, ymax],
            ],
            dtype=pts.dtype,
        )

    if pts.shape == (4, 2):
        c = pts.mean(axis=0)

        angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])

        pts = pts[np.argsort(angles)]

        start_idx = np.argmin(pts.sum(axis=1))
        pts = np.roll(pts, -start_idx, axis=0)

        def area(poly):
            return 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - poly[:, 1] * np.roll(poly[:, 0], -1))

        if area(pts) < 0:
            pts = np.roll(pts[::-1], 1, axis=0)

        return pts.astype(pts.dtype)

    raise ValueError(f"Unsupported shape {pts.shape}, expected (4,) or (4,2)")


def detach_scores(boxes: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    def _detach(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if boxes.ndim == 2:
            return boxes[:, :-1], boxes[:, -1]
        return boxes[:, :-1], boxes[:, -1, -1]

    if len(boxes) == 0:
        return [], []
    loc_preds, obj_scores = zip(*(_detach(box) for box in boxes))
    return list(loc_preds), list(obj_scores)


def resolve_enclosing_bbox(bboxes: list[BoundingBox] | np.ndarray) -> BoundingBox | np.ndarray:
    if isinstance(bboxes, np.ndarray):
        xmin, ymin, xmax, ymax = np.split(bboxes, 4, axis=1)
        return np.array([xmin.min(), ymin.min(), xmax.max(), ymax.max()])
    else:
        x, y = zip(*[point for box in bboxes for point in box])
        return (min(x), min(y)), (max(x), max(y))


def resolve_enclosing_rbbox(rbboxes: list[np.ndarray], intermed_size: int = 1024) -> np.ndarray:
    cloud: np.ndarray = np.concatenate(rbboxes, axis=0)
    rect = cv2.minAreaRect(cloud.astype(np.float32) * intermed_size)
    return order_points(cv2.boxPoints(rect) / intermed_size)


def rotate_abs_points(points: np.ndarray, angle: float = 0.0) -> np.ndarray:
    angle_rad = angle * np.pi / 180.0
    rotation_mat = np.array(
        [[np.cos(angle_rad), -np.sin(angle_rad)], [np.sin(angle_rad), np.cos(angle_rad)]],
        dtype=np.result_type(points.dtype, np.float32),
    )
    return np.matmul(points, rotation_mat.T)


def compute_expanded_shape(img_shape: tuple[int, int], angle: float) -> tuple[int, int]:
    points: np.ndarray = np.array([
        [img_shape[1] / 2, img_shape[0] / 2],
        [-img_shape[1] / 2, img_shape[0] / 2],
    ])

    rotated_points = rotate_abs_points(points, angle)

    wh_shape = 2 * np.abs(rotated_points).max(axis=0)
    return wh_shape[1], wh_shape[0]


def rotate_abs_geoms(
    geoms: np.ndarray,
    angle: float,
    img_shape: tuple[int, int],
    expand: bool = True,
) -> np.ndarray:
    polys = (
        np.stack([geoms[:, [0, 1]], geoms[:, [2, 1]], geoms[:, [2, 3]], geoms[:, [0, 3]]], axis=1)
        if geoms.ndim == 2
        else geoms
    )
    polys = polys.astype(np.float32)

    polys[..., 0] -= img_shape[1] / 2
    polys[..., 1] = img_shape[0] / 2 - polys[..., 1]

    rotated_polys = rotate_abs_points(polys.reshape(-1, 2), angle).reshape(-1, 4, 2)
    target_shape = compute_expanded_shape(img_shape, angle) if expand else img_shape
    rotated_polys[..., 0] = (rotated_polys[..., 0] + target_shape[1] / 2).clip(0, target_shape[1])
    rotated_polys[..., 1] = (target_shape[0] / 2 - rotated_polys[..., 1]).clip(0, target_shape[0])

    return rotated_polys


def remap_boxes(loc_preds: np.ndarray, orig_shape: tuple[int, int], dest_shape: tuple[int, int]) -> np.ndarray:
    if len(dest_shape) != 2:
        raise ValueError(f"Mask length should be 2, was found at: {len(dest_shape)}")
    if len(orig_shape) != 2:
        raise ValueError(f"Image_shape length should be 2, was found at: {len(orig_shape)}")
    orig_height, orig_width = orig_shape
    dest_height, dest_width = dest_shape
    mboxes = loc_preds.astype(np.result_type(loc_preds.dtype, np.float32))
    mboxes[:, :, 0] = ((loc_preds[:, :, 0] * orig_width) + (dest_width - orig_width) / 2) / dest_width
    mboxes[:, :, 1] = ((loc_preds[:, :, 1] * orig_height) + (dest_height - orig_height) / 2) / dest_height

    return mboxes


def rotate_boxes(
    loc_preds: np.ndarray,
    angle: float,
    orig_shape: tuple[int, int],
    min_angle: float = 1.0,
    target_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    _boxes = loc_preds.astype(np.result_type(loc_preds.dtype, np.float32))
    if _boxes.ndim == 2:
        _boxes = np.stack(
            [
                _boxes[:, [0, 1]],
                _boxes[:, [2, 1]],
                _boxes[:, [2, 3]],
                _boxes[:, [0, 3]],
            ],
            axis=1,
        )
    if abs(angle) < min_angle or abs(angle) > 90 - min_angle:
        return _boxes
    angle_rad = angle * np.pi / 180.0
    rotation_mat = np.array(
        [[np.cos(angle_rad), -np.sin(angle_rad)], [np.sin(angle_rad), np.cos(angle_rad)]], dtype=_boxes.dtype
    )
    points: np.ndarray = np.stack((_boxes[:, :, 0] * orig_shape[1], _boxes[:, :, 1] * orig_shape[0]), axis=-1)
    image_center = (orig_shape[1] / 2, orig_shape[0] / 2)
    rotated_points = image_center + np.matmul(points - image_center, rotation_mat)
    rotated_boxes: np.ndarray = np.stack(
        (rotated_points[:, :, 0] / orig_shape[1], rotated_points[:, :, 1] / orig_shape[0]), axis=-1
    )

    if target_shape is not None:
        rotated_boxes = remap_boxes(rotated_boxes, orig_shape=orig_shape, dest_shape=target_shape)

    return rotated_boxes


def _pad_width(image: np.ndarray, h_pad: int, w_pad: int) -> tuple[tuple[int, int], ...]:
    return ((h_pad // 2, h_pad - h_pad // 2), (w_pad // 2, w_pad - w_pad // 2)) + ((0, 0),) * (image.ndim - 2)


def rotate_image(
    image: np.ndarray,
    angle: float,
    expand: bool = False,
    preserve_origin_shape: bool = False,
) -> np.ndarray:
    exp_img: np.ndarray
    if expand:
        exp_shape = compute_expanded_shape(image.shape[:2], angle)
        h_pad, w_pad = (
            int(max(0, ceil(exp_shape[0] - image.shape[0]))),
            int(max(0, ceil(exp_shape[1] - image.shape[1]))),
        )
        exp_img = np.pad(image, _pad_width(image, h_pad, w_pad))
    else:
        exp_img = image

    height, width = exp_img.shape[:2]
    rot_mat = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    rot_img = cv2.warpAffine(exp_img, rot_mat, (width, height))
    if expand:
        if (image.shape[0] / image.shape[1]) != (rot_img.shape[0] / rot_img.shape[1]):
            if (rot_img.shape[0] / rot_img.shape[1]) > (image.shape[0] / image.shape[1]):
                h_pad, w_pad = 0, int(rot_img.shape[0] * image.shape[1] / image.shape[0] - rot_img.shape[1])
            else:
                h_pad, w_pad = int(rot_img.shape[1] * image.shape[0] / image.shape[1] - rot_img.shape[0]), 0
            rot_img = np.pad(rot_img, _pad_width(rot_img, h_pad, w_pad))
        if preserve_origin_shape:
            rot_img = cv2.resize(rot_img, image.shape[1::-1], interpolation=cv2.INTER_LINEAR)

    if rot_img.ndim < image.ndim:
        rot_img = rot_img[..., None]

    return rot_img


def remove_image_padding(image: np.ndarray) -> np.ndarray:
    rows = np.any(image, axis=tuple(ax for ax in range(image.ndim) if ax != 0))
    cols = np.any(image, axis=tuple(ax for ax in range(image.ndim) if ax != 1))
    if not rows.any():
        return image
    rmin, rmax = int(np.argmax(rows)), image.shape[0] - 1 - int(np.argmax(rows[::-1]))
    cmin, cmax = int(np.argmax(cols)), image.shape[1] - 1 - int(np.argmax(cols[::-1]))

    return image[rmin : rmax + 1, cmin : cmax + 1]


def straighten_page(
    page: np.ndarray,
    angle: float,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = page.shape[:2]

    exp = compute_expanded_shape((h, w), angle)
    h_pad = int(max(0, np.ceil(exp[0] - h)))
    w_pad = int(max(0, np.ceil(exp[1] - w)))

    pt, pb = h_pad // 2, h_pad - h_pad // 2
    pl, pr = w_pad // 2, w_pad - w_pad // 2

    channels = ((0, 0),) * (page.ndim - 2)
    exp_img = np.pad(page, ((pt, pb), (pl, pr), *channels))
    ph_pad, pw_pad = exp_img.shape[:2]

    rot_mat = cv2.getRotationMatrix2D((pw_pad / 2, ph_pad / 2), angle, 1.0)
    rotated = cv2.warpAffine(exp_img, rot_mat, (pw_pad, ph_pad))
    if rotated.ndim < exp_img.ndim:
        rotated = rotated[..., None]

    if h_pad > 0 or w_pad > 0:
        if (rotated.shape[0] / rotated.shape[1]) > (h / w):
            w_pad2 = int(rotated.shape[0] * w / h - rotated.shape[1])
            rotated = np.pad(rotated, ((0, 0), (0, w_pad2), *channels))
        else:
            h_pad2 = int(rotated.shape[1] * h / w - rotated.shape[0])
            rotated = np.pad(rotated, ((0, h_pad2), (0, 0), *channels))

    corners = np.array(
        [[pl, pt, 1], [pl + w, pt, 1], [pl + w, pt + h, 1], [pl, pt + h, 1]],
        dtype=np.float64,
    ).T
    rc = rot_mat @ corners
    cx, cy = max(0, int(np.floor(rc[0].min()))), max(0, int(np.floor(rc[1].min())))
    cropped = rotated[cy:, cx:]

    c3 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    r3 = np.vstack([rot_mat, [0, 0, 1]])
    p3 = np.array([[1, 0, pl], [0, 1, pt], [0, 0, 1]], dtype=np.float64)
    m_inv = np.linalg.inv(c3 @ r3 @ p3)

    return cropped, m_inv


def estimate_page_angle(polys: np.ndarray) -> float:
    xleft = polys[:, 0, 0] + polys[:, 3, 0]
    yleft = polys[:, 0, 1] + polys[:, 3, 1]
    xright = polys[:, 1, 0] + polys[:, 2, 0]
    yright = polys[:, 1, 1] + polys[:, 2, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        angles = np.arctan((yleft - yright) / (xright - xleft)) * 180 / np.pi
    angles = angles[np.isfinite(angles)]
    return float(np.median(angles)) if angles.size > 0 else 0.0


def convert_to_relative_coords(geoms: np.ndarray, img_shape: tuple[int, int]) -> np.ndarray:
    if geoms.ndim == 3 and geoms.shape[1:] == (4, 2):
        polygons: np.ndarray = np.empty(geoms.shape, dtype=np.float32)
        polygons[..., 0] = geoms[..., 0] / img_shape[1]
        polygons[..., 1] = geoms[..., 1] / img_shape[0]
        return polygons.clip(0, 1)
    if geoms.ndim == 2 and geoms.shape[1] == 4:
        boxes: np.ndarray = np.empty(geoms.shape, dtype=np.float32)
        boxes[:, ::2] = geoms[:, ::2] / img_shape[1]
        boxes[:, 1::2] = geoms[:, 1::2] / img_shape[0]
        return boxes.clip(0, 1)

    raise ValueError(f"invalid format for arg `geoms`: {geoms.shape}")


def extract_crops(img: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
    if boxes.shape[0] == 0:
        return []
    if boxes.shape[1] != 4:
        raise AssertionError("boxes are expected to be relative and in order (xmin, ymin, xmax, ymax)")

    _boxes = boxes.copy()
    h, w = img.shape[:2]
    if not np.issubdtype(_boxes.dtype, np.integer):
        _boxes[:, [0, 2]] *= w
        _boxes[:, [1, 3]] *= h
        _boxes = _boxes.round().astype(int)
        _boxes[:, 2:] += 1
    _boxes = np.maximum(_boxes, 0)

    return [np.ascontiguousarray(img[box[1] : box[3], box[0] : box[2]]) for box in _boxes]


def extract_rcrops(
    img: np.ndarray, polys: np.ndarray, dtype=np.float32, assume_horizontal: bool = False
) -> list[np.ndarray]:
    if polys.shape[0] == 0:
        return []
    if polys.shape[1:] != (4, 2):
        raise AssertionError("polys are expected to be quadrilateral, of shape (N, 4, 2)")

    _boxes = polys.copy()
    height, width = img.shape[:2]
    if not np.issubdtype(_boxes.dtype, np.integer):
        _boxes[:, :, 0] *= width
        _boxes[:, :, 1] *= height

    src_img = img

    if assume_horizontal:
        crops = []

        for box in _boxes:
            centroid = np.mean(box, axis=0)

            left_points = box[box[:, 0] < centroid[0]]
            right_points = box[box[:, 0] >= centroid[0]]
            if len(left_points) == 0 or len(right_points) == 0:
                crops.append(np.zeros((0, 0, *img.shape[2:]), dtype=img.dtype))
                continue

            left_points = left_points[np.argsort(left_points[:, 1])]
            top_left_pt = left_points[0]
            bottom_left_pt = left_points[-1]
            right_points = right_points[np.argsort(right_points[:, 1])]
            top_right_pt = right_points[0]
            bottom_right_pt = right_points[-1]
            box_points = np.array(
                [top_left_pt, bottom_left_pt, top_right_pt, bottom_right_pt],
                dtype=dtype,
            )

            width_upper = np.linalg.norm(top_right_pt - top_left_pt)
            width_lower = np.linalg.norm(bottom_right_pt - bottom_left_pt)
            height_left = np.linalg.norm(bottom_left_pt - top_left_pt)
            height_right = np.linalg.norm(bottom_right_pt - top_right_pt)

            rect_width = max(int(width_upper), int(width_lower))
            rect_height = max(int(height_left), int(height_right))
            if rect_width < 1 or rect_height < 1:
                crops.append(np.zeros((0, 0, *img.shape[2:]), dtype=img.dtype))
                continue

            dst_pts = np.array(
                [
                    [0, 0],
                    [0, rect_height - 1],
                    [rect_width - 1, 0],
                    [rect_width - 1, rect_height - 1],
                ],
                dtype=dtype,
            )

            affine_mat = cv2.getPerspectiveTransform(box_points, dst_pts)

            crop = cv2.warpPerspective(
                src_img,
                affine_mat,
                (rect_width, rect_height),
            )

            crops.append(crop)

    else:
        src_pts = _boxes[:, :3].astype(np.float32)
        d1 = np.linalg.norm(src_pts[:, 0] - src_pts[:, 1], axis=-1)
        d2 = np.linalg.norm(src_pts[:, 1] - src_pts[:, 2], axis=-1)
        dst_pts = np.zeros((_boxes.shape[0], 3, 2), dtype=dtype)
        dst_pts[:, 1, 0] = dst_pts[:, 2, 0] = d1 - 1
        dst_pts[:, 2, 1] = d2 - 1
        crops = [
            cv2.warpAffine(
                src_img,
                cv2.getAffineTransform(src_pts[idx], dst_pts[idx]),
                (int(d1[idx]), int(d2[idx])),
            )
            if int(d1[idx]) > 0 and int(d2[idx]) > 0
            else np.zeros((0, 0, *img.shape[2:]), dtype=img.dtype)
            for idx in range(_boxes.shape[0])
        ]
    return crops
