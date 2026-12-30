from copy import deepcopy

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torchvision.transforms import functional as F

from runeocr.engine.utils.geometry import rotate_abs_geoms

from .base import create_shadow_mask, crop_boxes

__all__ = [
    "invert_colors",
    "rotate_sample",
    "crop_detection",
    "random_shadow",
    "random_glare",
    "random_lighting",
    "perspective_sample",
]


def invert_colors(img: torch.Tensor, min_val: float = 0.6) -> torch.Tensor:
    out = F.rgb_to_grayscale(img, num_output_channels=3)
    shift_shape = [img.shape[0], 3, 1, 1] if img.ndim == 4 else [3, 1, 1]
    rgb_shift = min_val + (1 - min_val) * torch.rand(shift_shape)
    if out.dtype == torch.uint8:
        out = (out.to(dtype=rgb_shift.dtype) * rgb_shift).to(dtype=torch.uint8)
    else:
        out = out * rgb_shift.to(dtype=out.dtype)
    out = 255 - out if out.dtype == torch.uint8 else 1 - out
    return out


def rotate_sample(
    img: torch.Tensor,
    geoms: np.ndarray,
    angle: float,
    expand: bool = False,
) -> tuple[torch.Tensor, np.ndarray]:
    rotated_img = F.rotate(img, angle=angle, fill=0, expand=expand)
    rotated_img = rotated_img[:3]
    _geoms = deepcopy(geoms)
    is_relative = _geoms.size == 0 or np.max(_geoms) <= 1
    if _geoms.shape[1:] == (4,):
        if is_relative:
            _geoms[:, [0, 2]] *= img.shape[-1]
            _geoms[:, [1, 3]] *= img.shape[-2]
    elif _geoms.shape[1:] == (4, 2):
        if is_relative:
            _geoms[..., 0] *= img.shape[-1]
            _geoms[..., 1] *= img.shape[-2]
    else:
        raise AssertionError("invalid format for arg `geoms`")

    rotated_geoms: np.ndarray = rotate_abs_geoms(
        _geoms,
        angle,
        img.shape[1:],  # type: ignore[arg-type]
        expand,
    ).astype(np.float32)

    rotated_geoms[..., 0] = rotated_geoms[..., 0] / rotated_img.shape[2]
    rotated_geoms[..., 1] = rotated_geoms[..., 1] / rotated_img.shape[1]

    return rotated_img, np.clip(np.around(rotated_geoms, decimals=15), 0, 1)


def crop_detection(
    img: torch.Tensor, boxes: np.ndarray, crop_box: tuple[float, float, float, float]
) -> tuple[torch.Tensor, np.ndarray]:
    if any(val < 0 or val > 1 for val in crop_box):
        raise AssertionError("coordinates of arg `crop_box` should be relative")
    h, w = img.shape[-2:]
    xmin, ymin = int(round(crop_box[0] * w)), int(round(crop_box[1] * h))
    xmax, ymax = int(round(crop_box[2] * w)), int(round(crop_box[3] * h))
    cropped_img = F.crop(img, ymin, xmin, ymax - ymin, xmax - xmin)
    boxes = crop_boxes(boxes, crop_box if boxes.size == 0 or boxes.max() <= 1 else (xmin, ymin, xmax, ymax))

    return cropped_img, boxes


def random_shadow(img: torch.Tensor, opacity_range: tuple[float, float], **kwargs) -> torch.Tensor:
    shadow_mask = create_shadow_mask(img.shape[1:], **kwargs)  # type: ignore[arg-type]
    opacity = np.random.uniform(*opacity_range)

    sigma = np.random.uniform(0.5, 5.0)
    blurred_mask = gaussian_filter(shadow_mask, sigma=sigma)

    shadow_tensor = 1 - torch.from_numpy(blurred_mask).float()
    shadow_tensor = shadow_tensor.to(img.device).unsqueeze(0)

    return opacity * shadow_tensor * img + (1 - opacity) * img


def random_glare(
    img: torch.Tensor, opacity_range: tuple[float, float], num_spots: tuple[int, int] = (1, 3)
) -> torch.Tensor:
    _, h, w = img.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    mask = np.zeros((h, w), dtype=np.float32)
    for _ in range(np.random.randint(num_spots[0], num_spots[1] + 1)):
        cx, cy = np.random.uniform(0, w), np.random.uniform(0, h)
        rx, ry = np.random.uniform(0.08, 0.35) * w, np.random.uniform(0.08, 0.35) * h
        theta = np.random.uniform(0, np.pi)
        dx, dy = xs - cx, ys - cy
        u = dx * np.cos(theta) + dy * np.sin(theta)
        v = -dx * np.sin(theta) + dy * np.cos(theta)
        mask = np.maximum(mask, np.exp(-((u / rx) ** 2 + (v / ry) ** 2)))
    opacity = float(np.random.uniform(*opacity_range))
    glare = torch.from_numpy(mask).to(device=img.device, dtype=img.dtype).unsqueeze(0) * opacity
    return img + glare * (1 - img)


def random_lighting(
    img: torch.Tensor, strength_range: tuple[float, float], grid: tuple[int, int] = (2, 4)
) -> torch.Tensor:
    _, h, w = img.shape
    n = np.random.randint(grid[0], grid[1] + 1)
    strength = np.random.uniform(*strength_range)
    coarse = np.random.uniform(-1, 1, size=(n, n)).astype(np.float32)
    field = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    field = (1 + strength * np.clip(field, -1, 1)).astype(np.float32)
    return (img * torch.from_numpy(field).to(device=img.device, dtype=img.dtype).unsqueeze(0)).clamp(0, 1)


def perspective_sample(
    img: torch.Tensor,
    geoms: np.ndarray,
    distortion: float,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, np.ndarray, torch.Tensor | None]:
    _, h, w = img.shape
    start = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dx, dy = distortion * w, distortion * h
    end = start + np.array(
        [
            [np.random.uniform(0, dx), np.random.uniform(0, dy)],
            [-np.random.uniform(0, dx), np.random.uniform(0, dy)],
            [-np.random.uniform(0, dx), -np.random.uniform(0, dy)],
            [np.random.uniform(0, dx), -np.random.uniform(0, dy)],
        ],
        dtype=np.float32,
    )
    warped = F.perspective(img, start.tolist(), end.tolist(), interpolation=F.InterpolationMode.BILINEAR, fill=0)
    warped_mask = None
    if mask is not None:
        warped_mask = (
            F
            .perspective(
                mask.unsqueeze(0).to(torch.uint8), start.tolist(), end.tolist(), F.InterpolationMode.NEAREST, fill=0
            )
            .squeeze(0)
            .to(torch.bool)
        )
    if geoms.shape[0] == 0:
        return warped, geoms.copy(), warped_mask

    matrix = cv2.getPerspectiveTransform(start, end)
    is_polygon = geoms.ndim == 3
    if is_polygon:
        pts = geoms.astype(np.float32).reshape(-1, 4, 2)
    else:
        x1, y1, x2, y2 = (geoms[:, i].astype(np.float32) for i in range(4))
        pts = np.stack([np.stack([x1, y1], 1), np.stack([x2, y1], 1), np.stack([x2, y2], 1), np.stack([x1, y2], 1)], 1)
    abs_pts = pts * np.array([w, h], dtype=np.float32)
    out = cv2.perspectiveTransform(abs_pts.reshape(-1, 1, 2), matrix).reshape(-1, 4, 2)
    rel = out / np.array([w, h], dtype=np.float32)
    rel = np.clip(rel, 0, 1)
    if is_polygon:
        return warped, rel.astype(geoms.dtype), warped_mask
    boxes = np.concatenate([rel.min(axis=1), rel.max(axis=1)], axis=1).astype(geoms.dtype)
    return warped, boxes, warped_mask
