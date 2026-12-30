from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from runeocr.engine.utils.common_types import AbstractFile

__all__ = ["read_img_as_numpy"]


def _pil_to_rgb_array(pil_img: Image.Image) -> np.ndarray:
    has_transparency = pil_img.has_transparency_data
    ImageOps.exif_transpose(pil_img, in_place=True)
    if pil_img.mode.startswith("I;16"):
        pil_img = Image.fromarray((np.asarray(pil_img) >> 8).astype(np.uint8))
    if not has_transparency:
        return np.array(pil_img.convert("RGB"))
    rgba = np.asarray(pil_img if pil_img.mode == "RGBA" else pil_img.convert("RGBA"))
    rgb = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
    alpha = rgba[..., 3]
    if alpha.min() == 255:
        return rgb
    cv2.bitwise_not(rgb, dst=rgb)
    cv2.multiply(rgb, cv2.cvtColor(np.ascontiguousarray(alpha), cv2.COLOR_GRAY2RGB), dst=rgb, scale=1 / 255)
    return cv2.bitwise_not(rgb, dst=rgb)


def _decode_transparent_img(content: bytes) -> np.ndarray | None:
    try:
        with Image.open(BytesIO(content)) as pil_img:
            if not pil_img.has_transparency_data:
                return None
            return _pil_to_rgb_array(pil_img)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def read_img_as_numpy(
    file: AbstractFile,
    output_size: tuple[int, int] | None = None,
    rgb_output: bool = True,
) -> np.ndarray:
    if isinstance(file, (str, Path)):
        if not Path(file).is_file():
            raise FileNotFoundError(f"unable to access {file}")
        content = Path(file).read_bytes()
    elif isinstance(file, bytes):
        content = file
    else:
        raise TypeError("unsupported object type for argument 'file'")

    img = _decode_transparent_img(content)
    is_rgb = img is not None
    if img is None:
        img = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("unable to read file.")
    if isinstance(output_size, tuple):
        img = cv2.resize(img, output_size[::-1], interpolation=cv2.INTER_LINEAR)
    if rgb_output != is_rgb:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB if rgb_output else cv2.COLOR_RGB2BGR)
    return img
