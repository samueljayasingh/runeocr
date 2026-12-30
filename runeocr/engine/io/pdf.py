from typing import Any

import numpy as np

from runeocr.engine.utils.common_types import AbstractFile

from .sources import PDFSource

__all__ = ["read_pdf"]


def read_pdf(
    file: AbstractFile,
    scale: int = 2,
    rgb_mode: bool = True,
    password: str | None = None,
    **kwargs: Any,
) -> list[np.ndarray]:
    source = PDFSource(file, scale=scale, rgb_mode=rgb_mode, password=password, **kwargs)
    try:
        return list(source)
    finally:
        source.close()
