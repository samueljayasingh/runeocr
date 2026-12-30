import logging
import platform
from functools import lru_cache

from PIL import ImageFont

__all__ = ["get_font", "get_font_candidates"]

logger = logging.getLogger(__name__)

_FONT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "Linux": (
        "DejaVuSans.ttf",
        "NotoSans-Regular.ttf",
        "LiberationSans-Regular.ttf",
        "FreeSans.ttf",
        "FreeMono.ttf",
    ),
    "Darwin": (
        "Arial Unicode.ttf",
        "Helvetica.ttc",
        "Arial.ttf",
    ),
    "Windows": (
        "arial.ttf",
        "segoeui.ttf",
        "tahoma.ttf",
    ),
}


def _is_available(font_family: str) -> bool:
    try:
        _ = ImageFont.truetype(font_family, 10)
    except OSError:
        return False
    return True


def get_font_candidates() -> tuple[str, ...]:
    candidates = _FONT_CANDIDATES.get(platform.system(), _FONT_CANDIDATES["Linux"])
    return tuple(family for family in candidates if _is_available(family))


@lru_cache(maxsize=1)
def _resolve_default_font_family() -> str | None:
    candidates = get_font_candidates()
    return candidates[0] if candidates else None


def get_font(font_family: str | None = None, font_size: int = 13) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_family is not None:
        return ImageFont.truetype(font_family, font_size)

    default_family = _resolve_default_font_family()
    if default_family is not None:
        return ImageFont.truetype(default_family, font_size)

    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:  # pragma: no cover
        logger.warning(
            "Unable to load any recommended font family. Loading default PIL font, "
            "font size issues may be expected. "
            "To prevent this, it is recommended to specify the value of 'font_family'."
        )
        return ImageFont.load_default()
