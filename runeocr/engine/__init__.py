"""Text detection / recognition / layout / table / formula stack. Our own copy of the source, so it can be modified freely.

Weights are cached inside the
package (runeocr/models/engine/models) instead of ~/.cache/ocr_engine unless OCR_ENGINE_CACHE_DIR is already set.
"""

import os as _os

_os.environ.setdefault("USE_TORCH", "1")
_os.environ.setdefault(
    "OCR_ENGINE_CACHE_DIR", _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "models", "engine")
)

from . import io, models, datasets, contrib, transforms, utils
from .version import __version__  # noqa: F401
