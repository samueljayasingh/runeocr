import os as _os

_os.environ.setdefault("USE_TORCH", "1")
_local = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "models", "engine")
_checkout = _os.path.isfile(_os.path.join(_os.path.dirname(__file__), "..", "..", "pyproject.toml"))
_user = _os.path.join(_os.path.expanduser("~"), ".cache", "runeocr")
_os.environ.setdefault("OCR_ENGINE_CACHE_DIR", _local if _checkout else _user)

from . import io, models, datasets, contrib, transforms, utils
from .version import __version__  # noqa: F401
