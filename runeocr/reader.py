"""The public reading API, a thin layer over runeocr.engine."""

from __future__ import annotations

import os
import threading
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from runeocr.engine.io import Document

# model name -> (text detection, text recognition)
MODELS = {
    "fast": ("db_mobilenet_v3_large", "crnn_mobilenet_v3_small"),
    "accurate": ("db_resnet50", "parseq"),
}
FORMATS = ("json", "text", "markdown", "html")
MAX_PAGES = int(os.environ.get("RUNEOCR_MAX_PAGES", "50"))

_lock = threading.Lock()  # one inference at a time: predictors are shared and torch already uses every core


class UnreadableInput(ValueError):
    """The input is not a PDF or image that can be opened."""


class TooManyPages(ValueError):
    """The document has more pages than RUNEOCR_MAX_PAGES."""


@cache
def _predictor(model: str, tables: bool):
    from runeocr.engine.models import ocr_predictor

    det, reco = MODELS[model]
    return ocr_predictor(det, reco, pretrained=True, detect_layout=tables, detect_tables=tables)


def _load_pages(source: str | Path | bytes) -> list:
    from runeocr.engine.io import DocumentFile

    try:
        if isinstance(source, bytes):
            head = source[:1024]
        else:
            with open(source, "rb") as fh:
                head = fh.read(1024)
        if b"%PDF-" in head:
            pdf = DocumentFile.from_pdf(source, lazy=True)
            if len(pdf) > MAX_PAGES:
                raise TooManyPages(f"{len(pdf)} pages, the limit is {MAX_PAGES}")
            return DocumentFile.from_pdf(source)
        return DocumentFile.from_images(source)
    except (TooManyPages, FileNotFoundError):
        raise
    except Exception as exc:
        raise UnreadableInput("not a readable PDF or image") from exc


def read(source: str | Path | bytes, *, model: str = "fast", tables: bool = True) -> Document:
    """Read a PDF or image, given as a path or as bytes.

    Args:
        source: file path, or the file's content
        model: "fast" or "accurate"
        tables: also detect the page layout and table structure

    Returns:
        a Document: ``.render()`` for plain text, ``.export()`` for a dict, ``.export_as_markdown()`` for Markdown
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}, expected one of {', '.join(MODELS)}")
    pages = _load_pages(source)
    with _lock:
        return _predictor(model, tables)(pages)
