import io
import os
import tomllib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

import runeocr
import runeocr.engine
from runeocr import reader
from runeocr.api import app

client = TestClient(app)


def _page(fmt: str) -> bytes:
    im = Image.new("RGB", (1000, 500), "white")
    ImageDraw.Draw(im).text((80, 80), "Quarterly Report 2026", fill="black", font=ImageFont.load_default(56))
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


def test_health():
    assert client.get("/health").json()["status"] == "healthy"


def test_rejects_unreadable_upload():
    assert client.post("/ocr", files={"file": ("a.txt", b"not a document")}).status_code == 415


def test_rejects_large_upload(monkeypatch):
    monkeypatch.setattr("runeocr.api.MAX_UPLOAD_BYTES", 10)
    assert client.post("/ocr", files={"file": ("a.png", _page("PNG"))}).status_code == 413


def test_rejects_too_many_pages(monkeypatch):
    monkeypatch.setattr(reader, "MAX_PAGES", 0)
    assert client.post("/ocr", files={"file": ("a.pdf", _page("PDF"))}).status_code == 413


def test_unknown_model():
    with pytest.raises(ValueError):
        runeocr.read(_page("PNG"), model="nope")


@pytest.mark.parametrize("fmt", ["PNG", "PDF"])
@pytest.mark.parametrize("model", ["fast", "accurate"])
def test_reads_text(fmt, model):
    assert "Quarterly" in runeocr.read(_page(fmt), model=model, tables=False).render()


@pytest.mark.skipif(
    not list(Path(os.environ["OCR_ENGINE_CACHE_DIR"], "models").glob("tablecenternet-*.pt")),
    reason="layout/table weights not downloaded, see scripts/download_weights.py",
)
def test_reads_with_tables():
    res = client.post("/ocr?format=markdown", files={"file": ("a.png", _page("PNG"))})
    assert res.status_code == 200 and "Quarterly" in res.text


def test_versions_match():
    from runeocr.engine.version import __version__ as engine_version

    project = tomllib.loads(Path(__file__).parents[1].joinpath("pyproject.toml").read_text())["project"]
    assert runeocr.__version__ == engine_version == project["version"]
