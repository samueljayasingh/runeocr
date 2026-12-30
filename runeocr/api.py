"""HTTP service: upload a file, get its content back. Run with `uvicorn runeocr.api:app`."""

from __future__ import annotations

import os
from typing import Literal

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse

from runeocr import __version__, reader

MAX_UPLOAD_BYTES = int(os.environ.get("RUNEOCR_MAX_UPLOAD_MB", "25")) * 1024 * 1024

app = FastAPI(title="RuneOCR", version=__version__, description="Text, layout and tables from images and PDFs.")


@app.get("/health")
def health() -> dict:
    return {"status": "healthy", "version": __version__}


@app.post("/ocr", response_model=None)
def ocr(
    file: UploadFile,
    format: Literal["json", "text", "markdown", "html"] = "json",
    model: Literal["fast", "accurate"] = "fast",
    tables: bool = True,
):
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file is too large")
    try:
        doc = reader.read(data, model=model, tables=tables)
    except reader.TooManyPages as exc:
        raise HTTPException(413, str(exc)) from exc
    except reader.UnreadableInput as exc:
        raise HTTPException(415, str(exc)) from exc
    if format == "text":
        return PlainTextResponse(doc.render())
    if format == "markdown":
        return PlainTextResponse(doc.export_as_markdown(), media_type="text/markdown")
    if format == "html":
        return HTMLResponse(doc.export_as_html())
    return doc.export()
