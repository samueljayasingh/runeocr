# RuneOCR

Text, layout and tables from PDFs and images, running on your own hardware (CPU PyTorch).

## Install

Python 3.12 or newer, and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
export HF_TOKEN=<read-only token>        # the weights repo is private
uv run python scripts/download_weights.py
```

## Use

Library:

```python
import runeocr

doc = runeocr.read("report.pdf")            # a path or bytes
doc.render()                                # plain text
doc.export_as_markdown()                    # Markdown, tables included
doc.export()                                # dict with words, boxes, layout and tables
```

Command line (`runeocr --help` lists every option):

```bash
uv run runeocr --input_path report.pdf --detect_tables --output report.md
```

HTTP service:

```bash
uv run uvicorn runeocr.api:app --port 8001
curl -F file=@report.pdf "http://localhost:8001/ocr?format=markdown"
```

| Endpoint       | Description |
|----------------|-------------|
| `GET /health`  | Health check |
| `POST /ocr`    | Upload a `file`; `format` = json, text, markdown or html; `model` = fast or accurate; `tables` = true or false |
| `GET /docs`    | Swagger UI |

The service has no authentication. Put it behind a gateway before exposing it beyond your own machine or network.

## Docker

```bash
HF_TOKEN=<read-only token> docker compose -f deployment/docker-compose.yml up -d --build
```

## Settings

See [.env.example](.env.example). These are read from the environment; `.env` files are not loaded automatically.

## Layout

```
runeocr/
  reader.py     read(): the public API
  api.py        HTTP service
  engine/       detection, recognition, layout, table and formula models
scripts/        weight download
tests/
```
