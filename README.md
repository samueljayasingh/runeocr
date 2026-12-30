<p align="center">
  <img src="docs/media/header.png" alt="RuneOCR: text, layout and tables from PDFs and images">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12%2B-2a78d6" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/PyTorch-CPU-eb6834" alt="PyTorch on CPU">
  <img src="https://img.shields.io/badge/API-FastAPI-009688" alt="FastAPI">
  <img src="https://img.shields.io/badge/Docker-ready-4287f5" alt="Docker">
</p>

![RuneOCR finding words on a page and reading them](docs/media/reading.gif)

What you get:

- **Text** with the position of every word
- **Layout and tables**, with tables rebuilt as rows and columns
- **Plain text, Markdown, HTML or JSON** output
- **One engine, three ways in:** Python library, command line and HTTP service
- **Nothing leaves your machine:** no cloud OCR calls, no GPU needed

[Install](#installation) · [Quick tour](#quick-tour) · [HTTP service](#http-service) · [Benchmarks](#benchmarks)

## Installation

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/samueljayasingh/runeocr.git
cd runeocr
uv sync
uv run python scripts/download_weights.py
```

The model weights are downloaded from the [`weights-v1` release](https://github.com/samueljayasingh/runeocr/releases/tag/weights-v1).

Or install the package (this downloads the models on first use):

```bash
pip install runeocr
```

## Quick tour

### Read a document

```python
import runeocr

doc = runeocr.read("report.pdf")            # a PDF or image, as a path or bytes

print(doc.render())                         # plain text
print(doc.export_as_markdown())             # Markdown, tables included
data = doc.export()                         # nested dict, ready for JSON
```

### Choose a model

| `model=` | Text detection | Text recognition | Use it for |
|---|---|---|---|
| `"fast"` (default) | `db_mobilenet_v3_large` | `crnn_mobilenet_v3_small` | clean printed pages, high volume |
| `"accurate"` | `fast_base` | `parseq` | photos, poor scans |

```python
doc = runeocr.read("photo.jpg", model="accurate")
doc = runeocr.read("letter.png", tables=False)   # text only, skips layout and tables
```

### Walk the result

A document is made of pages, blocks, lines and words. Coordinates are fractions of the page size.

```python
for page in doc.pages:
    for block in page.blocks:
        for line in block.lines:
            for word in line.words:
                print(word.value, word.confidence, word.geometry)
```

### Tables

```python
for page in doc.pages:
    for table in page.tables:
        print(table.num_rows, table.num_cols)
        print(table.to_grid())              # list of rows, each a list of cell strings
```

![Table cells being found and rebuilt as a grid](docs/media/tables.gif)

### Rebuild the page

`synthesize()` draws a new page from what was read, a quick way to spot mistakes.

```python
from PIL import Image

Image.fromarray(doc.synthesize()[0]).show()
```

![Original page next to the page rebuilt from the OCR result](docs/media/rebuild.png)

## Command line

```bash
uv run runeocr --input_path report.pdf --detect_tables --output report.md
uv run runeocr --help                       # every option
```

## HTTP service

```bash
uv run uvicorn runeocr.api:app --port 8001
```

![Calling the service with curl](docs/media/api.gif)

| Endpoint       | Description |
|----------------|-------------|
| `GET /health`  | Health check |
| `POST /ocr`    | Upload a `file`; `format` = json, text, markdown or html; `model` = fast or accurate; `tables` = true or false |
| `GET /docs`    | Swagger UI, to try it in the browser |

The service has no authentication. Put it behind a gateway before exposing it beyond your own machine or network.

## Docker

```bash
docker compose -f deployment/docker-compose.yml up -d --build
```

## Benchmarks

Word-level F1 (higher is better) and median seconds per page on an AMD Ryzen 5 7600X 6-Core Processor, 6 threads, no GPU.
Text only: layout and table detection were off and are not scored.

| `model=` | Receipts | Forms | Street photos | Average | s/page |
|---|---|---|---|---|---|
| accurate | 0.949 | 0.935 | 0.513 | 0.799 | 1.42 |
| fast | 0.932 | 0.923 | 0.331 | 0.729 | 0.28 |

`fast` is several times quicker. `accurate` reads more words correctly, mostly on hard images.

![Detection models compared](benchmarks/detection.png)

![Recognition models compared](benchmarks/recognition.png)

<details>
<summary>All combinations</summary>

| Detection + recognition | Receipts | Forms | Street photos | Average | s/page |
|---|---|---|---|---|---|
| fast_base + parseq | 0.949 | 0.935 | 0.513 | 0.799 | 1.42 |
| db_resnet50 + parseq | 0.945 | 0.940 | 0.477 | 0.787 | 2.09 |
| db_resnet50 + crnn_vgg16_bn | 0.947 | 0.940 | 0.467 | 0.785 | 1.35 |
| db_resnet50 + master | 0.941 | 0.938 | 0.467 | 0.782 | 2.82 |
| fast_tiny + parseq | 0.945 | 0.924 | 0.474 | 0.781 | 1.53 |
| linknet_resnet50 + parseq | 0.935 | 0.932 | 0.468 | 0.779 | 1.59 |
| db_resnet50 + vitstr_small | 0.943 | 0.934 | 0.450 | 0.776 | 1.56 |
| linknet_resnet18 + parseq | 0.940 | 0.935 | 0.450 | 0.775 | 1.13 |
| db_resnet50 + sar_resnet31 | 0.939 | 0.938 | 0.435 | 0.770 | 4.17 |
| db_resnet50 + crnn_mobilenet_v3_small | 0.934 | 0.936 | 0.410 | 0.760 | 0.93 |
| db_resnet50 + viptr_tiny | 0.921 | 0.933 | 0.400 | 0.751 | 0.73 |
| db_mobilenet_v3_large + parseq | 0.944 | 0.931 | 0.378 | 0.751 | 1.61 |
| db_mobilenet_v3_large + crnn_mobilenet_v3_small | 0.932 | 0.923 | 0.331 | 0.729 | 0.28 |

</details>

### Compared with other engines

The same 101 pages and scoring, run on the same CPU with each engine's standard English setup.

![RuneOCR compared with PaddleOCR, EasyOCR and Tesseract](benchmarks/engines.png)

| Engine | Receipts | Forms | Street photos | Average | s/page |
|---|---|---|---|---|---|
| PaddleOCR (PP-OCRv6 medium) | 0.961 | 0.953 | 0.684 | 0.866 | 1.68 |
| **RuneOCR** accurate | 0.949 | 0.935 | 0.513 | 0.799 | 1.66 |
| **RuneOCR** fast | 0.932 | 0.923 | 0.331 | 0.729 | 0.40 |
| EasyOCR | 0.750 | 0.653 | 0.496 | 0.633 | 1.98 |
| Tesseract | 0.797 | 0.809 | 0.139 | 0.581 | 0.16 |

- **PaddleOCR is the most accurate here**, by a wide margin on street photos, at about the speed of RuneOCR accurate.
- **RuneOCR** is close to PaddleOCR on receipts and forms, and ahead of EasyOCR and Tesseract on average.
- **Tesseract is the fastest**, and the weakest on photos.

Versions: PaddleOCR 3.8.0 on PaddlePaddle 3.2.2 (page rotation and unwarping steps off),
EasyOCR 1.7.2, Tesseract 5.5.6. Times here include loading the image, so
they are a little higher than in the model tables. Each engine runs in an environment that has it installed:

```bash
python -m benchmarks.engines --engine tesseract --data /path/to/dataset   # or easyocr, paddleocr, runeocr-fast ...
uv run python -m benchmarks.engines --plot
```

### How this was measured

- Data: test split of [OCR Dataset of Multi-type Documents](https://www.kaggle.com/datasets/senju14/ocr-dataset-of-multi-type-documents):
  40 receipts, 21 scanned forms and 40 street photos, sampled with a fixed seed.
- The dataset's "document" category is left out: its handwriting labels are unreliable machine output.
- Scoring: words are compared as a bag, ignoring order, case and punctuation. Words inside regions marked unreadable are skipped.
- The average weights the three categories equally.
- The sample is small, so differences of about 0.01 are not meaningful.

Reproduce it (uses the extra models from the weights release):

```bash
uv run python -m benchmarks.run --data /path/to/dataset
```

## Settings

See [.env.example](.env.example). These are read from the environment; `.env` files are not loaded automatically.

## Project layout

```
runeocr/
  reader.py     read(): the public API
  api.py        HTTP service
  engine/       detection, recognition, layout, table and formula models
scripts/        weight download
benchmarks/     model comparison
tests/
```

## Development

```bash
uv run pytest
```

## License

[Apache License 2.0](LICENSE). Copyright 2026 Samuel Jayasingh.
