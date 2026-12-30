# Models and benchmarks

| `model=` | Text detection | Text recognition | Use it for |
|---|---|---|---|
| `"fast"` (default) | `db_mobilenet_v3_large` | `crnn_mobilenet_v3_small` | clean printed pages, high volume |
| `"accurate"` | `fast_base` | `parseq` | photos, poor scans |

## Compared with other engines

The same 101 pages and scoring, run on the same CPU with each engine's standard English setup.

![RuneOCR compared with PaddleOCR, EasyOCR and Tesseract](https://raw.githubusercontent.com/samueljayasingh/runeocr/main/benchmarks/engines.png)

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

![Detection models compared](https://raw.githubusercontent.com/samueljayasingh/runeocr/main/benchmarks/detection.png)

![Recognition models compared](https://raw.githubusercontent.com/samueljayasingh/runeocr/main/benchmarks/recognition.png)

## How this was measured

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
