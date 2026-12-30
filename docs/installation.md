# Installation

RuneOCR needs Python 3.12 or newer.

## From PyPI

```bash
pip install runeocr
```

Models are downloaded on first use and kept in `~/.cache/runeocr`.

!!! note "PyTorch on Linux"
    `pip` installs the GPU build of PyTorch by default, which is several GB. For the smaller CPU build, install it first:

    ```bash
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install runeocr
    ```

## With Docker

```bash
docker run -p 127.0.0.1:8001:8001 ghcr.io/samueljayasingh/runeocr:latest
```

## From source

```bash
git clone https://github.com/samueljayasingh/runeocr.git
cd runeocr
uv sync
uv run python scripts/download_weights.py
```

## Settings

Set these as environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `RUNEOCR_MAX_PAGES` | `50` | Most pages read from one PDF |
| `RUNEOCR_MAX_UPLOAD_MB` | `25` | Largest upload the HTTP service accepts |
| `OCR_ENGINE_CACHE_DIR` | `~/.cache/runeocr` | Where models are kept |
| `OCR_ENGINE_WEIGHTS_URL` | the `weights-v1` release | Where models are downloaded from |
