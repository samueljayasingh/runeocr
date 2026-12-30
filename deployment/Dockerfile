FROM python:3.15-slim

RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY runeocr runeocr
COPY scripts scripts
RUN pip install --no-cache-dir -e .

# Bake the weights into the image
RUN python scripts/download_weights.py

EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')" || exit 1
CMD ["uvicorn", "runeocr.api:app", "--host", "0.0.0.0", "--port", "8001"]
