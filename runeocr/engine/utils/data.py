# Adapted from https://github.com/pytorch/vision/blob/master/torchvision/datasets/utils.py

import hashlib
import logging
import os
import re
import urllib.request
import uuid
from pathlib import Path

from tqdm.auto import tqdm

__all__ = ["download_from_url"]

logger = logging.getLogger(__name__)


HASH_REGEX = re.compile(r"-([a-f0-9]{8,})\.")
USER_AGENT = "ocr-engine"


def _urlretrieve(url: str, filename: Path | str, chunk_size: int = 1024) -> None:
    tmp_path = Path(f"{filename}.{uuid.uuid4().hex}.part")
    try:
        with open(tmp_path, "wb") as fh:
            headers = {"User-Agent": USER_AGENT}
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as response:
                with tqdm(total=response.length) as pbar:
                    for chunk in iter(lambda: response.read(chunk_size), ""):
                        if not chunk:
                            break
                        pbar.update(chunk_size)
                        fh.write(chunk)
        os.replace(tmp_path, filename)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


WEIGHTS_URL = os.environ.get(
    "OCR_ENGINE_WEIGHTS_URL",
    "https://github.com/SamuelJayasingh/runeocr/releases/download/weights-v1/",
)


def resolve_weights(path_or_url: str) -> str:
    if "/" in path_or_url or os.path.exists(path_or_url):
        return path_or_url
    return WEIGHTS_URL.rstrip("/") + "/" + path_or_url


def _check_integrity(file_path: str | Path, hash_prefix: str) -> bool:
    with open(file_path, "rb") as f:
        sha_hash = hashlib.sha256(f.read()).hexdigest()

    return sha_hash[: len(hash_prefix)] == hash_prefix


def download_from_url(
    url: str,
    file_name: str | None = None,
    hash_prefix: str | None = None,
    cache_dir: str | None = None,
    cache_subdir: str | None = None,
) -> Path:
    if not isinstance(file_name, str):
        file_name = url.rpartition("/")[-1].split("&")[0]

    cache_dir = (
        str(os.environ.get("OCR_ENGINE_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "ocr_engine")))
        if cache_dir is None
        else cache_dir
    )

    if hash_prefix is None:
        r = HASH_REGEX.search(file_name)
        hash_prefix = r.group(1) if r else None

    folder_path = Path(cache_dir) if cache_subdir is None else Path(cache_dir, cache_subdir)
    file_path = folder_path.joinpath(file_name)
    if file_path.is_file() and (hash_prefix is None or _check_integrity(file_path, hash_prefix)):
        logger.info(f"Using downloaded & verified file: {file_path}")
        return file_path

    try:
        folder_path.mkdir(parents=True, exist_ok=True)
    except OSError:
        error_message = f"Failed creating cache directory at {folder_path}"
        if os.environ.get("OCR_ENGINE_CACHE_DIR", ""):
            error_message += " using path from 'OCR_ENGINE_CACHE_DIR' environment variable."
        else:
            error_message += (
                ". You can change default cache directory using 'OCR_ENGINE_CACHE_DIR' environment variable if needed."
            )
        logger.error(error_message)
        raise
    logger.info(f"Downloading {url} to {file_path}")
    _urlretrieve(url, file_path)

    if isinstance(hash_prefix, str) and not _check_integrity(file_path, hash_prefix):
        os.remove(file_path)
        raise ValueError(f"corrupted download, the hash of {url} does not match its expected value")

    return file_path
