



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


# matches bfd8deac from resnet18-bfd8deac.ckpt
# Hash prefix at the end of a file name (e.g. "db_resnet50-79bd7d70.pt"), shorter runs like "-10." are not hashes
HASH_REGEX = re.compile(r"-([a-f0-9]{8,})\.")
USER_AGENT = "ocr-engine"


def _urlretrieve(url: str, filename: Path | str, chunk_size: int = 1024) -> None:
    # Download to a temporary file first: an interrupted download must not leave a truncated file
    # behind, which would then be reused as is by the next call when there is no hash to check.
    # The name is unique to each call, so that concurrent downloads of the same file do not share it
    tmp_path = Path(f"{filename}.{uuid.uuid4().hex}.part")
    try:
        with open(tmp_path, "wb") as fh:
            headers = {"User-Agent": USER_AGENT}
            if "huggingface.co" in url and os.environ.get("HF_TOKEN"):  # our private weights repo
                headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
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


# Weight files are named in each model's default_cfgs by file name only; they are fetched from this base URL
# (OCR_ENGINE_WEIGHTS_URL overrides it). The default is the pinned revision of the private weights repo, which needs
# HF_TOKEN. scripts/download_weights.py fetches them ahead of time.
WEIGHTS_URL = os.environ.get(
    "OCR_ENGINE_WEIGHTS_URL",
    "https://huggingface.co/spritlesoftware/chc-ocr-models/resolve/71f87472c402dd51a45ffeefd2026c447bb0c6dc/engine/",
)


def resolve_weights(path_or_url: str) -> str:
    """A bare weight file name (no folder) is looked up under WEIGHTS_URL; paths and URLs are returned as they are."""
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
    """Download a file using its URL

    >>> from runeocr.engine.models import download_from_url
    >>> download_from_url("https://yoursource.com/yourcheckpoint-yourhash.zip")

    Args:
        url: the URL of the file to download
        file_name: optional name of the file once downloaded
        hash_prefix: optional expected SHA256 hash of the file
        cache_dir: cache directory
        cache_subdir: subfolder to use in the cache

    Returns:
        the location of the downloaded file

    Note:
        You can change cache directory location by using `OCR_ENGINE_CACHE_DIR` environment variable.
    """
    if not isinstance(file_name, str):
        file_name = url.rpartition("/")[-1].split("&")[0]

    cache_dir = (
        str(os.environ.get("OCR_ENGINE_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "ocr_engine")))
        if cache_dir is None
        else cache_dir
    )

    # Check hash in file name
    if hash_prefix is None:
        r = HASH_REGEX.search(file_name)
        hash_prefix = r.group(1) if r else None

    folder_path = Path(cache_dir) if cache_subdir is None else Path(cache_dir, cache_subdir)
    file_path = folder_path.joinpath(file_name)
    # Check file existence
    if file_path.is_file() and (hash_prefix is None or _check_integrity(file_path, hash_prefix)):
        logger.info(f"Using downloaded & verified file: {file_path}")
        return file_path

    try:
        # Create folder hierarchy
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
    # Download the file
    logger.info(f"Downloading {url} to {file_path}")
    _urlretrieve(url, file_path)

    # Remove corrupted files
    if isinstance(hash_prefix, str) and not _check_integrity(file_path, hash_prefix):
        # Remove file
        os.remove(file_path)
        raise ValueError(f"corrupted download, the hash of {url} does not match its expected value")

    return file_path
