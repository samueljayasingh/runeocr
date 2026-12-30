import multiprocessing as mp
import os
import threading
from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from multiprocessing.pool import ThreadPool
from typing import Any

import numpy as np

from runeocr.engine.file_utils import ENV_VARS_TRUE_VALUES

__all__ = ["multithread_exec", "chunked", "prefetch", "prefetch_chunks"]


def multithread_exec(func: Callable[[Any], Any], seq: Iterable[Any], threads: int | None = None) -> Iterator[Any]:
    threads = threads if isinstance(threads, int) else min(16, mp.cpu_count())
    items = seq if isinstance(seq, (list, tuple)) else list(seq)
    threads = min(threads, len(items))
    if threads < 2 or os.environ.get("OCR_ENGINE_MULTIPROCESSING_DISABLE", "").upper() in ENV_VARS_TRUE_VALUES:
        results = map(func, items)
    else:
        with ThreadPool(threads) as tp:
            results = map(lambda x: x, tp.map(func, items))  # noqa: C417
    return results


def chunked(seq: Iterable[Any], size: int) -> Iterator[list[Any]]:
    if size < 1:
        raise ValueError("the chunk size must be a positive integer")
    iterator = iter(seq)
    while chunk := list(islice(iterator, size)):
        yield chunk


_EXHAUSTED = object()


def prefetch(seq: Iterable[Any], enabled: bool = True) -> Generator[Any, None, None]:
    if not enabled or os.environ.get("OCR_ENGINE_MULTIPROCESSING_DISABLE", "").upper() in ENV_VARS_TRUE_VALUES:
        yield from seq
        return

    iterator = iter(seq)
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="engine-prefetch") as executor:
            future = executor.submit(next, iterator, _EXHAUSTED)
            while (item := future.result()) is not _EXHAUSTED:
                future = executor.submit(next, iterator, _EXHAUSTED)
                yield item
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            close()


def prefetch_chunks(seq: Iterable[Any], size: int, enabled: bool = True) -> Generator[list[Any], None, None]:
    in_memory = isinstance(seq, (list, tuple, np.ndarray))
    stop = threading.Event()

    def _until_stopped() -> Iterator[Any]:
        iterator = iter(seq)
        try:
            for item in iterator:
                yield item
                if stop.is_set():
                    return
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                close()

    chunks = prefetch(chunked(_until_stopped(), size), enabled=enabled and not in_memory)
    try:
        for chunk in chunks:
            yield chunk
    finally:
        stop.set()
        chunks.close()
