import atexit
import threading
import weakref
from bisect import bisect_right
from collections.abc import Generator, Iterable, Iterator, Sequence
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from itertools import accumulate, groupby
from pathlib import Path
from typing import Any, overload

import cv2
import numpy as np
import pypdfium2 as pdfium
from PIL import Image

from runeocr.engine.utils.common_types import AbstractFile

from .image import read_img_as_numpy

__all__ = ["PageSource", "PDFSource", "ImageSource", "ConcatSource", "PageDecodeError", "IMAGE_EXTENSIONS"]

IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".jp2",
    ".pbm",
    ".pgm",
    ".ppm",
)

_PDFIUM_LOCK = threading.RLock()
_OPEN_PDF_SOURCES: "weakref.WeakSet[PDFSource]" = weakref.WeakSet()


@atexit.register
def _close_pdf_sources() -> None:  # pragma: no cover
    for source in list(_OPEN_PDF_SOURCES):
        source.close()


class PageDecodeError(ValueError):
    pass


class _PDFError(PageDecodeError, pdfium.PdfiumError):
    def __init__(self, msg: str, err_code: int | None = None) -> None:
        super().__init__(msg)
        self.err_code = err_code


def _err_code(error: pdfium.PdfiumError) -> int | None:
    return getattr(error, "err_code", None)


_PAGE_ERRORS: tuple[type[Exception], ...] = (PageDecodeError, FileNotFoundError)


class _UnreadablePage:
    __slots__ = ("error",)

    def __init__(self, error: Exception) -> None:
        self.error = error


def _file_name(file: Any) -> str:
    return str(file) if isinstance(file, (str, Path)) else "<bytes>"


def _same_page(page: np.ndarray, value: Any) -> bool:
    return isinstance(value, np.ndarray) and np.array_equal(page, value)


def _is_page_sequence(other: Any) -> bool:
    return isinstance(other, Sequence) and not isinstance(other, (str, bytes, bytearray))


def _check_image_header(path: Path) -> None:
    if cv2.haveImageReader(str(path)):
        return
    try:
        with Image.open(path):
            return
    except (OSError, ValueError, Image.DecompressionBombError):
        pass
    raise PageDecodeError(f"unable to read the image {path}: unknown or invalid image format")


class PageSource(Sequence[np.ndarray]):
    def __len__(self) -> int:
        raise NotImplementedError

    def _load(self, idx: int) -> np.ndarray:
        raise NotImplementedError

    @overload
    def __getitem__(self, idx: int) -> np.ndarray: ...

    @overload
    def __getitem__(self, idx: slice) -> "PageSource": ...

    def __getitem__(self, idx: int | slice) -> "np.ndarray | PageSource":
        if isinstance(idx, slice):
            return _PageView(self, range(len(self))[idx])
        if not isinstance(idx, (int, np.integer)):
            raise TypeError(f"page indices must be integers or slices, not {type(idx).__name__}")
        num_pages = len(self)
        _idx = int(idx) + num_pages if idx < 0 else int(idx)
        if not 0 <= _idx < num_pages:
            raise IndexError(f"page index {idx} is out of range for a document of {num_pages} page(s)")
        return self._load(_idx)

    def _page_ref(self, idx: int) -> "_SourcePage | None":
        return _SourcePage(self, idx)

    def _session(self) -> AbstractContextManager[Any]:
        return nullcontext()

    def _iter_indices(self, indices: Iterable[int], skip_errors: bool = False) -> Generator[Any, None, None]:
        with self._session():
            for idx in indices:
                if not skip_errors:
                    yield self._load(idx)
                    continue
                try:
                    page = self._load(idx)
                except _PAGE_ERRORS as e:
                    yield _UnreadablePage(e)
                else:
                    yield page

    def __iter__(self) -> Iterator[np.ndarray]:
        return self._iter_indices(range(len(self)))

    def __reversed__(self) -> Iterator[np.ndarray]:
        return self._iter_indices(range(len(self) - 1, -1, -1))


    def index(self, value: Any, start: int = 0, stop: int | None = None) -> int:
        if isinstance(value, np.ndarray):
            indices = range(*slice(start, stop).indices(len(self)))
            with closing(self._iter_indices(indices)) as pages:
                for idx, page in zip(indices, pages):
                    if _same_page(page, value):
                        return idx
        raise ValueError("the image is not a page of the source")

    def count(self, value: Any) -> int:
        if not isinstance(value, np.ndarray):
            return 0
        return sum(_same_page(page, value) for page in self)

    def __contains__(self, value: object) -> bool:
        try:
            self.index(value)
        except ValueError:
            return False
        return True

    def __add__(self, other: Sequence[np.ndarray]) -> "ConcatSource":
        if not _is_page_sequence(other):
            return NotImplemented
        return ConcatSource([self, other])

    def __radd__(self, other: Sequence[np.ndarray]) -> "ConcatSource":
        if not _is_page_sequence(other):
            return NotImplemented
        return ConcatSource([other, self])

    def iter_batches(self, batch_size: int) -> Iterator[list[np.ndarray]]:
        if batch_size < 1:
            raise ValueError("`batch_size` must be a positive integer")
        batch: list[np.ndarray] = []
        for page in self:
            batch.append(page)
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def close(self) -> None:
        pass

    def __enter__(self) -> "PageSource":
        session = self._session()
        session.__enter__()
        self.__dict__.setdefault("_entered", []).append(session)
        return self

    def __exit__(self, *args: Any) -> None:
        entered = self.__dict__.get("_entered")
        if entered:
            entered.pop().__exit__(*args)
        if not entered:
            self._release()

    def _release(self) -> None:
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_entered", None)
        return state

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(num_pages={len(self)})"


class PDFSource(PageSource):
    def __init__(
        self,
        file: AbstractFile,
        scale: float = 2,
        rgb_mode: bool = True,
        password: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.file = file
        self.scale = scale
        self.rgb_mode = rgb_mode
        self.password = password
        self.render_kwargs = kwargs
        self._pdf: pdfium.PdfDocument | None = None
        self._holders = 0
        with _PDFIUM_LOCK:
            pdf = self._open()
            self._num_pages = len(pdf)
            self.close()

    def _open(self) -> pdfium.PdfDocument:
        if self._pdf is None:
            file = str(self.file) if isinstance(self.file, Path) else self.file
            try:
                self._pdf = pdfium.PdfDocument(file, password=self.password)
            except pdfium.PdfiumError as e:
                raise _PDFError(f"unable to open the PDF {_file_name(self.file)}: {e}", _err_code(e)) from e
            _OPEN_PDF_SOURCES.add(self)
        return self._pdf

    def __len__(self) -> int:
        return self._num_pages

    @contextmanager
    def _session(self) -> Generator[None, None, None]:
        with _PDFIUM_LOCK:
            self._holders += 1
        try:
            yield
        finally:
            with _PDFIUM_LOCK:
                self._holders -= 1
                if self._holders == 0:
                    self.close()

    def _load(self, idx: int) -> np.ndarray:
        with _PDFIUM_LOCK:
            transient = self._pdf is None and self._holders == 0
            pdf = self._open()
            try:
                page = pdf[idx]
                try:
                    bitmap = page.render(scale=self.scale, rev_byteorder=self.rgb_mode, **self.render_kwargs)
                    pixels = bitmap.to_numpy()
                    array = pixels.copy() if "bitmap_maker" in self.render_kwargs else pixels
                    del bitmap, pixels
                    return array
                except pdfium.PdfiumError as e:
                    raise _PDFError(
                        f"unable to render page {idx + 1} of the PDF {_file_name(self.file)}: {e}", _err_code(e)
                    ) from e
                finally:
                    page.close()
            finally:
                if transient:
                    self.close()

    def close(self) -> None:
        with _PDFIUM_LOCK:
            if self._pdf is not None:
                self._pdf.close()
                self._pdf = None
            _OPEN_PDF_SOURCES.discard(self)

    def _release(self) -> None:
        pass

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state["_pdf"] = None
        state["_holders"] = 0
        return state

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({_file_name(self.file)}, num_pages={len(self)})"


class ImageSource(PageSource):
    def __init__(self, files: Sequence[AbstractFile] | AbstractFile, **kwargs: Any) -> None:
        self.files: list[AbstractFile] = []
        for file in [files] if isinstance(files, (str, Path, bytes)) else files:
            if isinstance(file, (str, Path)):
                path = Path(file)
                if path.is_dir():
                    for image_path in _list_files(path, IMAGE_EXTENSIONS):
                        _check_image_header(image_path)
                        self.files.append(image_path)
                    continue
                if not path.is_file():
                    raise FileNotFoundError(f"unable to access {file}")
                _check_image_header(path)
            elif not isinstance(file, bytes):
                raise TypeError(f"unsupported object type for an image file: {type(file).__name__}")
            self.files.append(file)
        self.read_kwargs = kwargs

    def __len__(self) -> int:
        return len(self.files)

    def _load(self, idx: int) -> np.ndarray:
        file = self.files[idx]
        try:
            return read_img_as_numpy(file, **self.read_kwargs)
        except ValueError as e:
            name = file if isinstance(file, (str, Path)) else f"<bytes #{idx}>"
            raise PageDecodeError(f"unable to read the image {name!s}: {e}") from e

    def _page_ref(self, idx: int) -> "_SourcePage":
        single = ImageSource.__new__(ImageSource)
        single.files = [self.files[idx]]
        single.read_kwargs = self.read_kwargs
        return _SourcePage(single, 0)


class ConcatSource(PageSource):
    def __init__(self, sources: Iterable[Sequence[np.ndarray]]) -> None:
        self.sources: list[Sequence[np.ndarray]] = []
        for source in sources:
            self.sources.extend(source.sources if isinstance(source, ConcatSource) else [source])
        self._offsets = [0, *accumulate(len(source) for source in self.sources)]

    def __len__(self) -> int:
        return self._offsets[-1]

    def locate(self, idx: int) -> tuple[int, int]:
        _idx = idx + len(self) if idx < 0 else idx
        if not 0 <= _idx < len(self):
            raise IndexError(f"page index {idx} is out of range for a document of {len(self)} page(s)")
        source_idx = bisect_right(self._offsets, _idx) - 1
        return source_idx, _idx - self._offsets[source_idx]

    def _load(self, idx: int) -> np.ndarray:
        source_idx, page_idx = self.locate(idx)
        return self.sources[source_idx][page_idx]

    def _page_ref(self, idx: int) -> "_SourcePage | None":
        source_idx, page_idx = self.locate(idx)
        source = self.sources[source_idx]
        return source._page_ref(page_idx) if isinstance(source, PageSource) else None

    def _iter_indices(self, indices: Iterable[int], skip_errors: bool = False) -> Generator[Any, None, None]:
        for source_idx, run in groupby(indices, key=lambda idx: bisect_right(self._offsets, idx) - 1):
            source, offset = self.sources[source_idx], self._offsets[source_idx]
            if isinstance(source, PageSource):
                yield from source._iter_indices((idx - offset for idx in run), skip_errors=skip_errors)
            else:
                yield from (source[idx - offset] for idx in run)

    def close(self) -> None:
        for source in self.sources:
            if isinstance(source, PageSource):
                source.close()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(num_sources={len(self.sources)}, num_pages={len(self)})"


class _PageView(PageSource):
    def __init__(self, source: PageSource, indices: Sequence[int]) -> None:
        self.source = source
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def _load(self, idx: int) -> np.ndarray:
        return self.source[self.indices[idx]]

    def _page_ref(self, idx: int) -> "_SourcePage | None":
        return self.source._page_ref(self.indices[idx])

    def _session(self) -> AbstractContextManager[Any]:
        return self.source._session()

    def _iter_indices(self, indices: Iterable[int], skip_errors: bool = False) -> Generator[Any, None, None]:
        return self.source._iter_indices((self.indices[idx] for idx in indices), skip_errors=skip_errors)


def _list_files(folder: Path, extensions: Sequence[str]) -> list[Path]:
    return sorted(
        (path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in extensions),
        key=lambda path: path.name,
    )


def _is_pdf(file: AbstractFile) -> bool:
    if isinstance(file, bytes):
        return _has_pdf_header(file)
    path = Path(file)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return True
    if suffix in IMAGE_EXTENSIONS:
        return False
    try:
        with open(path, "rb") as f:
            return _has_pdf_header(f.read(1024))
    except OSError:
        return False


def _has_pdf_header(content: bytes) -> bool:
    return content[:1024].lstrip()[:5] == b"%PDF-"


class _SourcePage:
    __slots__ = ("source", "idx")

    def __init__(self, source: PageSource, idx: int) -> None:
        self.source = source
        self.idx = idx

    def __call__(self) -> np.ndarray:
        return self.source[self.idx]
