import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, TypeAlias, overload

import numpy as np

from runeocr.engine.file_utils import requires_package
from runeocr.engine.utils.common_types import AbstractFile

from .html import read_html
from .sources import (
    _PAGE_ERRORS,
    IMAGE_EXTENSIONS,
    ConcatSource,
    ImageSource,
    PageDecodeError,
    PageSource,
    PDFSource,
    _file_name,
    _is_pdf,
    _list_files,
    _UnreadablePage,
)

__all__ = ["DocumentFile"]

logger = logging.getLogger(__name__)

OnFileError: TypeAlias = Literal["raise", "skip"] | Callable[[AbstractFile, Exception], Any]


def _skip_file(on_error: OnFileError, file: AbstractFile, error: Exception) -> None:
    if callable(on_error):
        on_error(file, error)
    else:
        logger.warning(f"Skipping {_file_name(file)}, which cannot be read: {error}")


def _file_at(doc: ConcatSource, origins: list[AbstractFile | None], idx: int) -> AbstractFile:
    source_idx, page_idx = doc.locate(idx)
    source = doc.sources[source_idx]
    return source.files[page_idx] if isinstance(source, ImageSource) else origins[source_idx]  # type: ignore[return-value]


def _materialize(source: PageSource) -> list[np.ndarray]:
    try:
        return list(source)
    finally:
        source.close()


class DocumentFile:
    @overload
    @classmethod
    def from_pdf(cls, file: AbstractFile, lazy: Literal[False] = ..., **kwargs: Any) -> list[np.ndarray]: ...

    @overload
    @classmethod
    def from_pdf(cls, file: AbstractFile, lazy: Literal[True], **kwargs: Any) -> PDFSource: ...

    @overload
    @classmethod
    def from_pdf(cls, file: AbstractFile, lazy: bool, **kwargs: Any) -> list[np.ndarray] | PDFSource: ...

    @classmethod
    def from_pdf(cls, file: AbstractFile, lazy: bool = False, **kwargs: Any) -> list[np.ndarray] | PDFSource:
        source = PDFSource(file, **kwargs)
        return source if lazy else _materialize(source)

    @overload
    @classmethod
    def from_url(cls, url: str, lazy: Literal[False] = ..., **kwargs: Any) -> list[np.ndarray]: ...

    @overload
    @classmethod
    def from_url(cls, url: str, lazy: Literal[True], **kwargs: Any) -> PDFSource: ...

    @overload
    @classmethod
    def from_url(cls, url: str, lazy: bool, **kwargs: Any) -> list[np.ndarray] | PDFSource: ...

    @classmethod
    def from_url(cls, url: str, lazy: bool = False, **kwargs: Any) -> list[np.ndarray] | PDFSource:
        requires_package(
            "weasyprint",
            "`.from_url` requires weasyprint installed.\n"
            + "Installation instructions: https://doc.courtbouillon.org/weasyprint/stable/first_steps.html#installation",
        )
        pdf_stream = read_html(url)
        source = PDFSource(pdf_stream, **kwargs)
        return source if lazy else _materialize(source)

    @overload
    @classmethod
    def from_images(
        cls, files: Sequence[AbstractFile] | AbstractFile, lazy: Literal[False] = ..., **kwargs: Any
    ) -> list[np.ndarray]: ...

    @overload
    @classmethod
    def from_images(
        cls, files: Sequence[AbstractFile] | AbstractFile, lazy: Literal[True], **kwargs: Any
    ) -> ImageSource: ...

    @overload
    @classmethod
    def from_images(
        cls, files: Sequence[AbstractFile] | AbstractFile, lazy: bool, **kwargs: Any
    ) -> list[np.ndarray] | ImageSource: ...

    @classmethod
    def from_images(
        cls, files: Sequence[AbstractFile] | AbstractFile, lazy: bool = False, **kwargs: Any
    ) -> list[np.ndarray] | ImageSource:
        source = ImageSource(files, **kwargs)
        return source if lazy else _materialize(source)

    @overload
    @classmethod
    def from_files(
        cls,
        files: Sequence[AbstractFile] | AbstractFile,
        lazy: Literal[False] = ...,
        pdf_kwargs: dict[str, Any] | None = ...,
        image_kwargs: dict[str, Any] | None = ...,
        on_error: OnFileError = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @classmethod
    def from_files(
        cls,
        files: Sequence[AbstractFile] | AbstractFile,
        lazy: Literal[True],
        pdf_kwargs: dict[str, Any] | None = ...,
        image_kwargs: dict[str, Any] | None = ...,
        on_error: OnFileError = ...,
    ) -> ConcatSource: ...

    @overload
    @classmethod
    def from_files(
        cls,
        files: Sequence[AbstractFile] | AbstractFile,
        lazy: bool,
        pdf_kwargs: dict[str, Any] | None = ...,
        image_kwargs: dict[str, Any] | None = ...,
        on_error: OnFileError = ...,
    ) -> list[np.ndarray] | ConcatSource: ...

    @classmethod
    def from_files(
        cls,
        files: Sequence[AbstractFile] | AbstractFile,
        lazy: bool = False,
        pdf_kwargs: dict[str, Any] | None = None,
        image_kwargs: dict[str, Any] | None = None,
        on_error: OnFileError = "raise",
    ) -> list[np.ndarray] | ConcatSource:
        if not (on_error in ("raise", "skip") or callable(on_error)):
            raise ValueError(f"`on_error` must be 'raise', 'skip' or a callable, got {on_error!r}")
        pdf_kwargs = pdf_kwargs or {}
        image_kwargs = image_kwargs or {}

        def _readable(file: AbstractFile, open_file: Callable[[], Any]) -> Any:
            try:
                return open_file()
            except _PAGE_ERRORS as e:
                if on_error == "raise":
                    raise
                _skip_file(on_error, file, e)
                return None

        inputs: list[AbstractFile] = []
        for file in [files] if isinstance(files, (str, Path, bytes)) else files:
            if isinstance(file, (str, Path)) and Path(file).is_dir():
                inputs.extend(_list_files(Path(file), (".pdf", *IMAGE_EXTENSIONS)))
            else:
                inputs.append(file)

        def _open_url(url: str) -> PDFSource:
            try:
                return cls.from_url(url, lazy=True, **pdf_kwargs)
            except (PageDecodeError, OSError) as e:
                raise PageDecodeError(f"unable to read the web page {url}: {e}") from e

        sources: list[PageSource] = []
        origins: list[AbstractFile | None] = []
        images: list[AbstractFile] = []

        def _add_source(source: PageSource | None, origin: AbstractFile | None) -> None:
            if source is not None:
                sources.append(source)
                origins.append(origin)

        def _flush_images() -> None:
            if images:
                _add_source(ImageSource(list(images), **image_kwargs), None)
                images.clear()

        for file in inputs:
            if isinstance(file, str) and file.lower().startswith(("http://", "https://")):
                _flush_images()
                _add_source(_readable(file, lambda: _open_url(file)), file)
            elif isinstance(file, (str, Path, bytes)) and _is_pdf(file):
                _flush_images()
                _add_source(_readable(file, lambda: PDFSource(file, **pdf_kwargs)), file)
            elif on_error == "raise" or _readable(file, lambda: ImageSource([file], **image_kwargs)) is not None:
                images.append(file)
        _flush_images()

        source = ConcatSource(sources)
        if lazy:
            return source
        if on_error == "raise":
            return _materialize(source)
        pages: list[np.ndarray] = []
        try:
            for idx, page in enumerate(source._iter_indices(range(len(source)), skip_errors=True)):
                if isinstance(page, _UnreadablePage):
                    _skip_file(on_error, _file_at(source, origins, idx), page.error)
                else:
                    pages.append(page)
        finally:
            source.close()
        return pages
