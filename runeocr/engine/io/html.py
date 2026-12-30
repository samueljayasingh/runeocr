from typing import Any

__all__ = ["read_html"]


def read_html(url: str, **kwargs: Any) -> bytes:
    from weasyprint import HTML

    return HTML(url, **kwargs).write_pdf()
