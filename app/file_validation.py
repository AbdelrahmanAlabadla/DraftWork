from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class InvalidPdfError(ValueError):
    pass


def validate_pdf(path: str | Path, *, max_pages: int | None = None) -> None:
    """Validate the PDF container and optionally enforce a page limit."""
    candidate = Path(path)
    try:
        with candidate.open("rb") as source:
            if source.read(5) != b"%PDF-":
                raise InvalidPdfError("The file does not have a PDF signature")
        reader = PdfReader(str(candidate), strict=False)
        if reader.is_encrypted:
            try:
                unlocked = reader.decrypt("")
            except Exception as exc:
                raise InvalidPdfError("Encrypted PDFs are not supported") from exc
            if not unlocked:
                raise InvalidPdfError("Encrypted PDFs are not supported")
        if reader.trailer.get("/Root") is None:
            raise InvalidPdfError("The PDF document catalog is missing")
        # Resolve the page tree instead of trusting the PDF header.
        if max_pages is not None and len(reader.pages) > max_pages:
            raise InvalidPdfError(f"A PDF may contain at most {max_pages} pages")
        len(reader.pages)
    except InvalidPdfError:
        raise
    except (PdfReadError, OSError, ValueError, TypeError) as exc:
        raise InvalidPdfError("The uploaded PDF could not be read") from exc
