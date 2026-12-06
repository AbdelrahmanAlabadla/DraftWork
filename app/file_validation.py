from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError
from pypdf.generic import ArrayObject, DictionaryObject, IndirectObject, StreamObject


class InvalidPdfError(ValueError):
    pass


def _validate_pdf_objects(catalog: DictionaryObject) -> None:
    """Inspect reachable PDF structure without reading or decoding stream content."""
    pending = [catalog]
    references = set()
    containers = set()
    while pending:
        node = pending.pop()
        if isinstance(node, IndirectObject):
            identity = (node.idnum, node.generation)
            if identity in references:
                continue
            references.add(identity)
            node = node.get_object()
        if not isinstance(node, (DictionaryObject, ArrayObject)) or id(node) in containers:
            continue
        containers.add(id(node))
        if isinstance(node, ArrayObject):
            pending.extend(node)
            continue
        if "/S" in node and node["/S"] == "/JavaScript":
            raise InvalidPdfError("PDFs containing JavaScript are not supported")
        if isinstance(node, StreamObject) and "/Type" in node and node["/Type"] == "/EmbeddedFile":
            raise InvalidPdfError("PDFs containing embedded files are not supported")
        files = node.get("/EF")
        if files is not None:
            files = files.get_object()
            if isinstance(files, DictionaryObject) and any(
                isinstance(value.get_object(), StreamObject) for value in files.values()
            ):
                raise InvalidPdfError("PDFs containing embedded files are not supported")
        pending.extend(node.values())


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
        catalog = reader.root_object
        if not isinstance(catalog, DictionaryObject):
            raise InvalidPdfError("The PDF document catalog is missing")
        # Resolve the page tree instead of trusting the PDF header.
        if max_pages is not None and len(reader.pages) > max_pages:
            raise InvalidPdfError(f"A PDF may contain at most {max_pages} pages")
        len(reader.pages)
        _validate_pdf_objects(catalog)
    except InvalidPdfError:
        raise
    except (PdfReadError, OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        raise InvalidPdfError("The uploaded PDF could not be read") from exc
