"""Export endpoints: PDF / DOCX for a stored exam_id.

Export is downstream of generation; failures here never mutate or delete the
stored exam.
"""
from __future__ import annotations

import io
import zipfile
import asyncio
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.exports.common import document_export_filenames
from app.exports.html_pdf import render_answers_pdf, render_exam_pdf



class DocumentExportRequest(BaseModel):
    """Optional model selection for downloadable document archives."""
    model_numbers: list[int] | None = None


def _selected_models(
    record: dict[str, Any], body: DocumentExportRequest | None
) -> list[dict[str, Any]]:
    exams = [exam for exam in (record.get("exams") or []) if isinstance(exam, dict)]
    available = {
        int(exam.get("model_number") or 1): exam
        for exam in exams
    }
    requested = (
        list(available)
        if body is None or body.model_numbers is None
        else list(body.model_numbers)
    )
    if not requested:
        raise HTTPException(status_code=400, detail="Select at least one exam model to export.")
    if len(requested) != len(set(requested)):
        raise HTTPException(status_code=400, detail="Duplicate exam model selections are not allowed.")
    unknown = [number for number in requested if number not in available]
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown exam model selection: {', '.join(map(str, unknown))}",
        )
    selected = set(requested)
    return [exam for number, exam in available.items() if number in selected]


def _document_archive(
    record: dict[str, Any],
    selected: list[dict[str, Any]],
    extension: str,
    render_student: Callable[[dict[str, Any], dict[str, Any]], bytes],
    render_answers: Callable[[dict[str, Any], dict[str, Any]], bytes],
) -> bytes:
    metadata = dict(record.get("metadata") or {})
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for exam in selected:
            model_number = int(exam.get("model_number") or 1)
            exam_name, answers_name = document_export_filenames(
                metadata, model_number, extension
            )
            archive.writestr(exam_name, render_student(exam, metadata))
            archive.writestr(answers_name, render_answers(exam, metadata))
    return output.getvalue()


async def _pdf_document_archive(
    record: dict[str, Any], selected: list[dict[str, Any]]
) -> bytes:
    """Render selected models through the shared HTML Review renderer."""
    metadata = dict(record.get("metadata") or {})
    jobs = [
        operation(exam, metadata)
        for exam in selected
        for operation in (render_exam_pdf, render_answers_pdf)
    ]
    rendered = await asyncio.gather(*jobs)
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        index = 0
        for exam in selected:
            model_number = int(exam.get("model_number") or 1)
            exam_name, answers_name = document_export_filenames(
                metadata, model_number, "pdf"
            )
            archive.writestr(exam_name, rendered[index])
            archive.writestr(answers_name, rendered[index + 1])
            index += 2
    return output.getvalue()


def _zip_response(content: bytes) -> StreamingResponse:
    return StreamingResponse(
        io.BytesIO(content),
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="DraftWork_Export.zip"'
        },
    )
