import asyncio
import threading
from io import BytesIO

import pytest
from fastapi import HTTPException, Request, UploadFile
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, TextStringObject

from app.api import job_routes
from app.file_validation import InvalidPdfError, validate_pdf


@pytest.mark.parametrize("password, rejected", [(None, False), ("", False), ("private", True)])
def test_educational_pdf_and_encryption(tmp_path, password, rejected):
    path = tmp_path / "book.pdf"
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    writer.add_metadata({"/Title": "JavaScript and /EmbeddedFiles — \u0627\u0644\u0631\u064a\u0627\u0636\u064a\u0627\u062a"})
    if password is not None:
        writer.encrypt(password)
    writer.write(path)
    if rejected:
        with pytest.raises(InvalidPdfError, match="Encrypted"):
            validate_pdf(path)
    else:
        validate_pdf(path)


@pytest.mark.parametrize("encrypted", [False, True])
@pytest.mark.parametrize("feature", ["embedded file", "JavaScript"])
def test_pdf_rejects_structural_attachment_and_script_action(tmp_path, encrypted, feature):
    path = tmp_path / "fixture.pdf"
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    if feature == "embedded file":
        writer.add_attachment("test.txt", b"offline fixture")
    else:
        writer.root_object[NameObject("/OpenAction")] = DictionaryObject({
            NameObject("/S"): writer._add_object(NameObject("/JavaScript")),
            NameObject("/JS"): TextStringObject(""),
        })
    if encrypted:
        writer.encrypt("")
    writer.write(path)
    with pytest.raises(InvalidPdfError, match=feature):
        validate_pdf(path)


def test_cancelled_upload_keeps_capacity_until_worker_exits(monkeypatch):
    slots = threading.BoundedSemaphore(1)
    started, finish = threading.Event(), threading.Event()
    monkeypatch.setattr(job_routes, "_upload_slots", slots)

    def accept(*_, unlimited_admission):
        assert not unlimited_admission
        started.set()
        assert finish.wait(5)
        return {"status": "queued"}

    monkeypatch.setattr(job_routes, "_accept_document", accept)

    async def run():
        async def upload():
            return await job_routes.create_document(
                Request({"type": "http"}),
                UploadFile(BytesIO(), filename="fixture.pdf"), "session", "owner", None,
            )

        first = asyncio.create_task(upload())
        try:
            assert await asyncio.to_thread(started.wait, 3)
            first.cancel()
            await asyncio.sleep(0)
            with pytest.raises(HTTPException) as blocked:
                await upload()
            assert blocked.value.status_code == 503
        finally:
            finish.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert (await upload())["status"] == "queued"

    asyncio.run(run())


def test_rejected_pdf_does_not_leave_a_temporary_upload(monkeypatch):
    observed = []
    monkeypatch.setattr(job_routes, "get_file_storage", lambda: object())

    def reject(path, *, max_pages):
        assert path.read_bytes() == b"fixture"
        assert max_pages == 300
        observed.append(path)
        raise InvalidPdfError("Invalid fixture")

    monkeypatch.setattr(job_routes, "validate_pdf", reject)
    with pytest.raises(HTTPException) as result:
        job_routes._accept_document(
            UploadFile(BytesIO(b"fixture"), filename="fixture.pdf"),
            "fixture.pdf", "session", "owner", None,
        )
    assert result.value.status_code == 400
    assert len(observed) == 1 and not observed[0].exists()
