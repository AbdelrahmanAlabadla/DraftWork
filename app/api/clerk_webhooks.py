"""Verify signed Clerk deletion notifications before accepting them durably."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import time

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from app import config, db
from app.api import security_events
from app.api.data_lifecycle import record_clerk_erasure

router = APIRouter()
_MAX_BODY_BYTES = 65536


def _verified(payload: bytes, request: Request, secret: str) -> bool:
    message_id = request.headers.get("svix-id", "")
    timestamp = request.headers.get("svix-timestamp", "")
    signatures = request.headers.get("svix-signature", "")
    if (
        not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", message_id)
        or not re.fullmatch(r"[0-9]{1,12}", timestamp)
        or len(signatures) > 4096
        or abs(time.time() - int(timestamp)) > 300
        or not secret.startswith("whsec_")
    ):
        return False
    try:
        key = base64.b64decode(secret.removeprefix("whsec_"), validate=True)
    except ValueError:
        return False
    if not key:
        return False
    signed = f"{message_id}.{timestamp}.".encode("ascii") + payload
    expected = base64.b64encode(hmac.digest(key, signed, hashlib.sha256))
    return any(
        hmac.compare_digest(candidate.encode("latin-1"), b"v1," + expected)
        for candidate in signatures.split()
    )


@router.post("/webhooks/clerk", status_code=204, include_in_schema=False)
async def clerk_webhook(request: Request) -> Response:
    secret = config.CLERK_WEBHOOK_SIGNING_SECRET
    if not secret:
        raise HTTPException(404)
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > _MAX_BODY_BYTES:
            raise HTTPException(413)
        payload.extend(chunk)
    if not _verified(bytes(payload), request, secret):
        security_events.record(request, "webhook_signature_invalid")
        raise HTTPException(400, "Invalid webhook signature")
    try:
        event = json.loads(payload)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise HTTPException(400, "Invalid webhook payload") from exc
    if not isinstance(event, dict):
        raise HTTPException(400, "Invalid webhook payload")
    if event.get("type") == "user.deleted":
        data = event.get("data")
        subject = data.get("id") if isinstance(data, dict) else None
        if not isinstance(subject, str) or not re.fullmatch(r"user_[a-zA-Z0-9_-]{1,128}", subject):
            raise HTTPException(400, "Invalid Clerk subject")
        try:
            await run_in_threadpool(record_clerk_erasure, subject)
        except db.DatabaseUnavailable as exc:
            raise HTTPException(503, "Deletion queue unavailable") from exc
    return Response(status_code=204)
