from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict
from typing import Literal

from app import config, db
from app.api import repositories, security_events
from app.api.data_lifecycle import ErasureConflict, request_erasure
from app.api.account_legal import account_status, record_confirmation
from app.api.session_middleware import require_session_id, require_user_id
from app.privacy import public_processing_metadata

router = APIRouter(prefix="/api/v1", tags=["authentication"])


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["legal", "copyright", "ai"]
    version: str
    privacy_version: str | None = None


@router.get("/me/confirmations")
def confirmations(request: Request, _user: str = Depends(require_user_id)) -> dict:
    return account_status(request.state.clerk_user_id)


@router.post("/me/confirmations")
def confirm(
    body: Confirmation, request: Request, _user: str = Depends(require_user_id),
) -> dict:
    clerk_id = request.state.clerk_user_id
    current = account_status(clerk_id)
    expected = {"legal": "terms_version", "copyright": "copyright_version", "ai": "ai_version"}
    if body.version != current[expected[body.kind]] or (
        body.kind == "legal" and body.privacy_version != current["privacy_version"]
    ):
        raise HTTPException(409, detail="confirmation_version_changed")
    if body.kind != "legal" and not current["legal_accepted"]:
        raise HTTPException(403, detail="legal_acceptance_required")
    record_confirmation(clerk_id, body.kind)
    return account_status(clerk_id)


@router.get("/auth/config")
def auth_config() -> dict[str, str | bool | None]:
    return {
        "enabled": bool(config.CLERK_PUBLISHABLE_KEY and config.CLERK_SECRET_KEY),
        "publishable_key": config.CLERK_PUBLISHABLE_KEY,
        "frontend_api_url": config.CLERK_FRONTEND_API_URL,
    }


@router.post("/auth/claim")
def claim_current_session(
    session_id: str = Depends(require_session_id),
    user_id: str = Depends(require_user_id),
) -> dict[str, str]:
    # SessionMiddleware performs the locked, idempotent claim before routing.
    return {"status": "claimed", "session_id": session_id, "user_id": user_id}


@router.post("/auth/logout")
def logout(request: Request, _user_id: str = Depends(require_user_id)) -> dict[str, str]:
    request.state.rotate_session_after_response = True
    return {"status": "signed_out"}


@router.post("/auth/session/reset", status_code=204)
def reset_work_session(request: Request) -> Response:
    """Clean up the work session after Clerk has already signed out."""
    url = request.url
    host = url.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    default_port = 443 if url.scheme == "https" else 80
    port = f":{url.port}" if url.port is not None and url.port != default_port else ""
    expected_origin = f"{url.scheme}://{host}{port}"
    if (
        request.headers.getlist("origin") != [expected_origin]
        or request.headers.getlist("sec-fetch-site") not in ([], ["same-origin"])
    ):
        security_events.record(request, "origin_rejected")
        return Response(status_code=403, headers={"Cache-Control": "no-store"})

    token = request.cookies.get(config.SESSION_COOKIE_NAME)
    if token:
        try:
            repositories.revoke_session_by_token_hash(repositories.hash_session_token(token))
        except db.DatabaseUnavailable as exc:
            raise HTTPException(503, detail="Database unavailable") from exc

    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    response.delete_cookie(
        config.SESSION_COOKIE_NAME, path="/", secure=config.SESSION_COOKIE_SECURE,
        httponly=True, samesite=config.SESSION_COOKIE_SAMESITE,
    )
    return response


@router.get("/me")
def me(user_id: str = Depends(require_user_id)) -> dict:
    user = repositories.get_user(user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    return {
        "id": str(user["id"]),
        "primary_email": user.get("primary_email"),
        "display_name": user.get("display_name"),
        "image_url": user.get("image_url"),
        "created_at": user["created_at"],
        "last_login_at": user.get("last_login_at"),
    }


@router.delete("/me", status_code=202)
def erase_account(response: Response, user_id: str = Depends(require_user_id)) -> dict[str, str]:
    try:
        request_erasure(user_id, "account")
    except ErasureConflict as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except repositories.ResourceNotFound as exc:
        raise HTTPException(404, detail="Account not found") from exc
    response.delete_cookie(
        config.SESSION_COOKIE_NAME, path="/", secure=config.SESSION_COOKIE_SECURE,
        httponly=True, samesite=config.SESSION_COOKIE_SAMESITE,
    )
    return {"status": "deletion_accepted"}


@router.get("/me/exams")
def my_exams(user_id: str = Depends(require_user_id)) -> dict[str, list[dict]]:
    return {"exams": public_processing_metadata(repositories.list_exams_for_user(user_id))}
