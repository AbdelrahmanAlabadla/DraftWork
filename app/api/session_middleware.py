from __future__ import annotations

import secrets
from pathlib import Path
from posixpath import normpath
from urllib.parse import urlencode

from fastapi import HTTPException, Request
from app.api import security_events
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import FileResponse, JSONResponse, RedirectResponse, Response

from app import config, db
from app.api import repositories
from app.api.account_legal import AI_VERSION, account_status
from app.api.request_context import reset_session_id, set_session_id
from app.auth.clerk import ClerkIdentityMissing, authenticate, fetch_profile, is_dashboard_admin
from app.errors import ErrorCode, public_error_payload


def _needs_session(path: str) -> bool:
    # The versioned API owns durable session and account state.
    return path.startswith("/api/v1/") and path.rstrip("/") not in {
        "/api/v1/auth/config", "/api/v1/auth/session/reset",
    }


def _denied(status: int, code: str) -> JSONResponse:
    return JSONResponse({"detail": code}, status_code=status, headers={"Cache-Control": "no-store"})


def _dashboard_path(path: str) -> bool:
    return (
        path == "/api/v1/evaluation" or path.startswith("/api/v1/evaluation/")
        or path in {"/api/eval-summary", "/api/v1/eval-summary", "/api/v1/api/eval-summary"}
    )


def _create_session() -> tuple[dict, str]:
    token = secrets.token_urlsafe(config.SESSION_TOKEN_BYTES)
    return repositories.create_session(repositories.hash_session_token(token)), token


class SessionMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        path = request.url.path
        # Normalize path separators and dot segments as the static file handler does.
        normalized = normpath("/" + path.replace("\\", "/").lstrip("/"))
        # Windows serves static files case-insensitively and may ignore trailing dots.
        normalized = "/".join(part.rstrip(" .").casefold() for part in normalized.split("/"))
        dashboard_page = normalized in {"/evaluation", "/eval.html"} or normalized.startswith("/evaluation/")
        dashboard_api = _dashboard_path(normalized)
        upload = request.method == "POST" and path.rstrip("/") == "/api/v1/documents"
        generation = (
            request.method == "POST" and path.startswith("/api/v1/documents/")
            and path.rstrip("/").endswith("/exam-jobs")
        )
        protected = (
            dashboard_api or upload or generation
            or path.startswith(("/api/v1/documents", "/api/v1/jobs/", "/api/v1/exams/", "/api/v1/me/exams"))
        )
        account_erasure = path.rstrip("/") == "/api/v1/me" and request.method == "DELETE"
        asset_erasure = request.method == "DELETE" and path.startswith(
            ("/api/v1/documents/", "/api/v1/exams/")
        )
        if not (_needs_session(path) or protected or dashboard_page):
            return await call_next(request)

        try:
            if dashboard_page:
                identity = await authenticate(request, allow_cookie=True)
            else:
                identity = await authenticate(request)
        except ValueError:
            identity = None
            if not dashboard_page:
                security_events.record(request, "invalid_session")
                return _denied(401, "invalid_session")
        except Exception:
            return _denied(503, "authentication_unavailable")
        if identity is None and dashboard_page:
            destination = path + (f"?{request.url.query}" if request.url.query else "")
            return RedirectResponse("/sign-in.html?" + urlencode({"redirect_url": destination}), status_code=303)
        if identity is None and protected:
            security_events.record(request, "authentication_required")
            return _denied(401, "authentication_required")
        if identity is None:
            response = await call_next(request)
            if path.startswith("/api/v1/me"):
                response.headers["Cache-Control"] = "private, no-store"
            return response

        cookie_name = config.SESSION_COOKIE_NAME
        raw_token = request.cookies.get(cookie_name)
        new_token: str | None = None
        try:
            if dashboard_page or dashboard_api:
                try:
                    authorized = await is_dashboard_admin(identity)
                except Exception:
                    return _denied(503, "authentication_unavailable")
                if not authorized:
                    security_events.record(request, "admin_required")
                    if dashboard_page:
                        return FileResponse(
                            Path(__file__).resolve().parents[2] / "FrontEnd" / "access-denied.html",
                            status_code=403, headers={"Cache-Control": "no-store"},
                        )
                    return _denied(403, "access_denied")
                request.state.dashboard_authorized = True
            if (upload or generation) and identity.clerk_user_id == config.DASHBOARD_ADMIN_CLERK_USER_ID:
                try:
                    request.state.unlimited_job_admission = await is_dashboard_admin(identity)
                except Exception:
                    return _denied(503, "authentication_unavailable")
            if (protected or dashboard_page) and not asset_erasure:
                legal = account_status(identity.clerk_user_id)
                if not legal["legal_accepted"]:
                    if dashboard_page:
                        destination = path + (f"?{request.url.query}" if request.url.query else "")
                        return RedirectResponse("/legal-accept.html?" + urlencode({"redirect_url": destination}), status_code=303)
                    return _denied(403, "legal_acceptance_required")
                if upload and not legal["copyright_confirmed"]:
                    return _denied(403, "copyright_confirmation_required")
                if generation and not legal["ai_disclaimer_suppressed"] and request.headers.get("X-AI-Disclosure") != AI_VERSION:
                    return _denied(403, "ai_disclosure_required")
            if dashboard_page:
                response = await call_next(request)
                response.headers["Cache-Control"] = "no-store"
                return response
            session = (
                repositories.resolve_session(repositories.hash_session_token(raw_token))
                if raw_token
                else None
            )
            if session is None:
                session, new_token = _create_session()

            current_owner = str(session["user_id"]) if session.get("user_id") else None
            user = repositories.get_user_by_clerk_id(identity.clerk_user_id)
            if user is None:
                try:
                    profile = await fetch_profile(identity.clerk_user_id)
                except ClerkIdentityMissing:
                    return _denied(401, "account_deleted")
                except Exception:
                    return _denied(503, "authentication_unavailable")
                user = repositories.upsert_user(identity.clerk_user_id, **profile)
            user_id = str(user["id"])
            if current_owner is not None and current_owner != user_id:
                repositories.revoke_session(str(session["id"]))
                session, new_token = _create_session()
            try:
                session = repositories.claim_session(str(session["id"]), user_id)
            except repositories.SessionOwnershipConflict:
                # A concurrent login claimed the anonymous cookie first.
                # Keep that claim intact and give this identity a new session.
                session, new_token = _create_session()
                session = repositories.claim_session(str(session["id"]), user_id)
            request.state.user_id = user_id
            request.state.clerk_user_id = identity.clerk_user_id
        except repositories.AccountErased:
            return _denied(401, "account_deleted")
        except db.DatabaseUnavailable:
            request_id = getattr(request.state, "request_id", "-")
            return JSONResponse(
                status_code=503,
                content=public_error_payload(
                    ErrorCode.DATABASE_UNAVAILABLE,
                    "Application database is temporarily unavailable",
                    request_id,
                    retryable=True,
                ),
            )

        session_id = str(session["id"])
        request.state.session_id = session_id
        context_token = set_session_id(session_id)
        try:
            response = await call_next(request)
        finally:
            reset_session_id(context_token)
        if protected or path.startswith("/api/v1/me"):
            response.headers["Cache-Control"] = "private, no-store"

        if getattr(request.state, "rotate_session_after_response", False):
            try:
                repositories.revoke_session(session_id)
                _, new_token = _create_session()
            except db.DatabaseUnavailable:
                return JSONResponse(status_code=503, content={"detail": "Database unavailable"})

        if new_token is not None and not (account_erasure and response.status_code == 202):
            response.set_cookie(
                key=cookie_name,
                value=new_token,
                max_age=config.SESSION_TTL_SECONDS,
                httponly=True,
                secure=config.SESSION_COOKIE_SECURE,
                samesite=config.SESSION_COOKIE_SAMESITE,
                path="/",
            )
        return response


def require_session_id(request: Request) -> str:
    session_id = getattr(request.state, "session_id", None)
    if not session_id:
        raise HTTPException(status_code=401, detail="Session is required")
    return str(session_id)


def optional_user_id(request: Request) -> str | None:
    user_id = getattr(request.state, "user_id", None)
    return str(user_id) if user_id else None


def require_user_id(request: Request) -> str:
    user_id = optional_user_id(request)
    if not user_id:
        security_events.record(request, "authentication_required")
        raise HTTPException(status_code=401, detail="Authentication is required")
    return user_id


def require_dashboard_access(request: Request) -> None:
    require_user_id(request)
    if not getattr(request.state, "dashboard_authorized", False):
        security_events.record(request, "admin_required")
        raise HTTPException(status_code=403, detail="access_denied")
