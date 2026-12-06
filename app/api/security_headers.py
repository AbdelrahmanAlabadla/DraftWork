from __future__ import annotations

import base64
import re
from urllib.parse import urlsplit

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app import config

_STANDARD_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
_CLERK_PROTECT = "https://*.protect.clerk.com"
_CLERK_CHALLENGE = "https://challenges.cloudflare.com"
_HOST = re.compile(r"[a-z0-9.-]+|\[[0-9a-f:]+\]", re.ASCII)
_API_DOCS_PATHS = {"/docs", "/redoc", "/docs/oauth2-redirect"}


def _clerk_origin() -> str | None:
    if not (config.CLERK_PUBLISHABLE_KEY and config.CLERK_SECRET_KEY):
        return None
    frontend_url = config.CLERK_FRONTEND_API_URL
    try:
        if not frontend_url:
            # Clerk's public key encodes the frontend host followed by a dollar sign.
            encoded_host = config.CLERK_PUBLISHABLE_KEY.split("_", 2)[2]
            frontend_url = base64.b64decode(
                encoded_host + "=" * (-len(encoded_host) % 4), validate=True
            ).decode("ascii").removesuffix("$")
        url = urlsplit(frontend_url if "://" in frontend_url else f"https://{frontend_url}")
        port = url.port
    except (IndexError, ValueError):
        return None

    scheme = url.scheme
    if scheme != "https" and (scheme != "http" or config.IS_PRODUCTION):
        return None
    host = url.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    if not _HOST.fullmatch(host) or url.username is not None:
        return None
    authority = f"{host}:{port}" if port is not None else host
    return f"{scheme}://{authority}"


def _report_only_policy() -> str:
    directives = {
        "default-src": "'self'",
        "object-src": "'none'",
        "base-uri": "'none'",
        "frame-ancestors": "'none'",
        "form-action": "'self'",
        "script-src": "'self'",
        "style-src": "'self' 'unsafe-inline' https://fonts.googleapis.com",
        "font-src": "'self' https://fonts.gstatic.com",
        "connect-src": "'self'",
        "img-src": "'self'",
        "frame-src": "'none'",
        "worker-src": "'self'",
    }
    clerk_origin = _clerk_origin()
    if clerk_origin:
        directives["script-src"] += f" {clerk_origin} {_CLERK_CHALLENGE} {_CLERK_PROTECT}"
        directives["connect-src"] += f" {clerk_origin} {_CLERK_PROTECT}:*"
        directives["img-src"] += " https://img.clerk.com"
        directives["frame-src"] = f"{_CLERK_CHALLENGE} {_CLERK_PROTECT}"
        directives["worker-src"] += " blob:"

    return "; ".join(f"{name} {value}" for name, value in directives.items())


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in _STANDARD_HEADERS.items():
                    headers[name] = value
                if config.IS_PRODUCTION and scope["scheme"] == "https":
                    hsts = f"max-age={config.HSTS_MAX_AGE}"
                    if config.HSTS_INCLUDE_SUBDOMAINS:
                        hsts += "; includeSubDomains"
                    headers["Strict-Transport-Security"] = hsts
                content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
                path = scope["path"].removeprefix(scope.get("root_path", ""))
                if content_type == "text/html" and path not in _API_DOCS_PATHS:
                    headers["Content-Security-Policy-Report-Only"] = _report_only_policy()
            await send(message)

        await self.app(scope, receive, send_with_security_headers)
