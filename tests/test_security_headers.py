from __future__ import annotations

from base64 import b64encode
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright
from starlette.middleware.httpsredirect import HTTPSRedirectMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app import config
from app.api import session_middleware
from app.api.main import application
from app.api.security_headers import SecurityHeadersMiddleware


def assert_standard_headers(response):
    assert response.headers.get_list("X-Content-Type-Options") == ["nosniff"]
    assert response.headers.get_list("X-Frame-Options") == ["DENY"]
    assert response.headers.get_list("Referrer-Policy") == ["strict-origin-when-cross-origin"]
    assert response.headers.get_list("Permissions-Policy") == [
        "camera=(), microphone=(), geolocation=()"
    ]
    assert "Content-Security-Policy" not in response.headers


def test_headers_on_api_static_files_and_maintenance(monkeypatch, tmp_path):
    async def anonymous(_request, **_options):
        return None

    monkeypatch.setattr(session_middleware, "authenticate", anonymous)
    monkeypatch.setattr(config, "LOCAL_STORAGE_ROOT", tmp_path / "storage")
    (tmp_path / ".deployment-maintenance").touch()
    client = TestClient(application, follow_redirects=False)
    for method, path, status, document in [
        ("GET", "/openapi.json", 200, False),
        ("GET", "/docs", 200, False),
        ("GET", "/redoc", 200, False),
        ("GET", "/index.html", 200, True),
        ("GET", "/sign-in.html", 200, True),
        ("HEAD", "/index.html", 200, True),
        ("GET", "/js/main.js", 200, False),
        ("GET", "/vendor/clerk/ar-SA.mjs", 200, False),
        ("GET", "/css/print.css", 200, False),
        ("GET", "/evaluation/overview.html", 303, False),
        ("GET", "/api/v1/evaluation/overview", 401, False),
        ("GET", "/missing-static-page", 404, True),
        ("POST", "/api/v1/documents", 503, False),
    ]:
        response = client.request(method, path)
        assert response.status_code == status, path
        assert_standard_headers(response)
        assert ("Content-Security-Policy-Report-Only" in response.headers) == document
        assert "Strict-Transport-Security" not in response.headers
        if status == 303:
            assert response.headers["Location"].startswith("/sign-in.html?redirect_url=")
        if path.endswith((".js", ".mjs")):
            assert "javascript" in response.headers["Content-Type"]
        if path.endswith(".css"):
            assert response.headers["Content-Type"].startswith("text/css")

    first = client.get("/index.html")
    cached = client.get("/index.html", headers={"If-None-Match": first.headers["ETag"]})
    assert cached.status_code == 304
    assert_standard_headers(cached)


def test_headers_wrap_redirects_preflight_and_framework_errors(monkeypatch):
    service = FastAPI()

    @service.get("/value/{value}")
    def get_value(value: int):
        raise RuntimeError("Test Starlette's unhandled error response")

    service.add_middleware(CORSMiddleware, allow_origins=["https://origin.test"])
    service.add_middleware(HTTPSRedirectMiddleware)
    service.add_middleware(TrustedHostMiddleware, allowed_hosts=["testserver"])
    client = TestClient(
        SecurityHeadersMiddleware(service), follow_redirects=False, raise_server_exceptions=False
    )
    monkeypatch.setattr(config, "IS_PRODUCTION", True)
    monkeypatch.setattr(config, "HSTS_MAX_AGE", 300)
    monkeypatch.setattr(config, "HSTS_INCLUDE_SUBDOMAINS", False)

    redirect = client.get("http://testserver/value/1", headers={"X-Forwarded-Proto": "https"})
    assert redirect.status_code == 307
    assert redirect.headers["Location"] == "https://testserver/value/1"
    assert_standard_headers(redirect)
    assert "Strict-Transport-Security" not in redirect.headers

    for response, status in [
        (client.get("https://other.test/value/1"), 400),
        (client.get("https://testserver/missing"), 404),
        (client.get("https://testserver/value/bad"), 422),
        (client.get("https://testserver/value/1"), 500),
        (client.options("https://testserver/value/1", headers={
            "Origin": "https://origin.test", "Access-Control-Request-Method": "GET"
        }), 200),
    ]:
        assert response.status_code == status
        assert_standard_headers(response)
        assert response.headers.get_list("Strict-Transport-Security") == ["max-age=300"]

    monkeypatch.setattr(config, "HSTS_MAX_AGE", 31536000)
    monkeypatch.setattr(config, "HSTS_INCLUDE_SUBDOMAINS", True)
    assert client.get("https://testserver/missing").headers["Strict-Transport-Security"] == (
        "max-age=31536000; includeSubDomains"
    )
    monkeypatch.setattr(config, "IS_PRODUCTION", False)
    assert "Strict-Transport-Security" not in client.get("https://testserver/missing").headers


@pytest.mark.parametrize("frontend_url, expected", [
    (None, "https://clerk.test"),
    ("https://CLERK.example.test:8443/path", "https://clerk.example.test:8443"),
    ("https://clerk.test;script-src", None),
])
def test_csp_clerk_sources(monkeypatch, frontend_url, expected):
    monkeypatch.setattr(config, "CLERK_PUBLISHABLE_KEY", "pk_test_" + b64encode(b"clerk.test$").decode("ascii"))
    monkeypatch.setattr(config, "CLERK_SECRET_KEY", "offline-test")
    monkeypatch.setattr(config, "CLERK_FRONTEND_API_URL", frontend_url)
    response = TestClient(application).get("/sign-in.html")
    policy = response.headers["Content-Security-Policy-Report-Only"]
    assert_standard_headers(response)
    assert "object-src 'none'" in policy
    assert "https://fonts.googleapis.com" in policy
    assert "https://fonts.gstatic.com" in policy
    script_src = next(part for part in policy.split("; ") if part.startswith("script-src "))
    if expected:
        assert expected in script_src.split()
        assert "https://challenges.cloudflare.com" in policy
        assert "https://*.protect.clerk.com:*" in policy
        assert "worker-src 'self' blob:" in policy
    else:
        assert script_src == "script-src 'self'"
    assert "'unsafe-inline'" not in script_src
    assert "'unsafe-eval'" not in script_src


@pytest.mark.parametrize(("language", "direction", "main_loads"), [
    ("en", "ltr", True),
    ("ar", "rtl", True),
    ("en", "ltr", False),
])
def test_chromium_startup_without_csp_violations(monkeypatch, language, direction, main_loads):
    monkeypatch.setattr(config, "CLERK_PUBLISHABLE_KEY", None)
    client = TestClient(application)
    with sync_playwright() as playwright:
        if not Path(playwright.chromium.executable_path).exists():
            pytest.skip("Chromium is required for the CSP browser test")
        with playwright.chromium.launch() as browser:
            page = browser.new_page()
            page.clock.install()
            page.add_init_script(f"localStorage.setItem('ui_lang', '{language}')")
            page.add_init_script("""
                window.cspViolations = [];
                document.addEventListener("securitypolicyviolation", event => {
                    window.cspViolations.push([
                        event.disposition, event.effectiveDirective, event.blockedURI
                    ]);
                });
            """)

            def route_request(route):
                url = urlsplit(route.request.url)
                if url.hostname != "127.0.0.1":
                    return route.abort()
                if not main_loads and url.path == "/js/main.js":
                    return route.abort()
                response = client.get(url.path + (f"?{url.query}" if url.query else ""))
                return route.fulfill(
                    status=response.status_code, headers=dict(response.headers), body=response.content
                )

            page.route("**/*", route_request)
            response = page.goto("http://127.0.0.1/index.html")
            assert "content-security-policy-report-only" in response.headers
            assert "content-security-policy" not in response.headers
            if main_loads:
                page.wait_for_function("!!window.katex && window.__dwBooted")
                assert page.locator("html").get_attribute("dir") == direction
                assert "katex" in page.evaluate("window.katex.renderToString('x^2')")
                assert page.evaluate("""
                async () => {
                    const { lineChart } = await import('/js/evaluation/charts.js');
                    const container = document.createElement('div');
                    container.innerHTML = lineChart({
                        labels: ['Day 1'], series: [{ name: 'Runs', values: [2] }]
                    });
                    document.body.append(container);
                    return Boolean(container.querySelector('svg'));
                }
                """)
            page.clock.run_for(5000)
            assert page.get_by_text("UI failed to start.", exact=False).is_visible() != main_loads
            assert page.evaluate("window.cspViolations") == []
