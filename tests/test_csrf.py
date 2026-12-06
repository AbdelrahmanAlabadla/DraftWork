import os

import pytest
from fastapi.testclient import TestClient

from app import config
from app.api import repositories, session_middleware
from app.api.main import app


RESET = "/api/v1/auth/session/reset"
ORIGIN = "https://draftwork.test"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(config, "SESSION_COOKIE_NAME", "__Host-genexam_session")
    monkeypatch.setattr(config, "SESSION_COOKIE_SECURE", True)
    monkeypatch.setattr(config, "SESSION_COOKIE_SAMESITE", "lax")
    browser = TestClient(app, base_url=ORIGIN)
    browser.cookies.set(config.SESSION_COOKIE_NAME, "fixture-token")
    return browser


@pytest.mark.parametrize(("method", "path"), [
    ("GET", "/api/v1/me"),
    ("GET", "/api/v1/me/confirmations"),
    ("POST", "/api/v1/auth/claim"),
    ("POST", "/api/v1/auth/logout"),
    ("DELETE", "/api/v1/me"),
])
def test_unauthenticated_request_leaves_work_session_intact(client, monkeypatch, method, path):
    async def anonymous(_request):
        return None

    def unexpected(*_args):
        pytest.fail("Unauthenticated request accessed the work-session repository")

    monkeypatch.setattr(session_middleware, "authenticate", anonymous)
    for name in ("resolve_session", "create_session", "revoke_session", "revoke_session_by_token_hash"):
        monkeypatch.setattr(repositories, name, unexpected)
    response = client.request(method, path, headers={"Sec-Fetch-Site": "cross-site"})
    assert response.status_code == 401
    assert "set-cookie" not in response.headers


@pytest.mark.parametrize("headers", [
    [],
    [("Origin", "null")],
    [("Origin", "https://other.draftwork.test"), ("Sec-Fetch-Site", "same-site")],
    [("Origin", "https://draftwork.test:444")],
    [("Origin", "http://draftwork.test")],
    [("Origin", ORIGIN), ("Origin", ORIGIN)],
    [("Origin", ORIGIN), ("Sec-Fetch-Site", "cross-site")],
])
def test_reset_rejects_untrusted_origin_before_touching_session(client, monkeypatch, headers):
    def unexpected(*_args):
        pytest.fail("Rejected reset attempted session revocation")

    monkeypatch.setattr(repositories, "revoke_session_by_token_hash", unexpected)
    response = client.post(RESET, headers=headers)
    assert response.status_code == 403
    assert "set-cookie" not in response.headers


@pytest.mark.parametrize("metadata", [{}, {"Sec-Fetch-Site": "same-origin"}])
def test_same_origin_reset_revokes_cookie_session_and_clears_cookie(client, monkeypatch, metadata):
    revoked = []
    monkeypatch.setattr(repositories, "hash_session_token", lambda token: f"hashed:{token}")
    monkeypatch.setattr(repositories, "revoke_session_by_token_hash", revoked.append)
    response = client.post(RESET, headers={"Origin": ORIGIN, **metadata})
    assert response.status_code == 204
    assert revoked == ["hashed:fixture-token"]
    cookie = response.headers["set-cookie"].lower()
    for attribute in ("max-age=0", "path=/", "secure", "httponly", "samesite=lax"):
        assert attribute in cookie
    assert "domain=" not in cookie


def test_reset_without_cookie_is_safe_to_repeat(client, monkeypatch):
    client.cookies.clear()
    monkeypatch.setattr(
        repositories, "revoke_session_by_token_hash",
        lambda *_: pytest.fail("Reset without a cookie accessed the repository"),
    )
    for _ in range(2):
        assert client.post(RESET, headers={"Origin": ORIGIN}).status_code == 204


@pytest.mark.skipif(os.getenv("RUN_POSTGRES_TESTS") != "1", reason="requires isolated PostgreSQL")
def test_reset_revokes_only_the_presented_session_and_can_be_replayed(client):
    from app import db

    token = repositories.hash_session_token("fixture-token")
    other = repositories.hash_session_token("unrelated-fixture-token")
    sessions = [repositories.create_session(value)["id"] for value in (token, other)]
    try:
        assert client.post(RESET, headers={"Origin": "https://elsewhere.test"}).status_code == 403
        assert repositories.resolve_session(token) is not None
        for _ in range(2):
            client.cookies.set(config.SESSION_COOKIE_NAME, "fixture-token")
            assert client.post(RESET, headers={"Origin": ORIGIN}).status_code == 204
            assert repositories.resolve_session(token) is None
            assert repositories.resolve_session(other) is not None
    finally:
        with db.connection() as conn:
            conn.execute("DELETE FROM sessions WHERE id = ANY(%s)", (sessions,))
            conn.commit()
