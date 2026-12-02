import asyncio
import os
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app import config, db
from app.api import account_legal, auth_routes, repositories, session_middleware
from app.api.main import app
from app.auth import clerk
from tests.auth_fakes import stub_signed_in


@pytest.fixture
def browser(monkeypatch):
    session = {"id": "session-legal-test", "user_id": "user-test"}
    monkeypatch.setattr(repositories, "create_session", lambda _token: session)
    monkeypatch.setattr(repositories, "resolve_session", lambda _token: session)
    return TestClient(app)


@pytest.mark.parametrize("page", ["terms", "privacy", "cookies"])
def test_public_legal_pages_have_both_languages(page):
    response = TestClient(app).get(f"/{page}.html")
    assert response.status_code == 200
    assert 'lang="en" dir="ltr"' in response.text
    assert 'lang="ar" dir="rtl"' in response.text
    assert "Version 1.0" in response.text


def test_anonymous_upload_never_reads_body(monkeypatch):
    def unexpected():
        pytest.fail("Upload body was read before authentication")
        yield b""

    monkeypatch.setattr(repositories, "create_session", lambda _: pytest.fail("No session needed"))
    response = TestClient(app).post(
        "/api/v1/documents", content=unexpected(),
        headers={"Content-Type": "multipart/form-data; boundary=fake"},
    )
    assert response.status_code == 401


@pytest.mark.parametrize(
    ("accepted", "copyright", "detail"),
    [(False, False, "legal_acceptance_required"), (True, False, "copyright_confirmation_required")],
)
def test_upload_requires_both_confirmations(monkeypatch, browser, accepted, copyright, detail):
    stub_signed_in(monkeypatch, accepted=accepted, copyright=copyright)
    response = browser.post("/api/v1/documents")
    assert response.status_code == 403 and response.json()["detail"] == detail


def test_generation_requires_disclosure_or_saved_preference(monkeypatch, browser):
    stub_signed_in(monkeypatch, suppressed=False)
    def missing_document(*_args, **_kwargs):
        raise repositories.ResourceNotFound("document")

    monkeypatch.setattr(repositories, "get_document_for_session", missing_document)
    target = f"/api/v1/documents/{uuid4()}/exam-jobs"
    payload = {"mcq_count": 1, "child_ids": ["chunk"]}
    headers = {"Idempotency-Key": str(uuid4())}
    assert browser.post(target, json=payload, headers=headers).json()["detail"] == "ai_disclosure_required"
    assert browser.post(target, json=payload, headers={**headers, "X-AI-Disclosure": "old"}).status_code == 403
    response = browser.post(target, json=payload, headers={**headers, "X-AI-Disclosure": account_legal.AI_VERSION})
    assert response.status_code == 404
    stub_signed_in(monkeypatch, suppressed=True)
    assert browser.post(target, json=payload, headers=headers).status_code == 404


def test_posted_confirmations_are_bound_to_current_account_and_versions(monkeypatch, browser):
    stub_signed_in(monkeypatch, clerk_id="account-a", accepted=False)
    monkeypatch.setattr(auth_routes, "account_status", lambda _: {
        "legal_accepted": False, "terms_version": "2.0", "privacy_version": "1.0",
        "copyright_version": "1.0", "ai_version": "1.0",
    })
    recorded = []
    monkeypatch.setattr(auth_routes, "record_confirmation", lambda *args: recorded.append(args))
    url = "/api/v1/me/confirmations"
    valid = {"kind": "legal", "version": "2.0", "privacy_version": "1.0"}
    assert browser.post(url, json={**valid, "clerk_user_id": "account-b"}).status_code == 422
    assert browser.post(url, json={**valid, "version": "1.0"}).status_code == 409
    assert browser.post(url, json={"kind": "copyright", "version": "1.0"}).status_code == 403
    assert not recorded
    assert browser.post(url, json=valid).status_code == 200
    assert recorded == [("account-a", "legal")]


@pytest.mark.parametrize("configured, verified, same_id, allowed", [
    (False, True, True, False), (True, False, True, False),
    (True, True, False, False), (True, True, True, True),
])
def test_admin_requires_configured_matching_identity_and_verified_email(
    monkeypatch, configured, verified, same_id, allowed,
):
    monkeypatch.setattr(config, "DASHBOARD_ADMIN_CLERK_USER_ID", "admin-id" if configured else None)
    calls = []

    async def profile(*, user_id):
        calls.append(user_id)
        return SimpleNamespace(id=user_id, email_addresses=[
            SimpleNamespace(
                email_address="abdelrahmanalabadla@gmail.com",
                verification=SimpleNamespace(status="verified" if verified else "unverified"),
            ),
        ])

    monkeypatch.setattr(clerk, "Clerk", lambda **_: SimpleNamespace(users=SimpleNamespace(get_async=profile)))
    identity = clerk.ClerkIdentity("admin-id" if same_id else "different-id")
    assert asyncio.run(clerk.is_dashboard_admin(identity)) == allowed
    assert bool(calls) == (configured and same_id)


def test_dashboard_page_and_api_fail_closed(monkeypatch, browser):
    path = "/evaluation/reports.html?days=7"
    response = browser.get(path, follow_redirects=False)
    assert response.status_code == 303
    assert parse_qs(urlsplit(response.headers["location"]).query)["redirect_url"] == [path]
    assert browser.get("/api/eval-summary").status_code == 401

    stub_signed_in(monkeypatch)
    monkeypatch.setattr(config, "DASHBOARD_ADMIN_CLERK_USER_ID", None)
    assert browser.get(path).status_code == 403
    assert "Access Denied" in browser.get(path).text
    assert browser.post("/api/v1/evaluation/benchmarks", json={}).status_code == 403
    assert browser.get("/api/v1/api/eval-summary", headers={"X-Evaluation-Token": "old"}).status_code == 403

    async def permitted(_identity):
        return True

    monkeypatch.setattr(session_middleware, "is_dashboard_admin", permitted)
    stub_signed_in(monkeypatch, accepted=False)
    untouched = browser.get(path, follow_redirects=False)
    assert untouched.headers["location"].startswith("/legal-accept.html?")
    assert browser.get("/api/v1/evaluation/access").json()["detail"] == "legal_acceptance_required"
    stub_signed_in(monkeypatch)
    assert browser.get(path).status_code == 200
    assert browser.get("/api/v1/evaluation/access").json() == {"allowed": True}


@pytest.mark.skipif(os.getenv("RUN_POSTGRES_TESTS") != "1", reason="requires temporary PostgreSQL")
def test_confirmations_survive_sessions_and_recheck_changed_terms(monkeypatch):
    clerk_id = f"test-{uuid4()}"
    repositories.upsert_user(clerk_id)
    try:
        assert not account_legal.account_status(clerk_id)["legal_accepted"]
        for kind in ("legal", "copyright", "ai"):
            account_legal.record_confirmation(clerk_id, kind)
        current = account_legal.account_status(clerk_id)
        assert current["legal_accepted"] and current["copyright_confirmed"] and current["ai_disclaimer_suppressed"]
        with db.connection() as connection:
            timestamps = connection.execute(
                "SELECT terms_at, privacy_at, copyright_at FROM account_legal WHERE clerk_user_id = %s",
                (clerk_id,),
            ).fetchone()
        assert all(timestamps)
        monkeypatch.setattr(account_legal, "TERMS_VERSION", "2.0")
        assert not account_legal.account_status(clerk_id)["legal_accepted"]
        assert account_legal.account_status(clerk_id)["copyright_confirmed"]
        account_legal.record_confirmation(clerk_id, "legal")
        assert account_legal.account_status(clerk_id)["legal_accepted"]
    finally:
        with db.connection() as connection:
            connection.execute("DELETE FROM users WHERE clerk_user_id = %s", (clerk_id,))
            connection.commit()
