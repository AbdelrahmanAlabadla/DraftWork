from app.api import session_middleware
from app.auth.clerk import ClerkIdentity


def stub_signed_in(monkeypatch, *, clerk_id="clerk-test", accepted=True, copyright=True, suppressed=True):
    async def authenticate(_request, **_options):
        return ClerkIdentity(clerk_id)

    monkeypatch.setattr(session_middleware, "authenticate", authenticate)
    monkeypatch.setattr(
        session_middleware, "account_status",
        lambda _clerk_id: {
            "legal_accepted": accepted, "copyright_confirmed": copyright,
            "ai_disclaimer_suppressed": suppressed,
        },
    )
    monkeypatch.setattr(session_middleware.repositories, "get_user_by_clerk_id", lambda _id: {"id": "user-test"})
    monkeypatch.setattr(
        session_middleware.repositories, "claim_session",
        lambda session_id, user_id: {"id": session_id, "user_id": user_id},
    )
