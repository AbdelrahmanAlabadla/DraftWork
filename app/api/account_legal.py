"""Versioned confirmations bound to a verified Clerk account."""
from app import db

TERMS_VERSION = "1.0"
PRIVACY_VERSION = "1.0"
COPYRIGHT_VERSION = "1.0"
AI_VERSION = "1.0"


def account_status(clerk_id: str) -> dict:
    with db.connection() as connection:
        row = connection.execute(
            """SELECT terms_version, privacy_version, copyright_version, ai_disclaimer_version
               FROM account_legal WHERE clerk_user_id = %s""",
            (clerk_id,),
        ).fetchone()
    terms, privacy, copyright_version, ai_version = row or (None, None, None, None)
    return {
        "terms_version": TERMS_VERSION,
        "privacy_version": PRIVACY_VERSION,
        "copyright_version": COPYRIGHT_VERSION,
        "ai_version": AI_VERSION,
        "legal_accepted": terms == TERMS_VERSION and privacy == PRIVACY_VERSION,
        "copyright_confirmed": copyright_version is not None,
        "ai_disclaimer_suppressed": ai_version == AI_VERSION,
    }


def record_confirmation(clerk_id: str, kind: str) -> None:
    statements = {
        "legal": (
            """INSERT INTO account_legal (clerk_user_id, terms_version, terms_at, privacy_version, privacy_at)
               VALUES (%s, %s, NOW(), %s, NOW())
               ON CONFLICT (clerk_user_id) DO UPDATE
               SET terms_version = EXCLUDED.terms_version, terms_at = EXCLUDED.terms_at,
                   privacy_version = EXCLUDED.privacy_version, privacy_at = EXCLUDED.privacy_at
               WHERE account_legal.terms_version IS DISTINCT FROM EXCLUDED.terms_version
                  OR account_legal.privacy_version IS DISTINCT FROM EXCLUDED.privacy_version""",
            (clerk_id, TERMS_VERSION, PRIVACY_VERSION),
        ),
        "copyright": (
            """INSERT INTO account_legal (clerk_user_id, copyright_version, copyright_at)
               VALUES (%s, %s, NOW())
               ON CONFLICT (clerk_user_id) DO UPDATE SET copyright_version = EXCLUDED.copyright_version,
                   copyright_at = EXCLUDED.copyright_at
               WHERE account_legal.copyright_version IS NULL""",
            (clerk_id, COPYRIGHT_VERSION),
        ),
        "ai": (
            """INSERT INTO account_legal (clerk_user_id, ai_disclaimer_version)
               VALUES (%s, %s) ON CONFLICT (clerk_user_id) DO UPDATE
               SET ai_disclaimer_version = EXCLUDED.ai_disclaimer_version""",
            (clerk_id, AI_VERSION),
        ),
    }
    sql, params = statements[kind]
    with db.connection() as connection:
        connection.execute(sql, params)
        connection.commit()
