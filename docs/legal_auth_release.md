# DraftWork legal and account release checklist

## Public documents

All three routes render both English and Arabic with the selected interface direction. The initial version is 1.0, last updated 1 December 2026. The effective date is tied to approved publication. Set the confirmed date and operator details before publishing.

| Document | Route |
| --- | --- |
| Terms and Conditions | `/terms.html` |
| Privacy Policy | `/privacy.html` |
| Cookie Policy | `/cookies.html` |

The account confirmation page lives at `/legal-accept.html`. Email/password and Google use the existing Clerk components. DraftWork separately records the checked terms agreement and privacy acknowledgment for both new and returning users. An acknowledged privacy notice is an acknowledgment of receipt.

## Clerk production setup

1. Select the production instance in the Clerk Dashboard. Open **Configure → User & authentication → Legal** (the **Legal** link in the official guide).
2. Set the **Terms of service URL** and **Privacy policy URL** to the approved HTTPS origin followed by `/terms.html` and `/privacy.html`. Enable **Require express consent to legal documents** and save. This enables Clerk's pre-completion checkbox for standard registration and on return from an OAuth identity provider. [Clerk legal setup](https://clerk.com/docs/guides/secure/legal-compliance)
3. In **Configure → Paths**, use the deployed `/sign-in.html` and `/sign-up.html` for application sign-in and sign-up. Where optional fallback destinations are configured, use the application root. Clear any global override that forces a redirect to the generation page. The components pass a completion URL carrying a validated destination. Follow the instance's Google connection setup and register the exact callback URL Clerk displays. Verify `CLERK_AUTHORIZED_PARTIES` includes the real HTTPS application origin. [Clerk redirects](https://clerk.com/docs/guides/development/customize-redirect-urls)
4. In **Users**, look up the designated administrator, ensure the specified email shows as verified, and copy the immutable `user_…` identifier from that same user's detail page. Set `DASHBOARD_ADMIN_CLERK_USER_ID` on the API in the deployment environment. Blank configuration denies all dashboard access. The formerly supported evaluation machine token has no access. The infrastructure metrics token remains separate.
5. In staging, run an email/password sign-up and a first-time Google sign-up, dismiss the native legal prompt to confirm signup cannot complete, then accept and verify the app version record. Test an existing account, a verified administrator, an ordinary user and cookie-restricted navigation. Verify the production Clerk cookie domain and actual redirects under the real HTTPS ingress.

## Application boundaries and data

The API checks a Clerk bearer token before account API operations. Top-level dashboard HTML uses Clerk's same-origin session cookie, which the same Python SDK verifies. The backend checks the configured Clerk subject and matches a currently verified email from Clerk's Backend API. Dashboard APIs and legacy aggregate aliases use the same authorization. Session cookies do not authorize state-changing API calls. Redirects allow only known same-origin application destinations and retain their query and fragment. The completion page tests dashboard access with a cookie-only HEAD request before navigating.

Apply `alembic upgrade head` before starting the updated API. Revision `0010_account_legal` adds an account table keyed by the existing unique Clerk user ID. Existing users start without confirmation rows. Terms, privacy and copyright carry versions and server-generated timestamps. AI dismissal is scoped to the current disclosure version. A material terms revision requires coordinated updates to the published copy, current Terms version in `app/api/account_legal.py`, and Clerk's policy link if the URL changes. Keep a copy of released legal text and determine the acceptance-history retention requirement before rotating versions.

Uploads are rejected before multipart parsing or dispatch unless the actor is signed in, has current legal acceptance and has confirmed copyright. An authentication redirect requires that the browser user reselect the PDF. The upload code never persists file contents to browser storage. The generation page requires explicit AI acknowledgment for an attempt unless the account already suppressed that disclosure. The API validates the current version and the existing idempotency key remains in use.

If the deployment sets a custom `CORS_ALLOW_HEADERS` for cross-origin clients, include `X-AI-Disclosure`. Same-origin browser calls use the new header to acknowledge the current disclosure for that generation attempt.

## Provider and browser inventory

| Service | Data sent by this application |
| --- | --- |
| Clerk | Account, session, sign-in and verification data. The backend retrieves profile fields and verifies administrator email status. [Privacy](https://clerk.com/legal/privacy), [DPA](https://clerk.com/legal/dpa), [Cookies](https://clerk.com/docs/guides/how-clerk-works/cookies) |
| Google Sign-in and Fonts | Optional sign-in identity and profile fields via Clerk. Font requests from front-end pages carry request metadata. [Google Privacy Policy](https://policies.google.com/privacy), [Fonts privacy FAQ](https://developers.google.com/fonts/faq/privacy) |
| LlamaParse | Source PDF and parser settings when processing cannot reuse a cached parse. [Privacy notice](https://www.llamaindex.ai/privacy-notice), [DPA](https://www.llamaindex.ai/data-processing-addendum) |
| DeepSeek | Document excerpts for title generation and relevant source, instruction and assessment data for routed model requests. [API terms](https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html), [Open Platform privacy policy](https://cdn.deepseek.com/policies/zh-CN/deepseek-open-platform-privacy-policy.html) |
| OpenAI | Relevant source, instruction and assessment data for routed API requests. Confirm logging and retention options for the actual account. [API data controls](https://developers.openai.com/api/docs/guides/your-data) |
| Hugging Face | Model downloads are made by the deployment where required. Embeddings run in the deployment. [Privacy Policy](https://huggingface.co/privacy) |
| Infrastructure | PostgreSQL, Redis and configured file storage are used by the application. Azure is the intended deployment and needs confirmation of resource types, locations and terms. [Microsoft DPA](https://www.microsoft.com/licensing/docs/view/Microsoft-Products-and-Services-Data-Protection-Addendum-DPA) |

First-party storage consists of the DraftWork session cookie, the language preference and exam refresh marker in local storage, and tab-scoped document and idempotency identifiers. Clerk authentication cookies are essential. The JavaScript SDK opts out of Clerk telemetry and the application installs no advertising or optional browser analytics cookies. Confirm the actual tenant cookie behavior and any enabled anti-bot or additional sign-in providers before launch. [Clerk telemetry](https://clerk.com/legal/telemetry)

## Owner decisions before publication

- Confirm the legal operator name, address, privacy and copyright contacts, final effective date, governing law and dispute process.
- Confirm user eligibility, minimum age and any student, parental or school authorization requirements.
- Confirm legal bases, international transfer safeguards, Azure resources and regions, the provider contracts and account-level settings.
- Confirm actual retention and deletion for source PDFs, derivative chunks and embeddings, saved exams, account/legal records, log data, backups and provider copies. Establish a staffed request channel and a complete account deletion procedure. Clerk account deletion alone does not establish erasure of app data.
- Send both languages for legal and editorial approval, then configure and verify the production Clerk instance.

## Verification

The full offline suite passed with 1,592 passed and 28 skipped. Browser tests exercised English and Arabic layout, dashboard and generation redirects, upload authentication, and copyright and AI dialogs using a simulated Clerk browser session. The real Python Clerk SDK verified signed bearer and cookie sessions offline. The deployment smoke gate passed 27 tests with one skip. A fresh PostgreSQL database migrated to `0010_account_legal` and passed all 25 targeted account, repository and concurrency tests.

The production Clerk tenant and Google OAuth callback were outside local verification. The Azure environment and final legal publication decisions are release checks.
