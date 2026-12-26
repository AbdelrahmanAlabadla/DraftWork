import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import expect, sync_playwright


@pytest.fixture
def site():
    root = Path(__file__).resolve().parents[1] / "FrontEnd"
    handler = partial(SimpleHTTPRequestHandler, directory=str(root))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def browser():
    with sync_playwright() as playwright:
        if not Path(playwright.chromium.executable_path).exists():
            pytest.skip("Chromium is required for frontend integration tests")
        launched = playwright.chromium.launch()
        try:
            yield launched
        finally:
            launched.close()


class AccountAPI:
    def __init__(self, page, site, signed_in=False):
        self.site = site
        self.signed_in = signed_in
        self.admin = False
        self.uploads = 0
        self.generations = 0
        self.state = dict(terms_version="1.0", privacy_version="1.0", copyright_version="1.0",
                          ai_version="1.0", legal_accepted=False, copyright_confirmed=False,
                          ai_disclaimer_suppressed=False)
        page.route("**/*", self.route)

    def route(self, route):
        request = route.request
        url = urlsplit(request.url)
        path = url.path
        if url.hostname == "clerk.example.test":
            return route.fulfill(content_type="application/javascript", body=f"""
                window.Clerk = {{
                    isSignedIn: {str(self.signed_in).lower()},
                    session: {{id: "fake-session", getToken: async () => "offline-session"}},
                    load: async () => {{}},
                    addListener: (listener) => {{ window.offlineClerkListener = listener; }},
                    mountUserButton: (_, options) => {{ window.accountMenu = options; }},
                    mountSignIn: (root, options) => {{
                        window.authOptions = options;
                        const link = document.createElement("a");
                        link.href = options.signUpUrl;
                        link.textContent = "Sign up";
                        root.append(link);
                    }},
                    mountSignUp: (root, options) => {{
                        window.authOptions = options;
                        const link = document.createElement("a");
                        link.href = options.signInUrl;
                        link.textContent = "Sign in";
                        root.append(link);
                    }},
                }};
            """)
        if f"{url.scheme}://{url.netloc}" != self.site:
            return route.abort()
        if request.method == "HEAD" and path.startswith("/evaluation/"):
            return route.fulfill(status=200 if self.admin else 403)
        if not path.startswith("/api/v1/"):
            return route.continue_()
        if path.endswith("/auth/config"):
            return route.fulfill(json={"enabled": True, "publishable_key": "fixture",
                                       "frontend_api_url": "https://clerk.example.test"})
        if path.endswith("/me/confirmations"):
            if request.method == "POST":
                kind = request.post_data_json["kind"]
                flag = {"legal": "legal_accepted", "copyright": "copyright_confirmed",
                        "ai": "ai_disclaimer_suppressed"}[kind]
                self.state[flag] = True
            return route.fulfill(json=self.state)
        if path.endswith("/evaluation/access"):
            return route.fulfill(status=200 if self.admin else 403, json={"allowed": self.admin})
        if path.endswith("/documents") and request.method == "POST":
            self.uploads += 1
            return route.fulfill(status=202, json={"document_id": "doc", "job_id": "upload"})
        if path.endswith("/documents/doc"):
            return route.fulfill(json={"status": "ready", "structure": {
                "sections": [{"title": "Source", "child_ids": ["chunk"]}],
            }})
        if path.endswith("/exam-jobs"):
            self.generations += 1
            assert request.headers["x-ai-disclosure"] == "1.0"
            assert request.headers["idempotency-key"]
            return route.fulfill(status=202, json={"job_id": "generation", "exam_id": "exam"})
        if "/jobs/" in path:
            return route.fulfill(json={"status": "completed", "exam_id": "exam"})
        if path.endswith("/exams/exam"):
            return route.fulfill(json={"exams": [], "metadata": {}})
        return route.fulfill(json={})


def test_clerk_user_button_signout_posts_same_origin_reset(site, browser):
    page = browser.new_page()
    api = AccountAPI(page, site, signed_in=True)
    api.state.update(legal_accepted=True, copyright_confirmed=True)
    page.goto(site)
    page.wait_for_function("Boolean(window.offlineClerkListener)")
    with page.expect_request(lambda request: request.url.endswith("/auth/session/reset")) as pending:
        page.evaluate("""async () => {
            window.Clerk.isSignedIn = false;
            window.Clerk.session = null;
            await window.offlineClerkListener();
        }""")
    request = pending.value
    assert request.method == "POST"
    assert request.header_value("origin") == site
    assert request.header_value("authorization") is None
    page.close()


@pytest.mark.parametrize(("width", "language"), [(1440, "en"), (390, "ar")])
def test_account_management_pages_keep_confirmed_deletion_in_draftwork(site, browser, width, language):
    page = browser.new_page(viewport={"width": width, "height": 800})
    AccountAPI(page, site, signed_in=True).state.update(legal_accepted=True, copyright_confirmed=True)
    page.add_init_script(f"localStorage.setItem('ui_lang', '{language}')")
    deleted = []

    def documents(route):
        assert route.request.headers["authorization"] == "Bearer offline-session"
        route.fulfill(json={"documents": [{"filename": "<b>source.pdf</b>", "document_id": "doc"}]})

    def delete(route):
        assert route.request.method == "DELETE"
        assert route.request.headers["authorization"] == "Bearer offline-session"
        deleted.append(urlsplit(route.request.url).path)
        route.fulfill(status=409, json={"detail": "deletion_wait_for_jobs"})

    page.route("**/api/v1/documents", documents)
    page.route("**/api/v1/documents/doc", delete)
    page.route("**/api/v1/me", delete)
    page.goto(site)
    page.wait_for_function("Boolean(window.accountMenu)")
    assert page.evaluate("accountMenu.customMenuItems.map(item => item.label)") == [
        "manageAccount", "My Exams" if language == "en" else "اختباراتي", "signOut",
    ]
    assert page.evaluate("accountMenu.userProfileProps.appearance.elements.profileSection__danger.display") == "none"
    assert page.evaluate("accountMenu.userProfileProps.customPages.slice(0, 2).map(item => item.label)") == ["account", "security"]
    page.evaluate("""() => {
        const host = document.createElement("div");
        host.id = "offline-clerk-profile";
        host.style.maxWidth = "min(480px, calc(100vw - 32px))";
        document.body.prepend(host);
        accountMenu.userProfileProps.customPages.find(item => item.url === "draftwork-documents").mount(host);
    }""")
    host = page.locator("#offline-clerk-profile")
    expect(host.locator("section")).to_have_attribute("dir", "rtl" if language == "ar" else "ltr")
    expect(host.get_by_text("<b>source.pdf</b>", exact=True)).to_be_visible()
    assert host.evaluate("node => node.scrollWidth <= node.clientWidth")
    page.once("dialog", lambda dialog: dialog.dismiss())
    host.get_by_role("button").click()
    assert not deleted
    page.once("dialog", lambda dialog: dialog.accept())
    host.get_by_role("button").click()
    expect(host.get_by_role("status")).not_to_be_empty()
    assert deleted == ["/api/v1/documents/doc"]

    page.evaluate("""() => {
        const host = document.querySelector("#offline-clerk-profile");
        accountMenu.userProfileProps.customPages.find(item => item.url === "draftwork-documents").unmount(host);
        accountMenu.userProfileProps.customPages.find(item => item.url === "draftwork-delete-account").mount(host);
    }""")
    expect(host.locator(".account-profile-danger")).to_be_visible()
    assert host.evaluate("node => node.scrollWidth <= node.clientWidth")
    confirmations = []

    def confirm(dialog):
        confirmations.append(dialog.message)
        dialog.accept()

    page.once("dialog", confirm)
    host.get_by_role("button").click()
    expect(host.get_by_role("status")).not_to_be_empty()
    assert deleted[-1] == "/api/v1/me"
    assert confirmations and confirmations[0].isascii() == (language == "en")
    page.close()


def test_public_documents_switch_to_arabic_at_mobile_width(site, browser):
    page = browser.new_page(viewport={"width": 390, "height": 760})
    api = AccountAPI(page, site)
    for path in ("terms", "privacy", "cookies"):
        page.goto(f"{site}/{path}.html")
        expect(page.locator('article[lang="en"]')).to_be_visible()
        page.locator("#langSwitch").click()
        expect(page.locator("html")).to_have_attribute("dir", "rtl")
        expect(page.locator('article[lang="ar"]')).to_be_visible()
        expect(page.locator('article[lang="en"]')).to_be_hidden()
        page.locator("#langSwitch").click()
    assert api.uploads == api.generations == 0


def test_redirects_keep_generation_anchor_and_reject_other_origins(site, browser):
    page = browser.new_page()
    AccountAPI(page, site, signed_in=True).state["legal_accepted"] = True
    page.goto(site + "/sign-in.html?redirect_url=%2F%23generateBtn")
    page.wait_for_url(site + "/#generateBtn")
    page.goto(site + "/sign-up.html?redirect_url=%2F%5Coutside.example%2F")
    page.wait_for_url(site + "/")


@pytest.mark.parametrize("width", [360, 1440])
def test_exam_preview_centers_papers_and_shows_one_definition_line(site, browser, width):
    page = browser.new_page(viewport={"width": width, "height": 800})
    AccountAPI(page, site)
    page.goto(site)
    page.evaluate("""async () => {
        const {renderExamOutput} = await import('/js/exam-view.js');
        renderExamOutput([{model_number: 1, questions: {
            definition: [{term: 'Energy', reference_answer: 'Capacity to do work'}],
            why: [{question: 'Why?', reference_answer: 'Because.'}]
        }}]);
    }""")
    expect(page.locator(".student-paper .preview-definition .preview-response-line")).to_have_count(1)
    expect(page.locator(".student-paper .preview-why .preview-response-line")).to_have_count(3)
    expect(page.locator(".answer-key-paper .preview-response-line")).to_have_count(0)
    expect(page.locator("#examUsageDashboard")).to_have_count(0)
    container = page.locator("#examOutput").bounding_box()
    for paper in page.locator(".exam-paper").all():
        box = paper.bounding_box()
        assert box["width"] <= container["width"]
        assert abs(box["x"] + box["width"] / 2 - container["x"] - container["width"] / 2) <= 1


@pytest.mark.parametrize("route,width", [("sign-in", 360), ("sign-up", 1440)])
def test_auth_widget_contrast_and_alignment(site, browser, route, width):
    page = browser.new_page(viewport={"width": width, "height": 800})
    AccountAPI(page, site)
    page.goto(f"{site}/{route}.html?redirect_url=%2F")
    page.wait_for_function("window.authOptions")
    assert page.evaluate("window.authOptions.appearance.variables.colorInput") == "#23272b"
    page.locator("#clerkAuth").evaluate("""root => {
      root.innerHTML = '<div class="cl-rootBox"><div class="cl-cardBox"><input type="email" class="cl-formFieldInput"><span class="cl-lastAuthenticationStrategyBadge">Last used</span></div></div>';
    }""")
    field = page.locator(".cl-formFieldInput")
    field.fill("example@example.test")
    expect(field).to_have_css("background-color", "rgb(35, 39, 43)")
    expect(field).to_have_css("color", "rgb(243, 244, 246)")
    badge = page.locator(".cl-lastAuthenticationStrategyBadge")
    expect(badge).to_have_css("background-color", "rgb(66, 48, 34)")
    expect(badge).to_have_css("color", "rgb(255, 224, 197)")
    box = page.locator(".cl-cardBox").bounding_box()
    assert abs(box["x"] + box["width"] / 2 - width / 2) <= 1


@pytest.mark.parametrize("admin", [False, True])
def test_auth_switch_and_clerk_completion_preserve_dashboard_destination(site, browser, admin):
    page = browser.new_page()
    api = AccountAPI(page, site)
    api.admin = admin
    destination = "/evaluation/reports.html?days=7"
    page.goto(site + "/sign-in.html?redirect_url=%2Fevaluation%2Freports.html%3Fdays%3D7")
    page.wait_for_function("window.authOptions")
    expect(page.get_by_role("link", name="Sign up", exact=True)).to_have_count(1)
    page.get_by_role("link", name="Sign up", exact=True).click()
    page.wait_for_function("window.authOptions")
    options = page.evaluate("window.authOptions")
    expect(page.get_by_role("link", name="Sign in", exact=True)).to_have_count(1)
    assert "redirect_url=%2Fevaluation%2Freports.html%3Fdays%3D7" in options["signInUrl"]
    api.signed_in = True
    page.context.add_cookies([{"name": "__session", "value": "offline", "url": site}])
    page.goto(site + options["forceRedirectUrl"])
    consent = page.locator("#legalConsent")
    expect(consent).to_be_visible()
    expect(consent.locator("button")).to_be_disabled()
    consent.locator("input").nth(0).check()
    expect(consent.locator("button")).to_be_disabled()
    assert not api.state["legal_accepted"]
    consent.locator("input").nth(1).check()
    expect(consent.locator("button")).to_be_enabled()
    consent.locator("input").nth(0).uncheck()
    expect(consent.locator("button")).to_be_disabled()
    consent.locator("input").nth(0).check()
    consent.locator("button").click()
    page.wait_for_url(site + (destination if admin else "/access-denied.html"))


def test_upload_can_reselect_same_file_during_copyright_dismissal(site, browser):
    page = browser.new_page()
    api = AccountAPI(page, site, signed_in=True)
    api.state["legal_accepted"] = True
    page.goto(site)
    picker = page.locator("#fileInput")
    picker.set_input_files({"name": "lesson.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-test"})
    dialog = page.get_by_role("dialog")
    expect(dialog).to_be_visible()
    expect(picker).to_have_value("")

    # Reselect as soon as the dismissal is handled, before any queued close event.
    dialog.evaluate("""element => {
        element.addEventListener("cancel", () => queueMicrotask(() => {
            const picker = document.getElementById("fileInput");
            const selection = new DataTransfer();
            selection.items.add(new File(["%PDF-test"], "lesson.pdf", {type: "application/pdf"}));
            picker.files = selection.files;
            picker.dispatchEvent(new Event("change", {bubbles: true}));
        }), {once: true});
    }""")
    page.keyboard.press("Escape")
    agree = dialog.get_by_role("button", name="I Agree")
    expect(agree).to_be_visible(timeout=5000)
    assert api.uploads == 0
    assert not api.state["copyright_confirmed"]
    agree.click()
    expect(page.locator("#sectionsTree .topic-check")).to_have_count(1)
    assert api.uploads == 1
    assert api.state["copyright_confirmed"]


@pytest.mark.parametrize("language,expected", [("en", "in 17 s."), ("ar", "بعد ١٧ ثانية")])
def test_upload_rate_limit_shows_localized_retry_time(site, browser, language, expected):
    page = browser.new_page()
    page.add_init_script(f"localStorage.setItem('ui_lang', '{language}')")
    api = AccountAPI(page, site, signed_in=True)
    api.state.update(legal_accepted=True, copyright_confirmed=True)
    page.route("**/api/v1/documents", lambda route: route.fulfill(
        status=429, headers={"Retry-After": "17"}, json={"detail": "rate_limited"},
    ))
    page.goto(site)
    page.locator("#fileInput").set_input_files({
        "name": "lesson.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-test",
    })
    expect(page.locator("#uploadMsg")).to_contain_text(expected)


def test_upload_and_exam_dialogs_only_dispatch_after_confirmation(site, browser):
    page = browser.new_page()
    api = AccountAPI(page, site)
    page.goto(site)
    pdf = {"name": "lesson.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-test"}
    page.locator("#fileInput").set_input_files(pdf)
    page.wait_for_url("**/sign-in.html?redirect_url=%2F%23uploadZone")
    assert api.uploads == 0
    page.wait_for_function("window.authOptions")
    completion = page.evaluate("window.authOptions.forceRedirectUrl")
    api.signed_in = True
    api.state["legal_accepted"] = True
    page.goto(site + completion)
    page.wait_for_url(site + "/#uploadZone")
    page.locator("#fileInput").set_input_files(pdf)
    dialog = page.get_by_role("dialog")
    expect(dialog).to_be_visible()
    page.keyboard.press("Escape")
    expect(dialog).to_have_count(0)
    assert api.uploads == 0
    page.locator("#fileInput").set_input_files(pdf)
    dialog.get_by_role("button", name="I Agree").click()
    page.locator("#sectionsTree .topic-check").check()
    assert api.uploads == 1
    generate = page.locator("#generateBtn")
    generate.click()
    expect(dialog.get_by_role("checkbox")).not_to_be_checked()
    page.keyboard.press("Escape")
    expect(generate).to_be_enabled()
    assert api.generations == 0
    generate.click()
    dialog.get_by_role("button", name="I Understand").click()
    expect(generate).to_be_enabled()
    assert api.generations == 1
    generate.click()
    dialog.get_by_role("checkbox").check()
    dialog.get_by_role("button", name="I Understand").click()
    expect(generate).to_be_enabled()
    assert api.generations == 2
    generate.click()
    expect(generate).to_be_enabled()
    assert api.generations == 3
    expect(dialog).to_have_count(0)
    page.reload()
    expect(page.locator("#sectionsTree .topic-check")).to_have_count(0)
    page.locator("#fileInput").set_input_files(pdf)
    expect(page.locator("#sectionsTree .topic-check")).to_have_count(1)
    assert api.uploads == 2
    assert api.state["copyright_confirmed"]
    expect(dialog).to_have_count(0)


@pytest.mark.parametrize(("language", "direction"), [("en", "ltr"), ("ar", "rtl")])
def test_recursive_picker_numbering_and_retrieval_selection(site, browser, language, direction):
    page = browser.new_page()
    page.add_init_script(f"localStorage.setItem('ui_lang', '{language}')")
    api = AccountAPI(page, site, signed_in=True)
    api.state.update(legal_accepted=True, copyright_confirmed=True, ai_disclaimer_suppressed=True)

    def topic(title, ids, *children):
        return {"title": title, "child_ids": ids, "children": list(children)}

    topics = [
        topic("Markets", ["root"], topic("Supply", ["supply"], topic("Curves", ["curve", "curve-2"])),
              topic("Demand", ["demand"], topic("Elasticity", ["elasticity"]))),
        topic("Trade", ["trade"]),
    ]
    page.route("**/api/v1/documents/doc", lambda route: route.fulfill(json={
        "status": "ready", "structure": {"hierarchy_version": 3, "topics": topics},
    }))
    page.goto(site)
    page.locator("#fileInput").set_input_files({
        "name": "lesson.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-test",
    })
    tree = page.locator("#sectionsTree")
    visible = tree.locator(".topic-number:visible")
    expect(page.locator("html")).to_have_attribute("dir", direction)
    expect(visible).to_have_text(["1.", "2."])
    markets = tree.get_by_role("button", name="Markets")
    markets.click()
    expect(visible).to_have_text(["1.", "1.1", "1.2", "2."])
    tree.get_by_role("button", name="Supply").click()
    tree.get_by_role("button", name="Demand").click()
    expect(visible).to_have_text(["1.", "1.1", "a.", "1.2", "a.", "2."])
    rows = tree.locator(".section-row")
    boxes = [rows.nth(index).bounding_box() for index in range(3)]
    edges = [box["x"] if direction == "ltr" else -(box["x"] + box["width"]) for box in boxes]
    assert edges[0] < edges[1] < edges[2]
    tree.get_by_role("checkbox", name="Curves").check()
    parent = tree.get_by_role("checkbox", name="Markets")
    assert parent.evaluate("(box) => box.indeterminate")
    page.locator("#collapseTopicsBtn").click()
    expect(visible).to_have_text(["1.", "2."])
    assert parent.evaluate("(box) => box.indeterminate")
    page.locator("#expandTopicsBtn").click()
    expect(tree.get_by_role("checkbox", name="Curves")).to_be_checked()
    parent.check()
    expect(tree.get_by_role("checkbox", name="Elasticity")).to_be_checked()
    page.locator("#selectAllBtn").click()
    with page.expect_request("**/api/v1/documents/doc/exam-jobs") as request:
        page.locator("#generateBtn").click()
    assert request.value.post_data_json["child_ids"] == [
        "root", "supply", "curve", "curve-2", "demand", "elasticity", "trade",
    ]
    page.close()


# Records in sessionStorage whether the consent gate was ever revealed. Runs
# before any page script and survives same-origin navigation, so a test can prove
# an already-accepted user never saw the form even while being redirected.
GATE_VISIBILITY_PROBE = """
document.addEventListener("DOMContentLoaded", () => {
  const gate = document.getElementById("legalGate");
  if (!gate) return;
  const mark = () => {
    if (!gate.hidden) sessionStorage.setItem("dw_consent_gate_shown", "1");
  };
  new MutationObserver(mark).observe(gate, { attributes: true, attributeFilter: ["hidden"] });
  mark();
});
"""


def consent_gate_was_painted(page):
    return page.evaluate("sessionStorage.getItem('dw_consent_gate_shown')") == "1"


def main_frame_navigations(page):
    visited = []
    page.on("framenavigated", lambda frame: visited.append(frame.url) if frame is page.main_frame else None)
    return visited


def test_sign_up_page_sends_returning_sign_in_to_the_destination(site, browser):
    page = browser.new_page()
    AccountAPI(page, site)
    page.goto(site + "/sign-up.html?redirect_url=%2Fevaluation%2F")
    page.wait_for_function("window.authOptions")
    assert page.evaluate("window.authOptions.signInForceRedirectUrl") == "/evaluation/"
    assert "/legal-accept.html" in page.evaluate("window.authOptions.forceRedirectUrl")


def test_accepted_returning_user_skips_consent_page(site, browser):
    page = browser.new_page()
    page.add_init_script(GATE_VISIBILITY_PROBE)
    api = AccountAPI(page, site, signed_in=True)
    api.state["legal_accepted"] = True
    visited = main_frame_navigations(page)
    page.goto(site + "/sign-in.html?redirect_url=%2F%23generateBtn")
    page.wait_for_url(site + "/#generateBtn")
    assert not any("/legal-accept.html" in url for url in visited)
    assert not consent_gate_was_painted(page)
    expect(page.locator("#legalConsent")).to_have_count(0)


def test_accepted_returning_user_skips_consent_page_for_dashboard(site, browser):
    page = browser.new_page()
    page.add_init_script(GATE_VISIBILITY_PROBE)
    api = AccountAPI(page, site, signed_in=True)
    api.admin = True
    api.state["legal_accepted"] = True
    visited = main_frame_navigations(page)
    page.goto(site + "/sign-in.html?redirect_url=%2Fevaluation%2Freports.html%3Fdays%3D7")
    page.wait_for_url(site + "/evaluation/reports.html?days=7")
    assert not any("/legal-accept.html" in url for url in visited)
    assert not consent_gate_was_painted(page)


def test_accepted_direct_visit_redirects_without_painting_the_form(site, browser):
    page = browser.new_page()
    page.add_init_script(GATE_VISIBILITY_PROBE)
    api = AccountAPI(page, site, signed_in=True)
    api.state["legal_accepted"] = True
    page.goto(site + "/legal-accept.html?redirect_url=%2F%23generateBtn")
    page.wait_for_url(site + "/#generateBtn")
    assert not consent_gate_was_painted(page)


def test_consent_form_stays_hidden_until_status_is_confirmed(site, browser):
    page = browser.new_page()
    api = AccountAPI(page, site, signed_in=True)
    held = []

    def hold(route):
        held.append(route)

    page.route("**/api/v1/me/confirmations", hold)
    page.goto(site + "/legal-accept.html?redirect_url=%2F%23generateBtn")
    expect(page.locator("#legalGate")).to_be_hidden()
    expect(page.locator("#legalStatus")).to_be_visible()
    deadline = time.monotonic() + 10
    while not held and time.monotonic() < deadline:
        page.wait_for_timeout(25)
    assert held, "the confirmation request never started"
    assert not api.state["legal_accepted"]
    held[0].fulfill(json=api.state)
    expect(page.locator("#legalGate")).to_be_visible()
    expect(page.locator("#legalConsent")).to_be_visible()
    expect(page.locator("#legalStatus")).to_have_text("")


def test_unaccepted_user_accepts_then_reaches_the_destination(site, browser):
    page = browser.new_page()
    api = AccountAPI(page, site, signed_in=True)
    page.goto(site + "/legal-accept.html?redirect_url=%2F%23generateBtn")
    consent = page.locator("#legalConsent")
    expect(consent).to_be_visible()
    assert not api.state["legal_accepted"]
    consent.locator("input").nth(0).check()
    consent.locator("input").nth(1).check()
    consent.locator("button").click()
    page.wait_for_url(site + "/#generateBtn")
    assert api.state["legal_accepted"]


def test_unaccepted_returning_user_is_gated_before_upload(site, browser):
    page = browser.new_page()
    api = AccountAPI(page, site, signed_in=True)
    page.goto(site)
    page.locator("#fileInput").set_input_files(
        {"name": "lesson.pdf", "mimeType": "application/pdf", "buffer": b"%PDF-test"}
    )
    page.wait_for_url(f"{site}/legal-accept.html?redirect_url=%2F%23uploadZone")
    expect(page.locator("#legalConsent")).to_be_visible()
    assert api.uploads == 0


def test_signed_out_visitor_is_asked_to_sign_in_without_the_consent_form(site, browser):
    page = browser.new_page()
    AccountAPI(page, site)
    page.goto(site + "/legal-accept.html?redirect_url=%2F%23generateBtn")
    sign_in = page.locator("#legalSignIn")
    expect(sign_in).to_be_visible()
    expect(sign_in).to_have_attribute("href", "/sign-in.html?redirect_url=%2F%23generateBtn")
    expect(page.locator("#legalStatus")).to_have_text("Sign in to continue.")
    expect(page.locator("#legalGate")).to_be_hidden()


def test_consent_page_is_localized_in_arabic(site, browser):
    page = browser.new_page(viewport={"width": 390, "height": 760})
    api = AccountAPI(page, site, signed_in=True)
    page.goto(site + "/legal-accept.html?redirect_url=%2F%23generateBtn")
    page.locator("#langSwitch").click()
    expect(page.locator("html")).to_have_attribute("dir", "rtl")
    expect(page.locator("html")).to_have_attribute("lang", "ar")
    expect(page.locator("#legalGate h1")).to_have_text("مراجعة مستندات DraftWork القانونية")
    consent = page.locator("#legalConsent")
    expect(consent).to_be_visible()
    consent.locator("input").nth(0).check()
    consent.locator("input").nth(1).check()
    consent.locator("button").click()
    page.wait_for_url(site + "/#generateBtn")
    assert api.state["legal_accepted"]
