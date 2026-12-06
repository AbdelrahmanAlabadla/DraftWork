from urllib.parse import quote, urlencode, urlsplit

import pytest
from playwright.sync_api import expect

from tests.test_legal_browser import browser, site


@pytest.fixture
def dashboard(site, browser):
    page = browser.new_page()
    responses = {}

    def route_request(route):
        url = urlsplit(route.request.url)
        if url.netloc != urlsplit(site).netloc:
            return route.abort()
        if url.path == "/api/v1/auth/config":
            return route.fulfill(json={"enabled": False})
        if url.path.startswith("/api/"):
            status, data = responses.get(url.path, (404, {"detail": "Unavailable"}))
            return route.fulfill(status=status, json=data)
        return route.continue_()

    page.route("**/*", route_request)
    yield page, site, responses
    page.close()


def test_benchmark_form_constrains_options_and_limits(dashboard):
    page, origin, responses = dashboard
    marker = 'ordinary" data-audit-node="option'
    path = "/api/v1/evaluation/benchmarks/options"
    responses[path] = (200, {
        "documents": [], "difficulties": ["hard", marker, "mix", "hard"],
        "limits": {"max_models": 2, "max_repeats": marker},
    })
    responses["/api/v1/evaluation/benchmarks"] = (200, {"items": []})
    page.goto(origin + "/evaluation/benchmarks.html")
    difficulty = page.locator("#benchDifficulty")
    expect(difficulty.locator("option")).to_have_text(["Hard", "Mix"])
    expect(difficulty).to_have_value("mix")
    expect(page.locator("#benchModels option")).to_have_count(2)
    expect(page.locator("#benchRepeats")).to_have_attribute("max", "10")
    expect(page.locator("[data-audit-node]")).to_have_count(0)

    responses[path][1]["limits"]["max_repeats"] = 3
    page.reload()
    expect(page.locator("#benchRepeats")).to_have_attribute("max", "3")
    difficulty.select_option("hard")
    expect(difficulty).to_have_value("hard")
    page.locator("#benchRepeats").fill("9")
    page.locator("#benchRepeats").press("Tab")
    expect(page.locator("#benchRepeats")).to_have_value("3")


def test_benchmark_detail_polls_with_explicit_advance_post(dashboard):
    page, origin, responses = dashboard
    base = "/api/v1/evaluation/benchmarks"
    responses[f"{base}/options"] = (200, {"documents": []})
    responses[f"{base}/sample"] = (200, {"benchmark_id": "sample", "status": "running"})
    responses[f"{base}/sample/advance"] = (200, {"benchmark_id": "sample", "status": "completed"})
    with page.expect_request(lambda request: request.url.endswith("/sample/advance")) as advance:
        with page.expect_request(lambda request: request.url.endswith("/benchmarks/sample")) as detail:
            page.goto(origin + "/evaluation/benchmarks.html?benchmark_id=sample")
        assert detail.value.method == "GET"
    assert advance.value.method == "POST"
    expect(page.locator("#pageBody")).to_contain_text("completed", ignore_case=True)


@pytest.mark.parametrize("label", ["Audit & report", "نتائج الاختبار"])
def test_saved_labels_report_errors_and_chart_formats_remain_text(dashboard, label):
    page, origin, responses = dashboard
    marker = f'<b data-audit-node="label">{label}</b>'
    responses["/api/v1/evaluation/benchmarks/options"] = (200, {"documents": []})
    responses["/api/v1/evaluation/benchmarks/compare"] = (200, {
        "base": {"label": marker},
        "comparisons": [{
            "label": marker, "comparable": False, "differences": [marker],
            "metrics": [{"section": "quality", "metric": "final_valid", "label": marker,
                         "base": 1, "other": 2, "delta": 1}],
        }],
    })
    page.goto(origin + "/evaluation/benchmarks.html?compare=a,b")
    expect(page.locator("th").nth(1)).to_have_text(marker)
    expect(page.locator("td .muted")).to_have_text(marker)
    expect(page.locator(".notice strong")).to_contain_text(marker)
    expect(page.locator("[data-audit-node]")).to_have_count(0)

    responses["/api/v1/evaluation/exams/" + quote(marker, safe="")] = (404, {"detail": marker})
    page.goto(origin + "/evaluation/reports.html?" + urlencode({"exam_id": marker}))
    expect(page.locator(".state.error")).to_contain_text(marker)
    expect(page.locator("[data-audit-node]")).to_have_count(0)

    page.evaluate("""async marker => {
        const { COLORS, lineChart, groupedBars, stackedBar } = await import('/js/evaluation/charts.js');
        const { table, markup, notice, badge } = await import('/js/evaluation/components.js');
        const fixture = document.createElement('div');
        fixture.id = 'dashboard-audit';
        const attribute = 'invalid" data-audit-node="attribute';
        const series = [{ name: marker, values: [2], color: attribute }];
        fixture.innerHTML =
            table([marker], [[marker], [markup`<strong>${marker}</strong>`]], { minWidth: attribute }) +
            notice(marker, attribute) + badge(marker, attribute) +
            lineChart({ labels:[marker], series, height:attribute, yFormat:() => marker }) +
            groupedBars({ groups:[{label:marker}], series:[{...series[0], color:COLORS.success}], yFormat:() => marker }) +
            stackedBar([{ label:marker, value:2, color:attribute }]);
        document.body.append(fixture);
    }""", marker)
    fixture = page.locator("#dashboard-audit")
    expect(fixture.locator("td").first).to_have_text(marker)
    expect(fixture.locator("td strong")).to_have_text(marker)
    expect(fixture.locator("svg")).to_have_count(2)
    expect(fixture.locator("svg").first.locator(".axis-label").first).to_have_text(marker)
    expect(fixture.locator(".series-line")).to_have_attribute("stroke", "#f36e15")
    expect(fixture.locator("rect.bar")).to_have_attribute("fill", "#4fae75")
    expect(fixture.locator("[data-audit-node]")).to_have_count(0)


@pytest.mark.parametrize(("locale", "direction"), [("en", "ltr"), ("ar", "rtl")])
def test_saved_exam_preview_preserves_direction_and_markdown_table(dashboard, locale, direction):
    page, origin, responses = dashboard
    page.add_init_script(f"localStorage.setItem('ui_lang', '{locale}')")
    marker = '<b data-audit-node="exam">Audit</b>'
    responses["/api/v1/exams/exam_audit"] = (200, {
        "status": "complete",
        "metadata": {"exam_title": marker},
        "exams": [{
            "model_number": 1, "document_language": locale,
            "questions": {"definition": [{
                "term": f"Sample\n\n| A | B |\n|---|---|\n| {marker} | 2 |",
                "reference_answer": marker,
            }]},
        }],
    })
    page.goto(origin + "/index.html?exam=exam_audit")
    preview = page.locator("#examContent")
    expect(page.locator("html")).to_have_attribute("dir", direction)
    expect(preview.locator("table td").first).to_have_text(marker)
    expect(preview).to_contain_text(marker)
    expect(preview.locator("[data-audit-node]")).to_have_count(0)
