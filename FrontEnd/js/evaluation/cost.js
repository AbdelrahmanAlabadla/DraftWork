import { ApiError, apiGet } from "./api.js";
import { authState, coverageNote, errorState, loadingState, markup, mountHeader,
  notice, panel, section, setFreshness, stat, table } from "./components.js";
import { compact, duration, escapeHtml, money, num, pct } from "./utils.js";

function averageCard(items, denominatorLabel) {
  return `
    <div class="metric-groups">
      ${items.map((item) => stat({
        label: item.label,
        value: item.value,
        detail: item.detail || "",
        hint: item.hint || "",
      })).join("")}
    </div>
    <div class="detail-note">${escapeHtml(denominatorLabel)}</div>`;
}

function renderAverages(data) {
  const llm = data.llm || {};
  const perRun = llm.averages_per_generation_run || {};
  const perExam = llm.averages_per_model_exam || {};
  const coverage = data.coverage || {};
  const runItems = [
    { label: "Estimated cost", value: money(perRun.cost_usd), hint: "Attributable estimated provider cost per evaluated generation run." },
    { label: "LLM requests", value: num(perRun.calls, 1) },
    { label: "Successful", value: num(perRun.successful_calls, 2) },
    { label: "Failed", value: num(perRun.failed_calls, 2) },
    { label: "Retries", value: num(perRun.retries, 2) },
    { label: "Input tokens", value: compact(perRun.input_tokens) },
    { label: "Output tokens", value: compact(perRun.output_tokens) },
    { label: "Reasoning tokens", value: compact(perRun.reasoning_tokens) },
    { label: "Cached tokens", value: compact(perRun.cached_tokens) },
  ];
  const examItems = [
    { label: "Estimated cost", value: money(perExam.cost_usd), hint: "Run-level attributable cost allocated equally across the model exams produced by those runs." },
    { label: "LLM requests", value: num(perExam.calls, 1) },
    { label: "Successful", value: num(perExam.successful_calls, 2) },
    { label: "Failed", value: num(perExam.failed_calls, 2) },
    { label: "Retries", value: num(perExam.retries, 2) },
    { label: "Input tokens", value: compact(perExam.input_tokens) },
    { label: "Output tokens", value: compact(perExam.output_tokens) },
    { label: "Reasoning tokens", value: compact(perExam.reasoning_tokens) },
    { label: "Cached tokens", value: compact(perExam.cached_tokens) },
  ];
  return `
    <div class="averages-grid">
      ${panel({
        title: "Per generation run",
        subtitle: "Only runs with job-linked provider telemetry",
        body: averageCard(
          runItems,
          `Denominator: ${num(perRun.denominator)} evaluated run(s) with recorded provider requests.`,
        ),
      })}
      ${panel({
        title: "Per model exam",
        subtitle: "Allocated equally across model versions",
        body: averageCard(
          examItems,
          `Denominator: ${num(perExam.denominator)} model exam(s) produced by those runs.`,
        ),
      })}
    </div>
    ${notice(
      `Provider telemetry covers ${num(coverage.runs_with_telemetry)} of
       ${num(coverage.evaluation_records)} evaluation records. Legacy requests without a job link
       are excluded from these averages and are shown separately below.`,
    )}`;
}

function renderAttribution(data) {
  const llm = data.llm || {};
  const scopes = llm.scopes || {};
  const jobs = data.jobs || {};
  const scopeCard = (title, scope, description) => panel({
    title,
    subtitle: description,
    body: `<div class="grid grid-2">
      ${stat({ label: "Estimated cost", value: money(scope?.estimated_cost_usd) })}
      ${stat({ label: "Requests", value: num(scope?.calls) })}
      ${stat({ label: "Input tokens", value: compact(scope?.input_tokens) })}
      ${stat({ label: "Output tokens", value: compact(scope?.output_tokens) })}
    </div>`,
  });
  return `
    <div class="split">
      ${scopeCard("Attributed to evaluated runs", scopes.evaluated, "Used for per-run averages")}
      ${scopeCard("Other generation jobs", scopes.other_generation, "Failed or cancelled jobs that still spent tokens")}
    </div>
    <div class="split mt12">
      ${scopeCard("Unattributed legacy requests", scopes.unattributed, "Recorded before job attribution; cannot be assigned to a run")}
      ${scopeCard("Other application requests", scopes.other_jobs, "Document-ingestion or title requests outside exam generation")}
    </div>
    <div class="totals-strip mt12">
      ${stat({ label: "All recorded cost", value: money(llm.estimated_cost_usd), detail: "sum of all four scopes" })}
      ${stat({ label: "All recorded requests", value: num(llm.calls) })}
      ${stat({ label: "All input tokens", value: compact(llm.input_tokens) })}
      ${stat({ label: "All output tokens", value: compact(llm.output_tokens) })}
      ${stat({ label: "All cached tokens", value: compact(llm.cached_tokens) })}
      ${stat({ label: "Cost per finalized question", value: money(data.cost_per_finalized_question_usd) })}
    </div>
    <div class="mt12">
      ${panel({
        title: "Reliability and duration",
        subtitle: "Recorded worker and provider behaviour",
        body: `<div class="grid grid-4">
          ${stat({ label: "Failed requests", value: num(llm.failed) })}
          ${stat({ label: "Provider failure rate", value: llm.failure_rate === null ? "—" : pct(llm.failure_rate) })}
          ${stat({ label: "Retries", value: num(llm.retries) })}
          ${stat({ label: "Avg call latency", value: duration(llm.latency?.avg_ms) })}
          ${stat({ label: "P95 call latency", value: duration(llm.latency?.p95_ms) })}
          ${stat({ label: "Average job duration", value: duration(jobs.duration?.avg_ms) })}
          ${stat({ label: "P95 job duration", value: duration(jobs.duration?.p95_ms) })}
          ${stat({ label: "Average ingestion duration", value: duration(data.ingestion.avg_ms),
            detail: `${num(data.ingestion.samples)} timed jobs` })}
        </div>`,
      })}
    </div>`;
}

function llmGroupTable(groups, keyLabel) {
  const rows = (groups || []).map((group) => [
    markup`<span class="mono">${group.key ?? group.stage ?? ""}</span>`,
    num(group.calls),
    num(group.failed),
    group.failure_rate === null ? "—" : pct(group.failure_rate),
    num(group.retries),
    `${compact(group.input_tokens)} / ${compact(group.output_tokens)} / ${compact(group.reasoning_tokens)} / ${compact(group.cached_tokens)}`,
    money(group.estimated_cost_usd),
    duration(group.latency?.avg_ms),
    duration(group.latency?.p95_ms),
  ]);
  return table(
    [keyLabel, "Calls", "Failed", "Failure rate", "Retries", "In / out / reasoning / cached", "Est. cost", "Avg latency", "P95"],
    rows,
    { empty: "No provider telemetry in this period.", minWidth: "900px" },
  );
}


const body = document.getElementById("pageBody");
const period = document.getElementById("windowSelect");
const benchmarks = document.getElementById("includeBenchmarks");
let revision = 0;
async function load() {
  const current = ++revision;
  body.innerHTML = loadingState();
  setFreshness({ loading: true });
  try {
    const data = await apiGet("/cost", { days: period.value, include_benchmarks: benchmarks.checked });
    if (current !== revision) return;
    body.innerHTML = `${section("Recorded cost", "Provider estimates exclude unrecorded charges and infrastructure.", renderAttribution(data))}
      ${section("Average usage", "Evaluated runs and model exams with provider calls", renderAverages(data))}
      ${panel({ title: "By pipeline stage", body: llmGroupTable(data.provider.by_stage, "Stage") })}
      <div class="mt12">${panel({ title: "By provider and model", body: llmGroupTable(data.provider.by_provider_model, "Provider / model") })}</div>`;
    setFreshness({ latestRunAt: data.runs.latest_run_at, fetchedAt: data.generated_at });
  } catch (error) {
    if (current !== revision) return;
    body.innerHTML = error instanceof ApiError && error.isAuth ? authState() : errorState(error.message);
    setFreshness();
  }
}
mountHeader("cost", { onRefresh: load });
period.addEventListener("change", load);
benchmarks.addEventListener("change", load);
load();
