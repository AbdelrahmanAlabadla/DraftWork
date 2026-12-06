import { ApiError, apiGet } from "./api.js";
import {
  authState,
  errorState,
  emptyState,
  kpi,
  loadingState,
  markup,
  mountHeader,
  panel,
  section,
  setFreshness,
  table,
} from "./components.js";
import { COLORS, lineChart } from "./charts.js";
import {
  dateDay,
  dateShort,
  escapeHtml,
  money,
  num,
  pct,
} from "./utils.js";

const state = {
  days: 30,
  includeBenchmarks: false,
  data: null,
  loading: false,
  error: null,
};

function toneForRate(rate, good = 0.9, warn = 0.75) {
  if (rate === null || rate === undefined) return "";
  return rate >= good ? "ok" : rate >= warn ? "" : rate >= 0.5 ? "warn" : "bad";
}

function rateValue(rate) {
  return rate === null || rate === undefined ? "—" : pct(rate);
}

function renderKpis(data) {
  const { quality, jobs } = data;
  const requests = { historical_without_job: data.runs.generation_runs - data.runs.job_linked_runs };
  const evaluated = { estimated_cost_usd: data.coverage?.evaluated_cost_usd };
  const costPerFinal = quality.cost_per_finalized_question_usd;
  return `<div class="grid grid-4">
${kpi({
        label: "Generation runs",
        value: num(data.runs?.generation_runs),
        detail: `${num(requests.historical_without_job)} historical records without a job link`,
        hint: "Completed generation requests that produced an evaluation record. Older records were written before job tracking existed, so this is not the same as the number of tracked jobs.",
      })}
${kpi({
        label: "Job success rate",
        value: rateValue(jobs.success_rate),
        detail: `${num(jobs.completed)} of ${num(jobs.finished)} tracked jobs · ${num(jobs.failed)} failed · ${num(jobs.cancelled)} cancelled`,
        tone: toneForRate(jobs.success_rate, 0.9, 0.7),
        hint: "Completed tracked generation jobs divided by finished tracked jobs. Only newer requests have job records; older evaluation records are not part of this denominator.",
      })}
${kpi({
        label: "Final acceptance rate",
        value: rateValue(quality.final_acceptance_rate),
        detail: `${num(quality.final_valid)} / ${num(quality.requested)} requested questions`,
        tone: toneForRate(quality.final_acceptance_rate, 0.95, 0.85),
        hint: "Questions that reached the authoritative finalized state divided by all requested question slots in the evaluation records.",
      })}
${kpi({
        label: "Cost per finalized question",
        value: money(costPerFinal),
        detail: evaluated.estimated_cost_usd === null || evaluated.estimated_cost_usd === undefined
          ? "No attributable cost telemetry"
          : `${money(evaluated.estimated_cost_usd)} over ${num(data.coverage?.final_valid_with_calls)} finalized questions`,
        hint: "Estimated provider cost attributable to evaluated runs, divided by questions those runs finalized. Legacy requests without a job link are excluded. This is an estimate from configured token prices, not billed cost.",
      })}
  </div>`;
}

function funnel(data) {
  const pipeline = data.pipeline || {};
  const stages = pipeline.question_stages || [];
  const requested = stages[0]?.value || 0;
  const max = Math.max(...stages.map((stage) => Number(stage.value || 0)), 1);
  return stages.map((stage) => {
    const value = Number(stage.value || 0);
    const share = requested ? value / requested : null;
    return `
      <div class="funnel-step">
        <span class="funnel-step-label">${escapeHtml(stage.label)}</span>
        <span class="bar-track"><span class="bar-fill" style="width:${Math.max(0, (value / max) * 100)}%"></span></span>
        <span class="funnel-step-count">${num(value)}</span>
        <span class="funnel-step-share">${share === null ? "" : pct(share, 0)}</span>
      </div>`;
  }).join("");
}

function renderPipeline(data) {
  return panel({ title: "Question funnel", subtitle: "Shares use requested questions. Recovery is a separate branch.",
    body: `<div class="funnel">${funnel(data)}</div>` });
}

function chartCard({ title, description, series, labels, yFormat, yMax = null, valueFormat, tooltipLabels = null }) {
  const hasData = series.some((item) => (item.values || []).some(
    (value) => value !== null && value !== undefined,
  ));
  return `
    <div class="card chart-card">
      <div class="chart-head"><div><h4>${escapeHtml(title)}</h4><span>${escapeHtml(description)}</span></div></div>
      ${hasData
        ? lineChart({ labels, series, yFormat, yMax, valueFormat, tooltipLabels })
        : `<div class="bars-empty">No recorded data in this period</div>`}
    </div>`;
}

function renderTrends(data) {
  const trends = data.trends || [];
  if (!trends.length) {
    return `<div class="card panel">${emptyState("No trend data in this period.")}</div>`;
  }
  const labels = trends.map((point) => dateShort(point.day));
  const tooltipLabels = trends.map((point) => dateDay(point.day));
  const values = (key) => trends.map((point) => point[key]);
  const charts = [
    chartCard({
      title: "Question acceptance",
      description: "Share of questions accepted on the first validation versus after repair.",
      labels,
      tooltipLabels,
      series: [
        { name: "First-pass acceptance", values: values("first_pass_rate"), color: COLORS.info, sampleCounts: values("runs"), sampleLabel: "runs" },
        { name: "Final acceptance", values: values("final_acceptance_rate"), color: COLORS.success, sampleCounts: values("runs"), sampleLabel: "runs" },
      ],
      yFormat: (value) => pct(value, 0),
      yMax: 1,
      valueFormat: pct,
    }),
    chartCard({
      title: "Average estimated cost per run",
      description: "Per evaluated run with provider telemetry; not total daily spend.",
      labels,
      tooltipLabels,
      series: [
        { name: "Cost per run", values: values("avg_cost_per_run"), color: COLORS.accent, sampleCounts: values("runs_with_telemetry"), sampleLabel: "runs with telemetry" },
      ],
      yFormat: (value) => `$${value.toFixed(2)}`,
      valueFormat: money,
    }),
  ];
  return `<div class="split">${charts.join("")}</div>`;
}

function renderRecent(data) {
  return table(["Exam", "Generated", "Finalized", "Status"], (data.recent_runs || []).map(run => [
    markup`<a href="reports.html?exam_id=${encodeURIComponent(run.exam_id)}">${run.exam_id}</a>`,
    dateShort(run.created_at), `${num(run.final_valid)}/${num(run.requested)}`, run.status,
  ]), { empty: "No generation runs in this period." });
}

function render() {
  const host = document.getElementById("pageBody");
  if (!host) return;
  const { data, loading, error } = state;
  if (loading && !data) {
    host.innerHTML = loadingState();
    return;
  }
  if (error) {
    host.innerHTML = error instanceof ApiError && error.isAuth
      ? authState()
      : errorState(error.message || "Unknown error");
    return;
  }
  if (!data) {
    host.innerHTML = loadingState();
    return;
  }
  host.innerHTML = `
    ${renderKpis(data)}
    ${section("Pipeline overview", "Question flow from request to finalized output", renderPipeline(data))}
    ${section("Performance trends", "Daily averages and rates; gaps are shown rather than connected", renderTrends(data))}
    ${section("Recent runs", "", renderRecent(data), `<a class="btn ghost" href="reports.html">All reports →</a>`)}`;
  setFreshness({
    latestRunAt: data.runs?.latest_run_at,
    fetchedAt: data.generated_at,
  });
}

let revision = 0;
async function load() {
  const current = ++revision;
  state.loading = true;
  state.error = null;
  if (!state.data) render();
  else setFreshness({ loading: true });
  try {
    const data = await apiGet("/overview", {
      projection: "dashboard",
      days: state.days,
      include_benchmarks: state.includeBenchmarks ? "true" : "false",
    });
    if (current === revision) state.data = data;
  } catch (error) {
    if (current === revision) state.error = error;
  } finally {
    if (current === revision) { state.loading = false; render(); }
  }
}

function bindControls() {
  const windowSelect = document.getElementById("windowSelect");
  const benchmarkToggle = document.getElementById("includeBenchmarks");
  if (windowSelect) {
    windowSelect.value = String(state.days);
    windowSelect.addEventListener("change", () => {
      state.days = Number(windowSelect.value);
      load();
    });
  }
  if (benchmarkToggle) {
    benchmarkToggle.addEventListener("change", () => {
      state.includeBenchmarks = benchmarkToggle.checked;
      load();
    });
  }
}

mountHeader("overview", { onRefresh: () => load() });
bindControls();
load();
