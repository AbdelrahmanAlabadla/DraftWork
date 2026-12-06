import { ApiError, apiGet } from "./api.js";
import {
  authState,
  bars,
  emptyState,
  errorState,
  loadingState,
  kpi,
  markup,
  mountHeader,
  notice,
  panel,
  section,
  setFreshness,
  stat,
  table,
} from "./components.js";
import { COLORS, stackedBar } from "./charts.js";
import {
  escapeHtml,
  labelize,
  num,
  pct,
} from "./utils.js";

const state = { days: 30, includeBenchmarks: false, data: null, loading: false, error: null };

function rateTone(rate, good = 0.9, warn = 0.75) {
  if (rate === null || rate === undefined) return "";
  return rate >= good ? "ok" : rate >= warn ? "" : rate >= 0.5 ? "warn" : "bad";
}

function coverageLineFor(data) {
  const coverage = data.coverage || {};
  return `${num(coverage.runs)} run(s) · ${num(coverage.job_linked_runs)} linked to a job · `
    + `${num(coverage.recovery_runs)} with recovery telemetry · `
    + `${num(coverage.duplicate_runs)} with duplicate telemetry · ${num(coverage.cache_runs)} with cache telemetry`;
}

function entries(map) {
  return Object.entries(map || {})
    .sort((a, b) => Number(b[1]) - Number(a[1]))
    .map(([label, value]) => ({ label: labelize(label), value }));
}

function sortedTypes(data) {
  return Object.entries(data.question_types || {}).sort(
    (a, b) => Number(b[1].requested_questions || 0) - Number(a[1].requested_questions || 0),
  );
}

function topReasons(bucket, limit = 2) {
  return Object.entries(bucket.validation_failure_reasons || {})
    .sort((a, b) => Number(b[1]) - Number(a[1]))
    .slice(0, limit)
    .map(([reason, count]) => `${labelize(reason)} (${num(count)})`)
    .join(" · ");
}

function qtypeRows(data) {
  return sortedTypes(data).map(([qtype, bucket]) => {
    const rates = bucket.rates || {};
    return [
      markup`<span class="strong">${labelize(qtype)}</span>`,
      num(bucket.requested_questions),
      num(bucket.generated_first),
      num(bucket.final_valid),
      rates.first_validation_pass_rate === null ? "—" : pct(rates.first_validation_pass_rate),
      rates.validation_coverage_rate === null ? "—" : pct(rates.validation_coverage_rate),
      rates.final_success_rate === null ? "—" : pct(rates.final_success_rate),
      rates.repair_success_rate === null ? "—" : pct(rates.repair_success_rate),
      topReasons(bucket) || "—",
    ];
  });
}

function strategyRows(strategies, outcomes) {
  return Object.entries(strategies || {})
    .sort((a, b) => Number(b[1]) - Number(a[1]))
    .map(([strategy, count]) => {
      const byOutcome = outcomes?.[strategy] || {};
      const accepted = Number(byOutcome.accepted || 0);
      const unsuccessful = Object.entries(byOutcome)
        .filter(([outcome]) => outcome !== "accepted")
        .reduce((total, [, value]) => total + Number(value || 0), 0);
      const rate = count ? accepted / count : null;
      return [
        markup`<span class="strong">${strategy}</span>`,
        num(count),
        num(accepted),
        rate === null ? "—" : pct(rate),
        num(unsuccessful),
      ];
    });
}

function validationSection(data) {
  const validation = data.validation || {};
  const totalRejections = Object.values(validation.rejection_reasons || {}).reduce(
    (total, value) => total + Number(value || 0), 0,
  );
  const operational = Object.values(validation.operational_failures || {}).reduce(
    (total, value) => total + Number(value || 0), 0,
  );
  const generationRejections = Object.values(validation.generation_rejections || {}).reduce(
    (total, value) => total + Number(value || 0), 0,
  );
  return `
    <div class="stat-strip">
      ${stat({ label: "Validated questions", value: num(validation.validated_questions) })}
      ${stat({ label: "First-pass accepted", value: num(validation.passed_questions), detail: validation.first_pass_rate === null ? "" : pct(validation.first_pass_rate) })}
      ${stat({ label: "Rejected verdicts", value: num(totalRejections), detail: "questions needing repair" })}
      ${stat({ label: "Operational failures", value: num(operational), detail: "blocked, input-invalid or errored" })}
      ${stat({ label: "Generation rejections", value: num(generationRejections), detail: "candidates rejected before validation" })}
    </div>
    <div class="split mt12">
      ${panel({ title: "Validator rejection codes", subtitle: "Why questions failed validation", body: bars(entries(validation.rejection_reasons), { empty: "No rejection codes recorded" }) })}
      ${panel({
        title: "Repair actions requested",
        subtitle: "What the validator asked to fix",
        body: Object.keys(validation.repair_actions || {}).length
          ? bars(entries(validation.repair_actions), {})
          : `<div class="bars-empty">Validator repair-action telemetry was not recorded for these runs. Attempt-level actions are shown in the Repair section.</div>`,
      })}
    </div>
    <div class="split mt12">
      ${panel({ title: "Validator operational failures", subtitle: "Validation could not complete", body: bars(entries(validation.operational_failures), { tone: "bad", empty: "No operational failures recorded" }) })}
      ${panel({ title: "Generation rejections", subtitle: "Candidates rejected before validation", body: bars(entries(validation.generation_rejections), { tone: "warn", empty: "No generation rejections recorded" }) })}
    </div>
    <div class="pipeline-note">Historical runs recorded coarse repair-action categories; runs from this release record diagnostic failure codes and operational classes. A zero here means no rejection was recorded for these runs.</div>`;
}

function repairSection(data) {
  const repair = data.repair || {};
  const attempts = Number(repair.attempts || 0);
  const canonicalRows = strategyRows(repair.strategies, repair.strategy_outcomes);
  const rawRows = strategyRows(repair.strategy_details, repair.strategy_detail_outcomes);
  return `
    <div class="stat-strip">
      ${stat({ label: "Repair submissions", value: num(repair.question_repairs_sent), detail: "unique questions" })}
      ${stat({ label: "Repair and revalidation success", value: repair.question_repair_success_rate === null ? "—" : pct(repair.question_repair_success_rate), detail: `${num(repair.question_repairs_succeeded)} repaired` })}
      ${stat({ label: "Repair attempts", value: num(attempts), detail: attempts ? "recorded attempts" : "no attempt telemetry" })}
      ${stat({ label: "Attempt success", value: repair.success_rate === null ? "—" : pct(repair.success_rate), detail: `${num(repair.accepted)} accepted` })}
      ${stat({ label: "Strategies used", value: num(Object.keys(repair.strategies || {}).length) })}
    </div>
    ${attempts ? "" : notice("No attempt-level repair records exist for the selected runs. Older audits may not contain per-attempt events.", "warn")}
    <div class="split mt12">
      ${panel({
        title: "Repair outcomes by strategy",
        subtitle: "Canonical Recovery V3 dispatch strategies",
        body: table(["Strategy", "Attempts", "Accepted", "Acceptance", "Unsuccessful"], canonicalRows, {
          empty: "No repair attempts recorded",
        }),
      })}
      ${panel({
        title: "Repair actions",
        subtitle: "Recorded action per attempt",
        body: bars(entries(repair.actions), { empty: "No attempt telemetry" }),
      })}
    </div>
    <div class="split mt12">
      ${panel({ title: "Attempt outcomes", subtitle: "Top 12 statuses by count", body: bars(entries(repair.outcomes).slice(0, 12), { empty: "No attempt telemetry" }) })}
      ${panel({ title: "Unsuccessful attempt codes", subtitle: "Top 12 codes by count", body: bars(entries(repair.failure_codes).slice(0, 12), { tone: "bad", empty: "No failed attempts recorded" }) })}
    </div>
    <div class="subsection">
      <h4>Raw strategy descriptors</h4>
      ${table(["Recorded strategy", "Attempts", "Accepted", "Acceptance", "Unsuccessful"], rawRows, {
        empty: "No strategy descriptors recorded",
      })}
    </div>`;
}

function recoverySection(data) {
  const recovery = data.recovery || {};
  const known = Number(recovery.slots || 0) > 0;
  return `
    ${known ? "" : notice("No slot-level recovery telemetry is stored for the selected runs.", "warn")}
    <div class="stat-strip">
      ${stat({ label: "Slots observed", value: num(recovery.slots) })}
      ${stat({ label: "Entered recovery", value: num(recovery.entered) })}
      ${stat({ label: "Recovered", value: num(recovery.recovered), detail: "finalized after recovery" })}
      ${stat({ label: "Unresolved", value: num(recovery.unresolved), detail: "entered recovery, not finalized" })}
      ${stat({ label: "Recovery success", value: recovery.success_rate === null ? "—" : pct(recovery.success_rate) })}
    </div>
    <div class="split mt12">
      ${panel({ title: "Failure stages", body: bars(entries(recovery.failure_stages), { tone: "warn" }) })}
      ${panel({ title: "Failure codes", subtitle: "Top 12 codes by count", body: bars(entries(recovery.failure_codes).slice(0, 12), { tone: "bad" }) })}
    </div>`;
}

function lifecycleSection(data) {
  const recovery = data.recovery || {};
  const duplicates = data.duplicates || {};
  const cache = data.catalog_cache || {};
  const coverage = data.coverage || {};
  const terminal = entries(recovery.terminal_status);
  const duplicateRuns = Number(coverage.duplicate_runs || 0);
  const cacheRuns = Number(coverage.cache_runs || 0);
  return `
    <div class="split">
      ${panel({
        title: "Final slot distribution",
        subtitle: `${num(recovery.slots)} slots observed`,
        body: terminal.length
          ? stackedBar(terminal.map((entry, index) => ({
            label: entry.label,
            value: entry.value,
            color: entry.label.toLowerCase() === "finalized"
              ? COLORS.success
              : [COLORS.danger, COLORS.warning, COLORS.info][index % 3],
          })))
          : `<div class="bars-empty">No lifecycle telemetry recorded</div>`,
      })}
      ${panel({
        title: "Duplicates",
        subtitle: duplicateRuns
          ? `Recorded in ${num(duplicateRuns)} run(s)`
          : "No duplicate telemetry for these runs",
        body: `
          <div class="grid grid-2">
            ${stat({ label: "Repair rounds", value: num(duplicates.repair_rounds) })}
            ${stat({ label: "Replacement attempts", value: num(duplicates.replacement_attempts) })}
            ${stat({ label: "Slots replaced", value: num(duplicates.slots_replaced) })}
            ${stat({ label: "Unresolved conflicts", value: num(duplicates.unresolved_conflicts), tone: duplicates.unresolved_conflicts ? "bad" : "" })}
          </div>
          <div class="detail-note">${duplicateRuns
            ? "A zero means no duplicate repair was needed or recorded for these runs."
            : "These runs predate duplicate outcome persistence."}</div>`,
      })}
    </div>
    <div class="mt12">
      ${panel({
        title: "Assessment catalog cache",
        subtitle: cacheRuns
          ? `Across ${num(cacheRuns)} run(s) with cache telemetry`
          : "No cache telemetry for these runs",
        body: `
          <div class="grid grid-3">
            ${stat({ label: "Catalog cache hit rate", value: cache.catalog_hit_rate === null ? "—" : pct(cache.catalog_hit_rate), detail: `${num(cache.catalog_hits)} of ${num(cacheRuns)} hits` })}
            ${stat({ label: "Compiler cache hit rate", value: cache.compiler_hit_rate === null ? "—" : pct(cache.compiler_hit_rate), detail: `${num(cache.compiler_hits)} of ${num(cacheRuns)} hits` })}
            ${stat({ label: "Compatibility cache hit rate", value: cache.compatibility_hit_rate === null ? "—" : pct(cache.compatibility_hit_rate), detail: `${num(cache.compatibility_hits)} of ${num(cacheRuns)} hits` })}
          </div>
          <div class="detail-note">Only runs with recorded cache flags are included in the denominator.</div>`,
      })}
    </div>`;
}

function render() {
  const body = document.getElementById("pageBody");
  if (!body) return;
  if (state.loading && !state.data) {
    body.innerHTML = loadingState();
    return;
  }
  if (state.error) {
    body.innerHTML = state.error instanceof ApiError && state.error.isAuth
      ? authState()
      : errorState(state.error.message || "Unknown error");
    return;
  }
  if (!state.data) {
    body.innerHTML = loadingState();
    return;
  }
  const data = state.data;
  const coverage = data.coverage || {};
  const quality = data.quality_summary || {};
  body.innerHTML = `
    <div class="grid grid-4">
      ${kpi({ label: "Final acceptance", value: pct(quality.final_acceptance_rate), detail: `${num(quality.finalized)} of ${num(quality.requested)} requested` })}
      ${kpi({ label: "Missing questions", value: num(quality.missing) })}
      ${kpi({ label: "Invalid questions", value: num(quality.invalid) })}
      ${kpi({ label: "Unvalidated questions", value: num(quality.unvalidated) })}
    </div>
    <div class="coverage-line">${escapeHtml(coverageLineFor(data))}</div>
    ${Number(coverage.recovery_runs || 0) < Number(coverage.runs || 0)
      ? notice(`Recovery/duplicate/cache analytics are based on the ${num(coverage.recovery_runs)} runs with outcome telemetry. Runs without it are excluded rather than counted as zero.`, "warn")
      : ""}
    ${section(
      "Question types",
      "Which question types produce reliably, and where they fail",
      `<div class="card panel mt12">
         <div class="panel-head"><div><h3>Detailed comparison</h3><p>Counts and acceptance by question type</p></div></div>
         ${table(
           ["Type", "Requested", "Generated", "Finalized", "First pass", "Coverage", "Final rate", "Repair success", "Top rejection reasons"],
           qtypeRows(data),
           { empty: "No question-type data for this period.", minWidth: "760px" },
         )}
       </div>`,
    )}
    ${section("Validation", "Verdicts, rejection reasons and operational failures", validationSection(data))}
    ${section("Repair", "Question-level and attempt-level repair effectiveness", repairSection(data))}
    ${section("Recovery V3", "Strategy usage, acceptance and unresolved slots", recoverySection(data))}
    ${section("Lifecycle & duplicates", "Where slots end and how duplicates resolve", lifecycleSection(data))}
    `;
  setFreshness({
    latestRunAt: data.latest_run_at || null,
    fetchedAt: new Date().toISOString(),
  });
}

let revision = 0;
async function load() {
  const current = ++revision;
  state.loading = true;
  state.error = null;
  if (!state.data) render();
  try {
    const data = await apiGet("/pipeline", {
      projection: "quality",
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

mountHeader("pipeline", { onRefresh: () => load() });
bindControls();
load();
