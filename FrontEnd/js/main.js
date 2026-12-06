import {
  JobCancelledError, beginIdempotentOperation, completeIdempotentOperation,
  deleteJSON, getJSON, postJSON, waitForJob,
} from "./api.js";
import { state } from "./state.js";
import { completionSummaryMessage, examResourcePath, recoveryProgressRows, renderPartialExamWarning, resolveExamId } from "./exam-lifecycle.js";
import { examStageLabel, initI18n, localizedError, t } from "./i18n.js";
import { initUpload } from "./upload.js";
import { initSettings } from "./settings.js";
import { initTopics } from "./topics.js";
import { step, toggleType, updateTotal } from "./qtypes.js";
import { copyExam, renderExamOutput } from "./exam-view.js";
import { initExport } from "./export.js";
import { initAuthNavigation } from "./auth.js";
import { accountConfirmations, askConfirmation, saveConfirmation } from "./account-confirmations.js";
import { initMyExamsDialog, loadExamIntoPreview } from "./my-exams-dialog.js";

initI18n();
// Account controls load independently so a slow Clerk CDN never blocks the
// anonymous upload and generation interface.
initAuthNavigation().catch(() => {});

function inputValue(id) {
  return document.getElementById(id)?.value.trim() || "";
}

function fileToDataUrl(inputId) {
  const file = document.getElementById(inputId)?.files?.[0];
  if (!file) return Promise.resolve("");
  if (file.size > 2_000_000) {
    return Promise.reject(new Error(t("status.logo_size")));
  }
  if (!/^image\/(png|jpeg|webp)$/.test(file.type)) {
    return Promise.reject(new Error(t("status.logo_type")));
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error(t("status.logo_read")));
    reader.readAsDataURL(file);
  });
}

function renderGeneratedExam(data) {
  renderExamOutput(data.exams, data.metadata || {});
  renderPartialExamWarning(data);
}

function initGenerate() {
  const btn = document.getElementById("generateBtn");
  const stopBtn = document.getElementById("stopGenerationBtn");
  const genStatus = document.getElementById("genStatus");
  const examOutput = document.getElementById("examOutput");
  let cancellationRequested = false;
  let generationCompleted = false;
  let generationFailed = false;

  const workflowStages = [
    { id: "retrieval", stages: ["analyzing_request", "retrieving_context"] },
    { id: "catalog", stages: ["compiling_assessment_catalog"] },
    { id: "planning", stages: ["planning_exam"] },
    { id: "difficulty", stages: ["adjusting_difficulty"] },
    { id: "generation", stages: ["generating_exam"] },
    { id: "validation", stages: ["validating_exam", "validating_updates"] },
    { id: "repair", stages: ["repairing_exam"] },
    { id: "final", stages: ["finalizing_exam"] },
    { id: "completed", stages: ["completed"] },
  ];

  function workflowIndex(stage) {
    return workflowStages.findIndex((item) => item.stages.includes(stage));
  }

  function renderModelRecovery(events = []) {
    const root = document.getElementById("modelRecoveryProgress");
    if (!root) return;
    const progressRows = recoveryProgressRows(events);
    if (!progressRows.length) {
      root.hidden = true;
      root.replaceChildren();
      return;
    }
    const rows = progressRows.map(({model, ...payload}) => {
      const row = document.createElement("div");
      row.className = "model-recovery-row";
      const phaseKey = `recovery_phase.${payload.phase || "validating"}`;
      const phase = t(phaseKey);
      row.textContent = model
        ? t("recovery_phase.model", { model, phase: phase === phaseKey ? payload.phase : phase })
        : (phase === phaseKey ? payload.phase : phase);
      row.dataset.phase = String(payload.phase || "");
      row.dataset.model = String(model);
      return row;
    });
    root.replaceChildren(...rows);
    root.hidden = false;
  }

  function renderWorkflow(stage, events = [], jobStatus = "running") {
    const list = document.getElementById("generationWorkflow");
    if (!list) return;
    const visited = new Set(events.map((event) => String(event.stage || "")));
    visited.add(stage);
    const activeIndex = workflowIndex(stage);
    const failed = jobStatus === "failed";
    list.replaceChildren(...workflowStages.map((item, index) => {
      const row = document.createElement("li");
      row.className = "generation-stage";
      const wasVisited = item.stages.some((name) => visited.has(name));
      let stateName = "pending";
      if (failed && index === activeIndex) stateName = "failed";
      else if (stage === "completed" && wasVisited) stateName = "complete";
      else if (index === activeIndex) stateName = "active";
      else if (wasVisited) stateName = "complete";
      else if (activeIndex >= 0 && index < activeIndex) stateName = "skipped";
      row.classList.add(stateName);

      const marker = document.createElement("span");
      marker.className = "generation-stage-marker";
      marker.textContent = stateName === "complete" ? "✓" :
        stateName === "active" ? "◌" : stateName === "failed" ? "!" : "○";
      const body = document.createElement("span");
      body.textContent = t(`exam_workflow.${item.id}`);
      if (stateName === "skipped") {
        const detail = document.createElement("small");
        detail.className = "generation-stage-detail";
        detail.textContent = t("exam_workflow.skipped");
        body.appendChild(detail);
      } else if (stateName === "active" && item.id === "review") {
        const detail = document.createElement("small");
        detail.className = "generation-stage-detail";
        detail.textContent = t("exam_workflow.review_detail");
        body.appendChild(detail);
      } else if (stateName === "active" && stage === "validating_updates") {
        const detail = document.createElement("small");
        detail.className = "generation-stage-detail";
        detail.textContent = t("exam_workflow.revalidation_detail");
        body.appendChild(detail);
      } else if (stateName === "active" && jobStatus === "retrying") {
        const detail = document.createElement("small");
        detail.className = "generation-stage-detail";
        detail.textContent = t("exam_workflow.retry_detail");
        body.appendChild(detail);
      }
      row.append(marker, body);
      return row;
    }));
  }

  function renderGenerationProgress(stage, progress, events = [], jobStatus = "running") {
    genStatus.classList.remove("failed");
    const lastPipelineStage = [...events].reverse().find((event) =>
      workflowIndex(String(event.stage || "")) >= 0
    )?.stage;
    const effectiveStage = workflowIndex(stage) >= 0
      ? stage
      : (lastPipelineStage || genStatus.dataset.stage || "queued");
    genStatus.dataset.stage = effectiveStage;
    genStatus.dataset.progress = String(progress);
    genStatus.dataset.events = JSON.stringify(events || []);
    genStatus.dataset.jobStatus = jobStatus;
    const message = document.getElementById("genStatusMsg");
    if (message) message.textContent = t("status.exam_progress", {
      stage: examStageLabel(effectiveStage), progress,
    });
    renderWorkflow(effectiveStage, events, jobStatus);
    renderModelRecovery(events);
  }

  function renderGenerationFailure(message) {
    generationFailed = true;
    const failedStage = genStatus.dataset.stage || "queued";
    genStatus.dataset.failedStage = failedStage;
    genStatus.dataset.progress = "";
    genStatus.classList.add("show", "failed");
    genStatus.classList.remove("complete");
    const statusMessage = document.getElementById("genStatusMsg");
    if (statusMessage) {
      statusMessage.textContent = t("status.generation_failed", {
        detail: `${t("exam_workflow.failed_at", { stage: examStageLabel(failedStage) })}: ${message}`,
      });
    }
    renderWorkflow(
      failedStage,
      JSON.parse(genStatus.dataset.events || "[]"),
      "failed"
    );
  }

  document.addEventListener("draftwork:language-changed", () => {
    if (genStatus.dataset.stage) {
      renderGenerationProgress(
        genStatus.dataset.stage,
        Number(genStatus.dataset.progress || 0),
        JSON.parse(genStatus.dataset.events || "[]"),
        genStatus.dataset.jobStatus || "running"
      );
    }
  });

  async function cancelGenerationJob() {
    if (!state.generationJobId) return;
    try {
      const result = await deleteJSON(`/jobs/${state.generationJobId}`);
      if (!result.ok) {
        cancellationRequested = false;
        stopBtn.disabled = false;
        stopBtn.textContent = t("gen.stop");
        alert(localizedError(result.data.detail, "status.cancel_failed"));
      }
    } catch (error) {
      cancellationRequested = false;
      stopBtn.disabled = false;
      stopBtn.textContent = t("gen.stop");
      alert(localizedError(error.message, "status.cancel_failed"));
    }
  }

  stopBtn.addEventListener("click", async () => {
    if (cancellationRequested) return;
    cancellationRequested = true;
    stopBtn.disabled = true;
    stopBtn.textContent = t("gen.stopping");
    const message = document.getElementById("genStatusMsg");
    if (message) message.textContent = t("gen.stopping");
    await cancelGenerationJob();
  });

  btn.addEventListener("click", async () => {
    if (btn.disabled) return;
    if (!state.uploadDone) {
      alert(t("alert.upload_first"));
      return;
    }
    if (state.selectedChildren.size === 0) {
      alert(t("alert.select_sections"));
      return;
    }

    const perModel = Object.entries(state.counts).reduce(
      (sum, [type, count]) => sum + (state.enabled[type] ? Number(count) : 0), 0
    );
    if (state.numModels > 4 || perModel > 50 || perModel * state.numModels > 100) {
      alert(document.documentElement.lang === "ar"
        ? "\u0627\u0644\u062d\u062f \u0627\u0644\u0623\u0642\u0635\u0649 \u0665\u0660 \u0633\u0624\u0627\u0644\u064b\u0627 \u0644\u0643\u0644 \u0646\u0645\u0648\u0630\u062c\u060c \u0648\u0664 \u0646\u0645\u0627\u0630\u062c\u060c \u0648\u0661\u0660\u0660 \u0633\u0624\u0627\u0644 \u0644\u062c\u0645\u064a\u0639 \u0627\u0644\u0646\u0645\u0627\u0630\u062c."
        : "Maximum 50 questions per model, 4 models, and 100 questions across all models.");
      return;
    }

    btn.disabled = true;
    let disclosure;
    try {
      disclosure = await accountConfirmations("/#generateBtn");
      if (!disclosure) { btn.disabled = false; return; }
      if (!disclosure.ai_disclaimer_suppressed) {
        const consent = await askConfirmation("ai");
        if (!consent) { btn.disabled = false; return; }
        if (consent.suppress) await saveConfirmation({ kind: "ai", version: disclosure.ai_version });
      }
    } catch (error) {
      btn.disabled = false;
      alert(localizedError(error.message, "account.unavailable"));
      return;
    }
    cancellationRequested = false;
    generationCompleted = false;
    generationFailed = false;
    state.generationJobId = null;
    genStatus.classList.add("show");
    genStatus.classList.remove("complete", "failed");
    renderGenerationProgress("analyzing_request", 5);
    stopBtn.classList.add("show");
    stopBtn.disabled = false;
    stopBtn.textContent = t("gen.stop");
    examOutput.classList.remove("show");

    let leftLogoData = "";
    let rightLogoData = "";
    try {
      [leftLogoData, rightLogoData] = await Promise.all([
        fileToDataUrl("leftLogo"),
        fileToDataUrl("rightLogo"),
      ]);
    } catch (error) {
      alert(error.message);
      btn.disabled = false;
      genStatus.classList.remove("show");
      stopBtn.classList.remove("show");
      return;
    }

    const body = {
      document_id: state.currentDocId,
      num_models: state.numModels,
      mcq_count: state.enabled.mcq ? state.counts.mcq : 0,
      fitb_count: state.enabled.fitb ? state.counts.fitb : 0,
      tf_count: state.enabled.tf ? state.counts.tf : 0,
      definition_count: state.enabled.definition ? state.counts.definition : 0,
      why_count: state.enabled.why ? state.counts.why : 0,
      equation_count: state.enabled.equation ? state.counts.equation : 0,
      word_problem_count: state.enabled.word_problem ? state.counts.word_problem : 0,
      essay_count: state.enabled.essay ? state.counts.essay : 0,
      difficulty: state.difficulty,
      child_ids: [...state.selectedChildren],
      exam_title: inputValue("examTitle"),
      class_name: inputValue("examClass"),
      duration: inputValue("examDuration"),
      exam_date: inputValue("examDate"),
      teacher_name: inputValue("teacherName"),
      left_logo_data: leftLogoData,
      right_logo_data: rightLogoData,
    };

    try {
      const operation = beginIdempotentOperation(
        `generation:${state.currentDocId}`
      );
      const { ok, status, data } = await postJSON(
        `/documents/${state.currentDocId}/exam-jobs`, body, operation.key,
        { "X-AI-Disclosure": disclosure.ai_version }
      );
      if (ok && data.job_id) {
        completeIdempotentOperation(operation);
        state.generationJobId = data.job_id;
        if (cancellationRequested) await cancelGenerationJob();
        const job = await waitForJob(data.job_id, (current) => {
          renderGenerationProgress(
            current.stage, current.progress, current.pipeline_events || [], current.status
          );
        });
        const examId = resolveExamId(data, job);
        const examResponse = await getJSON(examResourcePath(examId));
        if (!examResponse.ok) {
          throw new Error(localizedError(
            examResponse.data.detail, "status.load_exam_failed"
          ));
        }
        state.examId = examId;
        renderGeneratedExam(examResponse.data);
        generationCompleted = true;
        genStatus.classList.add("complete");
        renderGenerationProgress("completed", 100);
        const completedMessage = document.getElementById("genStatusMsg");
        if (completedMessage) completedMessage.textContent = completionSummaryMessage(examResponse.data);
        // Let an already-open Eval Dashboard refresh immediately. The
        // dashboard still polls independently, so this is only a fast path.
        try {
          localStorage.setItem("dw:last-generation", String(Date.now()));
        } catch (_) {
          // Storage can be unavailable in private/restricted browser contexts.
        }
      } else {
        if (status < 500) completeIdempotentOperation(operation);
        const detail = data.error?.code === "GENERATION_RETRY_DAILY_LIMIT" ? data.error.code : data.detail;
        const message = localizedError(detail, "status.unknown_error");
        renderGenerationFailure(message);
        alert(t("status.generation_failed", { detail: message }));
      }
    } catch (e) {
      if (!(cancellationRequested || e instanceof JobCancelledError)) {
        const message = localizedError(e.message, "status.fastapi_unreachable");
        renderGenerationFailure(message);
        alert(message);
      }
    } finally {
      state.generationJobId = null;
      btn.disabled = false;
      if (!(generationCompleted || generationFailed)) genStatus.classList.remove("show");
      stopBtn.classList.remove("show");
      stopBtn.disabled = false;
    }
  });
}

initUpload();
initSettings();
initTopics();
initExport();
initGenerate();
initMyExamsDialog();

async function loadSavedExam() {
  const savedExamId = new URLSearchParams(window.location.search).get("exam");
  if (!savedExamId) return;
  await loadExamIntoPreview(savedExamId);
}

loadSavedExam().catch(() => {
  const output = document.getElementById("examOutput");
  if (output) {
    output.dataset.loadError = "true";
  }
});

// Wire steppers/toggles by their card ids.
["mcq", "fitb", "tf", "definition", "why", "equation", "word_problem", "essay"].forEach((key) => {
  const card = document.getElementById(`card-${key}`);
  if (!card) return;
  const [minus, plus] = card.querySelectorAll(".stepper button");
  minus.addEventListener("click", () => step(key, -1));
  plus.addEventListener("click", () => step(key, 1));
  card.querySelector(".toggle").addEventListener("click", () => toggleType(key));
});

document.querySelector("#examOutput .copy-btn").addEventListener("click", copyExam);

window.__dwBooted = true;
updateTotal();
