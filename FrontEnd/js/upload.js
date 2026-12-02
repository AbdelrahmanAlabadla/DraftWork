import {
  BASE, JobCancelledError, beginIdempotentOperation, completeIdempotentOperation,
  deleteJSON, getJSON, waitForJob,
} from "./api.js";
import { state } from "./state.js";
import {
  renderSectionsTree, showSectionsLoading, hideSectionsLoading, showSectionsError,
  hideSectionsError,
} from "./topics.js";
import { authHeaders } from "./auth.js";
import { accountConfirmations, askConfirmation, saveConfirmation } from "./account-confirmations.js";
import { localizedError, stageLabel, t } from "./i18n.js";

let uploadController = null;
let uploadOperation = null;
let cancellationRequested = false;
let documentRequestVersion = 0;
let uploadGateBusy = false;
const RESTORED_DOCUMENT_KEY = "draftwork:current-document";

function clearUploadUi(fileInput) {
  documentRequestVersion += 1;
  state.uploadDone = false;
  state.currentDocId = null;
  state.uploadJobId = null;
  state.selectedChildren.clear();
  document.getElementById("sectionsTree").innerHTML = "";
  document.getElementById("sectionsCount").textContent = "";
  document.getElementById("sectionsLoading").classList.remove("show");
  hideSectionsError();
  document.getElementById("filePill").classList.remove("show");
  setUploadStatus("", "");
  fileInput.value = "";
  try { sessionStorage.removeItem(RESTORED_DOCUMENT_KEY); } catch (_) { /* no-op */ }
}

async function loadDocumentSections(documentId, version, options = {}) {
  const response = await getJSON(`/documents/${encodeURIComponent(documentId)}`);
  if (version !== documentRequestVersion || documentId !== state.currentDocId) return false;
  if (!response.ok || response.data.status !== "ready") {
    showSectionsError(localizedError(response.data.detail, "sections.load_failed"));
    return false;
  }
  return renderSectionsTree(response.data.structure || {}, options);
}

function setUploadStage(stage, type = "loading") {
  const bar = document.getElementById("uploadStatus");
  bar.dataset.stage = stage;
  setUploadStatus(type, stageLabel(stage));
}

export function initUpload() {
  const zone = document.getElementById("uploadZone");
  const fileInput = document.getElementById("fileInput");
  zone.addEventListener("click", (event) => {
    if (event.target !== fileInput) fileInput.click();
  });
  zone.addEventListener("keydown", (event) => {
    if (event.target !== zone || !["Enter", " "].includes(event.key)) return;
    event.preventDefault();
    fileInput.click();
  });
  if (window.location.hash === "#uploadZone") {
    zone.focus();
    setUploadStatus("info", t("account.reselect"));
  }
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("drag"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault(); zone.classList.remove("drag");
    if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    fileInput.value = "";
    if (file) handleFile(file);
  });
  document.addEventListener("draftwork:language-changed", () => {
    const stage = document.getElementById("uploadStatus").dataset.stage;
    if (stage) setUploadStatus(stage === "completed" ? "success" : "loading", stageLabel(stage));
  });
  document.getElementById("removeFile").addEventListener("click", async (event) => {
    event.stopPropagation();
    if (state.uploadDone) {
      clearUploadUi(fileInput);
      return;
    }
    cancellationRequested = true;
    setUploadStage("cancelling");
    uploadController?.abort();
    if (state.uploadJobId) {
      try {
        const result = await deleteJSON(`/jobs/${state.uploadJobId}`);
        if (!result.ok) {
          cancellationRequested = false;
          setUploadStatus("error", localizedError(result.data.detail, "status.cancel_failed"));
          return;
        }
      } catch (error) {
        cancellationRequested = false;
        setUploadStatus("error", localizedError(error.message, "status.cancel_failed"));
        return;
      }
    }
    completeIdempotentOperation(uploadOperation);
    uploadOperation = null;
    clearUploadUi(fileInput);
  });
  document.getElementById("retrySectionsBtn").addEventListener("click", async () => {
    if (!state.currentDocId) return;
    showSectionsLoading();
    const loaded = await loadDocumentSections(state.currentDocId, documentRequestVersion, {
      preserveSelection: true,
    }).catch((error) => {
      showSectionsError(localizedError(error.message, "sections.load_failed"));
      return false;
    });
    if (loaded) state.uploadDone = true;
  });
  restoreUploadedDocument().catch(() => {});
}

async function restoreUploadedDocument() {
  let documentId = "";
  try { documentId = sessionStorage.getItem(RESTORED_DOCUMENT_KEY) || ""; } catch (_) { return; }
  if (!documentId || state.currentDocId) return;
  const version = ++documentRequestVersion;
  state.currentDocId = documentId;
  showSectionsLoading();
  const loaded = await loadDocumentSections(documentId, version);
  if (version !== documentRequestVersion) return;
  if (loaded) {
    state.uploadDone = true;
    setUploadStage("completed", "success");
  }
}

async function handleFile(file) {
  if (uploadGateBusy || uploadController) return;
  const ext = file.name.split(".").pop().toLowerCase();
  if (ext !== "pdf") {
    setUploadStatus("error", t("status.unsupported_pdf"));
    return;
  }
  if (file.size > 100 * 1024 * 1024) {
    setUploadStatus("error", document.documentElement.lang === "ar"
      ? "\u0627\u0644\u062d\u062f \u0627\u0644\u0623\u0642\u0635\u0649 \u0644\u062d\u062c\u0645 \u0645\u0644\u0641 PDF \u0647\u0648 \u0661\u0660\u0660 \u0645\u064a\u0628\u064a \u0628\u0627\u064a\u062a."
      : "The maximum PDF size is 100 MiB.");
    return;
  }
  uploadGateBusy = true;
  try {
    const confirmations = await accountConfirmations("/#uploadZone");
    if (!confirmations) return;
    if (!confirmations.copyright_confirmed) {
      if (!(await askConfirmation("copyright"))) return;
      await saveConfirmation({ kind: "copyright", version: confirmations.copyright_version });
    }
    document.getElementById("fileName").textContent = file.name;
    document.getElementById("filePill").classList.add("show");
    await uploadFile(file);
  } catch (_) {
    setUploadStatus("error", t("account.unavailable"));
  } finally {
    uploadGateBusy = false;
  }
}

async function uploadFile(file) {
  const version = ++documentRequestVersion;
  state.uploadDone = false;
  state.currentDocId = null;
  cancellationRequested = false;
  setUploadStage("uploading");
  showSectionsLoading();
  const formData = new FormData();
  formData.append("file", file);
  const operation = beginIdempotentOperation(
    `upload:${file.name}:${file.size}:${file.lastModified}`
  );
  uploadOperation = operation;
  uploadController = new AbortController();
  try {
    const res = await fetch(`${BASE}/documents`, {
      method: "POST",
      credentials: "same-origin",
      headers: await authHeaders({ "Idempotency-Key": operation.key }),
      body: formData,
      signal: uploadController.signal,
    });
    uploadController = null;
    const data = await res.json();
    if (res.ok) {
      if (version !== documentRequestVersion) return;
      completeIdempotentOperation(operation);
      uploadOperation = null;
      state.uploadJobId = data.job_id;
      setUploadStage("queued");
      await waitForJob(data.job_id, (job) => {
        if (version === documentRequestVersion) setUploadStage(job.stage);
      });
      if (version !== documentRequestVersion) return;
      setUploadStage("completed", "success");
      state.uploadDone = true;
      state.currentDocId = data.document_id;
      try { sessionStorage.setItem(RESTORED_DOCUMENT_KEY, data.document_id); } catch (_) { /* no-op */ }
      await loadDocumentSections(data.document_id, version);
    } else {
      if (res.status < 500) completeIdempotentOperation(operation);
      setUploadStatus("error", localizedError(data.detail, "status.upload_failed"));
      hideSectionsLoading();
    }
  } catch (e) {
    if (version !== documentRequestVersion) return;
    if (cancellationRequested || e?.name === "AbortError" || e instanceof JobCancelledError) {
      completeIdempotentOperation(operation);
      uploadOperation = null;
      clearUploadUi(document.getElementById("fileInput"));
      return;
    }
    setUploadStatus("error", localizedError(e.message, "status.server_unreachable"));
    hideSectionsLoading();
  } finally {
    uploadController = null;
  }
}

export function setUploadStatus(type, msg) {
  const bar = document.getElementById("uploadStatus");
  const spinner = document.getElementById("uploadSpinner");
  const msgEl = document.getElementById("uploadMsg");
  bar.className = "status-bar";
  if (!type) {
    delete bar.dataset.stage;
    return;
  }
  bar.classList.add("show", type);
  spinner.style.display = type === "loading" ? "block" : "none";
  msgEl.textContent = msg;
}
