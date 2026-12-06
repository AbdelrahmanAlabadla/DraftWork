import { authHeaders } from "./auth.js";
import { localizedError, rateLimitMessage, t } from "./i18n.js";

export const BASE = "/api/v1";

export function beginIdempotentOperation(name) {
  const storageKey = `genexam:idempotency:${name}`;
  try {
    const existing = sessionStorage.getItem(storageKey);
    if (existing) return { key: existing, storageKey };
    const key = globalThis.crypto?.randomUUID?.()
      || `${Date.now()}-${Math.random().toString(16).slice(2)}`;
    sessionStorage.setItem(storageKey, key);
    return { key, storageKey };
  } catch (_) {
    return {
      key: globalThis.crypto?.randomUUID?.()
        || `${Date.now()}-${Math.random().toString(16).slice(2)}`,
      storageKey: null,
    };
  }
}

export function completeIdempotentOperation(operation) {
  if (!operation?.storageKey) return;
  try { sessionStorage.removeItem(operation.storageKey); } catch (_) { /* no-op */ }
}

function retryAfterSeconds(res) {
  const value = Number(res.headers.get("Retry-After"));
  return Number.isFinite(value) && value > 0 ? value : 0;
}

export async function readApiData(res) {
  const data = await res.json().catch(() => ({}));
  const message = rateLimitMessage(res);
  return message ? { ...data, detail: message } : data;
}

export async function postJSON(path, body, idempotencyKey = null, extraHeaders = {}) {
  let headers = { "Content-Type": "application/json", ...extraHeaders };
  if (idempotencyKey) headers["Idempotency-Key"] = idempotencyKey;
  headers = await authHeaders(headers);
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers,
    credentials: "same-origin",
    body: JSON.stringify(body),
  });
  const data = await readApiData(res);
  return { ok: res.ok, status: res.status, data, retryAfter: retryAfterSeconds(res) };
}

export async function getJSON(path) {
  const res = await fetch(`${BASE}${path}`, {
    credentials: "same-origin",
    headers: await authHeaders(),
  });
  const data = await readApiData(res);
  return { ok: res.ok, status: res.status, data, retryAfter: retryAfterSeconds(res) };
}

export async function deleteJSON(path) {
  const res = await fetch(`${BASE}${path}`, {
    method: "DELETE",
    credentials: "same-origin",
    headers: await authHeaders(),
  });
  const data = await readApiData(res);
  return { ok: res.ok, status: res.status, data, retryAfter: retryAfterSeconds(res) };
}

export class JobCancelledError extends Error {
  constructor(message) {
    super(message);
    this.name = "JobCancelledError";
  }
}

export class JobNotFoundError extends Error {
  constructor(message) {
    super(message);
    this.name = "JobNotFoundError";
  }
}

export async function waitForJob(jobId, onProgress = () => {}) {
  let throttled = 0;
  while (true) {
    const { ok, status, data, retryAfter } = await getJSON(`/jobs/${jobId}`);
    if (status === 404) {
      throw new JobNotFoundError(t("status.job_not_found"));
    }
    if (!ok) {
      // A rate limiter or a brief limiter outage must not abort an active job.
      if ((status === 429 || status === 503) && retryAfter > 0 && throttled < 12) {
        throttled += 1;
        await new Promise((resolve) => setTimeout(resolve, Math.max(retryAfter * 1000, 1500)));
        continue;
      }
      throw new Error(localizedError(data.detail, "status.job_read_failed"));
    }
    throttled = 0;
    onProgress(data);
    if (data.status === "completed") return data;
    if (data.status === "failed" || data.status === "cancelled") {
      const key = data.status === "cancelled" ? "status.job_cancelled" : "status.job_failed";
      const message = localizedError(data.error?.message, key);
      if (data.status === "cancelled") throw new JobCancelledError(message);
      throw new Error(message);
    }
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
}
