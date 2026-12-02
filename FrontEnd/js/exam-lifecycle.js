import { t } from "./i18n.js";

export function resolveExamId(createResponse = {}, job = {}) {
  const value = createResponse.exam_id || job.exam_id || job.result?.exam_id;
  const examId = String(value || "").trim();
  if (!examId) throw new Error("The server did not return an exam ID.");
  return examId;
}

export function examResourcePath(examId) {
  const value = String(examId || "").trim();
  if (!value || value === "undefined" || value === "null") {
    throw new Error("The server did not return an exam ID.");
  }
  return `/exams/${encodeURIComponent(value)}`;
}

export function recoveryProgressRows(events = []) {
  const latest = new Map();
  events.filter((event) => event.event_type === "model_recovery_progress")
    .forEach((event) => {
      const payload = event.payload || {};
      latest.set(Number(payload.model_number || 0), payload);
    });
  return [...latest.entries()].sort(([left], [right]) => left - right)
    .map(([model, payload]) => ({model, ...payload}));
}

export function partialExamSummary(record = {}) {
  const quality = record.metadata?.quality_summary || {};
  const requested = Number(record.metadata?.original_request?.total ?? quality.requested ?? 0);
  const accepted = Number(quality.accepted ?? quality.valid ?? 0);
  const generated = Number(quality.generated ?? accepted);
  const invalid = Number(quality.invalid ?? quality.failed ?? Math.max(0, generated - accepted));
  const missing = Number(quality.missing ?? Math.max(0, requested - generated));
  if (record.status !== "partial" && invalid === 0 && missing === 0 && accepted >= requested) return null;
  const shortages = (record.warnings || []).filter(
    (warning) => warning && typeof warning === "object"
      && warning.type === "question_shortage",
  );
  return { requested, generated, accepted, invalid, missing, shortages };
}

export function completionSummaryMessage(record = {}) {
  const quality = record.metadata?.quality_summary || {};
  const requested = Number(record.metadata?.original_request?.total ?? quality.requested ?? 0);
  const generated = Number(quality.generated ?? quality.valid ?? requested);
  const accepted = Number(quality.accepted ?? quality.valid ?? generated);
  if (record.status === "partial" || accepted < requested) {
    return t("status.exam_partial_complete", {
      generated: accepted, requested, missing: Math.max(0, requested - accepted),
    });
  }
  return t("status.exam_full_complete", { generated, requested });
}

export function renderPartialExamWarning(record = {}) {
  const warning = document.getElementById("examPartialWarning");
  const summary = partialExamSummary(record);
  if (!warning) return;
  if (!summary) {
    warning.hidden = true;
    warning.textContent = "";
    return;
  }
  const invalidSlots = new Set((record.metadata?.generation_audit?.invalid_questions || [])
    .map((item) => item.slot_id || item.question_id));
  const multipleModels = (record.exams?.length || 0) > 1;
  const details = summary.missing ? summary.shortages.flatMap((shortage) => {
    const rawType = shortage.question_type || "question";
    const typeKey = `warning.qtype.${rawType}`;
    const translated = t(typeKey);
    const type = translated === typeKey ? rawType.replaceAll("_", " ") : translated;
    const slots = [...new Set(shortage.missing_slot_ids || [])]
      .filter((slot) => !invalidSlots.has(slot));
    const numbered = slots.flatMap((slot) => {
      const match = /^m(\d+)_.+_(\d+)$/.exec(slot);
      if (!match) return [];
      const [, model, number] = match;
      return [t(multipleModels ? "warning.partial.missing_model_number" : "warning.partial.missing_number",
        { type, model, number })];
    });
    if (numbered.length) return numbered;
    return !summary.invalid && shortage.missing_count
      ? [t("warning.partial.missing", { details: t("warning.partial.item", { missing: shortage.missing_count, qtype: type }) })]
      : [];
  }) : [];
  if (summary.missing && !details.length) {
    details.push(t("warning.partial.missing", { details: summary.missing }));
  }
  warning.textContent = [t("warning.partial.counts", summary), ...details].join("\n");
  warning.dir = record.metadata?.document_language === "ar" ? "rtl" : "auto";
  warning.hidden = false;
}
