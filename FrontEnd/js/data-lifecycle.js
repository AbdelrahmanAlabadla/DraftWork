import { deleteJSON } from "./api.js";
import { t } from "./i18n.js";

export async function requestDeletion(path, kind) {
  if (!window.confirm(t(`deletion.confirm_${kind}`))) return false;
  let result;
  try {
    result = await deleteJSON(path);
  } catch (_) {
    throw new Error(t("deletion.failed"));
  }
  if (!result.ok) {
    const detail = result.data.detail;
    const key = ["document_has_saved_exams", "deletion_wait_for_jobs"].includes(detail)
      ? detail : "failed";
    throw new Error(t(`deletion.${key}`));
  }
  return true;
}
