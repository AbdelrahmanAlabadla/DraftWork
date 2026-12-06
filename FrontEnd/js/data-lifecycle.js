import { deleteJSON, getJSON } from "./api.js";
import { initClerk } from "./auth.js";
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

function profileSection(host, titleKey) {
  const section = document.createElement("section");
  section.className = "account-profile-section";
  section.dir = document.documentElement.dir || "ltr";
  const title = document.createElement("h2");
  title.textContent = t(titleKey);
  section.append(title);
  host.replaceChildren(section);
  return section;
}

export function mountDocuments(host) {
  const section = profileSection(host, "deletion.manage_documents");
  const list = document.createElement("div");
  list.className = "account-profile-documents";
  list.setAttribute("aria-live", "polite");
  list.textContent = t("deletion.loading");
  const status = document.createElement("p");
  status.className = "account-profile-status";
  status.setAttribute("role", "status");
  section.append(list, status);
  void loadDocuments(list, status);
}

async function loadDocuments(list, status) {
  try {
    const result = await getJSON("/documents");
    if (!result.ok) throw new Error(t("deletion.load_failed"));
    list.replaceChildren();
    for (const item of result.data.documents) {
      const row = document.createElement("article");
      row.className = "account-profile-row";
      const name = document.createElement("bdi");
      name.textContent = item.filename;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "auth-link";
      remove.textContent = t("deletion.delete_document");
      remove.addEventListener("click", async () => {
        remove.disabled = true;
        try {
          if (await requestDeletion(`/documents/${encodeURIComponent(item.document_id)}`, "document")) {
            row.remove();
            status.textContent = t("deletion.accepted");
            document.dispatchEvent(new CustomEvent("draftwork:document-deleted", {
              detail: item.document_id,
            }));
            if (!list.hasChildNodes()) list.textContent = t("deletion.no_documents");
          }
        } catch (error) {
          status.textContent = error.message;
        } finally {
          remove.disabled = false;
        }
      });
      row.append(name, remove);
      list.append(row);
    }
    if (!list.hasChildNodes()) list.textContent = t("deletion.no_documents");
  } catch (_) {
    list.textContent = t("deletion.load_failed");
  }
}

export function mountAccountDeletion(host) {
  const section = profileSection(host, "deletion.account_section");
  const description = document.createElement("p");
  description.className = "account-profile-description";
  description.textContent = t("deletion.account_description");
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "auth-link account-profile-danger";
  remove.textContent = t("deletion.delete_account");
  const status = document.createElement("p");
  status.className = "account-profile-status";
  status.setAttribute("role", "status");
  section.append(description, remove, status);
  remove.addEventListener("click", async () => {
    remove.disabled = true;
    status.textContent = "";
    try {
      if (!(await requestDeletion("/me", "account"))) return;
      const clerk = await initClerk();
      await clerk?.signOut({ redirectUrl: "/" }).catch(() => {});
      window.location.assign("/");
    } catch (error) {
      status.textContent = error.message;
    } finally {
      remove.disabled = false;
    }
  });
}
