import { getJSON, postJSON } from "./api.js";
import { initClerk } from "./auth.js";
import { destinationLink } from "./auth-destination.js";
import { localizedError, t } from "./i18n.js";

export async function accountConfirmations(destination) {
  if (!(await initClerk())?.isSignedIn) {
    window.location.assign(destinationLink("/sign-in.html", destination));
    return null;
  }
  const result = await getJSON("/me/confirmations");
  if (!result.ok) throw new Error(localizedError(result.data.detail, "account.unavailable"));
  if (!result.data.legal_accepted) {
    window.location.assign(destinationLink("/legal-accept.html", destination));
    return null;
  }
  return result.data;
}

export async function saveConfirmation(body) {
  const result = await postJSON("/me/confirmations", body);
  if (!result.ok) throw new Error(localizedError(result.data.detail,
    result.status === 409 ? "account.version_changed" : "account.unavailable"));
  return result.data;
}

export function askConfirmation(kind) {
  return new Promise((resolve) => {
    const dialog = document.createElement("dialog");
    dialog.className = "account-dialog";
    dialog.setAttribute("aria-labelledby", "confirmation-title");
    dialog.setAttribute("aria-describedby", "confirmation-text");
    const heading = document.createElement("h2");
    heading.id = "confirmation-title";
    heading.textContent = t(`account.${kind}_title`);
    const text = document.createElement("p");
    text.id = "confirmation-text";
    text.textContent = t(`account.${kind}_text`);
    const form = document.createElement("form");
    form.method = "dialog";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    if (kind === "ai") {
      const label = document.createElement("label");
      label.append(checkbox, document.createTextNode(t("account.ai_hide")));
      form.append(label);
    }
    const actions = document.createElement("div");
    actions.className = "account-dialog-actions";
    for (const [value, label] of [["cancel", "account.cancel"], ["accept", `account.${kind}_agree`]]) {
      const button = document.createElement("button");
      button.type = "submit";
      button.value = value;
      button.className = value === "accept" ? "generate-btn" : "copy-btn";
      button.textContent = t(label);
      if (value === "cancel") button.autofocus = true;
      actions.append(button);
    }
    form.append(actions);
    dialog.append(heading, text, form);
    function finish(accepted) {
      dialog.close();
      dialog.remove();
      resolve(accepted ? { suppress: checkbox.checked } : null);
    }
    // Settle during the dismissal event so a new selection cannot be dropped
    // while the browser is still waiting to dispatch its queued close event.
    dialog.addEventListener("cancel", (event) => {
      event.preventDefault();
      finish(false);
    });
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      finish(event.submitter?.value === "accept");
    });
    document.body.append(dialog);
    dialog.showModal();
  });
}
