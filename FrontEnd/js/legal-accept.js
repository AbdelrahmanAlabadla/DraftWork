import { initClerk } from "./auth.js";
import { getJSON } from "./api.js";
import { saveConfirmation } from "./account-confirmations.js";
import { destinationLink, isDashboardDestination, requestedDestination } from "./auth-destination.js";
import { initI18n, localizedError, t } from "./i18n.js";

initI18n();
function updateTitle() { document.title = t("account.legal_title") + " · DraftWork"; }
updateTitle();
document.addEventListener("draftwork:language-changed", updateTitle);
const destination = requestedDestination();
const form = document.querySelector("#legalConsent");
const status = document.querySelector("#legalStatus");
const gate = document.querySelector("#legalGate");
const submit = form.querySelector("button[type=submit]");
const checkboxes = [...form.querySelectorAll("input[type=checkbox]")];
let ready = false;
let submitting = false;

function updateContinue() {
  submit.disabled = !ready || submitting || !checkboxes.every((checkbox) => checkbox.checked);
}

form.addEventListener("change", updateContinue);
status.textContent = t("account.loading");
document.querySelector("#legalSignIn").href = destinationLink("/sign-in.html", destination);

async function resume() {
  if (isDashboardDestination(destination)) {
    const access = await fetch(destination, {
      method: "HEAD", credentials: "same-origin", redirect: "manual", cache: "no-store",
    });
    if (access.status === 403) {
      window.location.replace("/access-denied.html");
      return;
    }
    if (!access.ok) {
      throw new Error(t("account.dashboard_session"));
    }
  }
  window.location.replace(destination);
}

try {
  const clerk = await initClerk();
  if (!clerk?.isSignedIn) {
    form.hidden = true;
    status.textContent = t("account.sign_in_required");
    document.querySelector("#legalSignIn").hidden = false;
  } else {
    const state = await getJSON("/me/confirmations");
    if (!state.ok) throw new Error(localizedError(state.data.detail, "account.unavailable"));
    if (state.data.legal_accepted) await resume();
    else {
      // Reveal the consent UI only once the server-confirmed state says it is
      // required, so accepted users never see the form flash before the redirect.
      gate.hidden = false;
      status.textContent = "";
      form.addEventListener("submit", async (event) => {
        event.preventDefault();
        if (submit.disabled) return;
        submitting = true;
        updateContinue();
        try {
          await saveConfirmation({
            kind: "legal", version: state.data.terms_version,
            privacy_version: state.data.privacy_version,
          });
          await resume();
        } catch (error) {
          status.textContent = error.message;
          submitting = false;
          updateContinue();
        }
      });
      ready = true;
      updateContinue();
    }
  }
} catch (error) {
  status.textContent = error.message || t("account.unavailable");
}
