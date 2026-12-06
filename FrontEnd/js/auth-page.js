import { initClerk } from "./auth.js";
import { destinationLink, requestedDestination } from "./auth-destination.js";
import { initI18n, t } from "./i18n.js";

initI18n();
document.title = t(`account.${document.body.dataset.authPage}_title`) + " · DraftWork";
const target = document.getElementById("clerkAuth");
const loading = document.getElementById("authLoading");
const destination = requestedDestination();
const redirectUrl = destinationLink("/legal-accept.html", destination);
const signInUrl = destinationLink("/sign-in.html", destination);
const signUpUrl = destinationLink("/sign-up.html", destination);
document.addEventListener("draftwork:language-changed", () => location.reload());
const clerkAppearance = {
  variables: {
    colorPrimary: "#f36e15",
    colorPrimaryForeground: "#19120d",
    colorBackground: "#1c1f22",
    colorInput: "#23272b",
    colorInputForeground: "#f3f4f6",
    colorForeground: "#f3f4f6",
    colorMutedForeground: "#c0c4ca",
    borderRadius: "10px",
  },
  elements: {
    cardBox: { width: "100%", boxShadow: "none", border: "0" },
    card: { width: "100%", boxShadow: "none", padding: "0", background: "transparent" },
    headerTitle: { display: "none" },
    headerSubtitle: { display: "none" },
    formFieldLabel: { color: "#ffffff" },
    formFieldInputShowPasswordButton: { color: "#ffffff" },
    formFieldAction: {
      color: "#ff8a3d",
      textDecoration: "underline",
      textUnderlineOffset: "3px",
    },
    formFieldHintText: { color: "#ffffff" },
    identityPreviewText: { color: "#ffffff" },
    identityPreviewEditButton: { color: "#ffffff" },
    badge: {
      backgroundColor: "#f36e15",
      borderColor: "#f36e15",
      color: "#ffffff",
      fontWeight: "700",
    },
    dividerText: { color: "#ffffff" },
    socialButtonsBlockButton: {
      minHeight: "42px",
      backgroundColor: "#282c31",
      borderColor: "#4a5058",
      color: "#f3f4f6",
    },
    socialButtonsBlockButtonText: { color: "#f3f4f6", fontWeight: "600" },
    formButtonPrimary: { minHeight: "42px", fontWeight: "700" },
    footer: { background: "transparent" },
    footerActionText: { color: "#d7d9dd" },
    footerActionLink: { color: "#ff8a3d", fontWeight: "700" },
  },
};
let clerk = null;
try {
  clerk = await initClerk();
} catch (error) {
  if (loading) loading.hidden = true;
  if (target) {
    target.classList.add("auth-error");
    target.textContent = error.message || t("account.unavailable");
  }
}
if (!clerk || !target) {
  if (loading) loading.hidden = true;
  if (target && !target.textContent) target.textContent = t("account.unavailable");
} else if (clerk.isSignedIn) {
  // Already signed in: returning users go straight to their destination. The
  // consent gate is enforced by accountConfirmations() on protected actions and
  // by SessionMiddleware on dashboard pages, so the extra hop only flashed the
  // (already accepted) consent form.
  window.location.replace(destination);
} else if (document.body.dataset.authPage === "signup") {
  if (loading) loading.hidden = true;
  clerk.mountSignUp(target, {
    signInUrl,
    routing: "hash",
    signInForceRedirectUrl: destination,
    forceRedirectUrl: redirectUrl,
    appearance: clerkAppearance,
  });
} else {
  if (loading) loading.hidden = true;
  clerk.mountSignIn(target, {
    signUpUrl,
    routing: "hash",
    signUpForceRedirectUrl: redirectUrl,
    forceRedirectUrl: destination,
    appearance: clerkAppearance,
  });
}
