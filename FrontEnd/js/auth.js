import { rateLimitMessage, t, uiLanguage } from "./i18n.js";
import { destinationLink, safeDestination } from "./auth-destination.js";
import { mountAccountDeletion, mountDocuments } from "./data-lifecycle.js";

const AUTH_CONFIG_URL = "/api/v1/auth/config";
const ACCOUNT_APPEARANCE = {
  variables: {
    colorBackground: "var(--surface)",
    colorNeutral: "var(--text)",
    colorForeground: "var(--text)",
    colorMutedForeground: "var(--muted)",
    colorBorder: "var(--border)",
    colorInput: "var(--surface2)",
    colorInputForeground: "var(--text)",
    colorPrimary: "var(--accent)",
    colorPrimaryForeground: "var(--bg)",
    colorDanger: "var(--danger)",
    fontFamily: "inherit",
    borderRadius: "10px",
  },
};
let clerkPromise = null;
let lastClaimedSessionId = null;

function loadScript(src, attributes = {}) {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = src;
    script.async = true;
    script.crossOrigin = "anonymous";
    Object.entries(attributes).forEach(([name, value]) => script.setAttribute(name, value));
    script.onload = resolve;
    script.onerror = () => reject(new Error(`Could not load ${src}`));
    document.head.appendChild(script);
  });
}

function frontendDomain(publishableKey) {
  const encoded = publishableKey.split("_")[2];
  if (!encoded) throw new Error("Invalid Clerk publishable key");
  return atob(encoded).slice(0, -1);
}

export async function initClerk() {
  if (clerkPromise) return clerkPromise;
  clerkPromise = (async () => {
    const response = await fetch(AUTH_CONFIG_URL, { credentials: "same-origin" });
    if (!response.ok) throw new Error(rateLimitMessage(response) || t("account.unavailable"));
    const config = await response.json();
    if (!config.enabled || !config.publishable_key) return null;

    const domain = config.frontend_api_url || frontendDomain(config.publishable_key);
    const origin = domain.startsWith("http") ? domain : `https://${domain}`;
    await loadScript(`${origin}/npm/@clerk/ui@1/dist/ui.browser.js`);
    await loadScript(
      `${origin}/npm/@clerk/clerk-js@6/dist/clerk.browser.js`,
      { "data-clerk-publishable-key": config.publishable_key }
    );
    const localization = uiLanguage() === "ar"
      ? (await import("/vendor/clerk/ar-SA.mjs")).arSA : undefined;
    await window.Clerk.load({
      ui: { ClerkUI: window.__internal_ClerkUICtor },
      localization,
      telemetry: false,
      signInUrl: "/sign-in.html",
      signUpUrl: "/sign-up.html",
      afterSignOutUrl: "/",
    });
    return window.Clerk;
  })().catch(error => {
    clerkPromise = null;
    throw error;
  });
  return clerkPromise;
}

export async function authHeaders(headers = {}) {
  try {
    const clerk = await initClerk();
    const token = clerk?.session ? await clerk.session.getToken() : null;
    return token ? { ...headers, Authorization: `Bearer ${token}` } : { ...headers };
  } catch (_) {
    return { ...headers };
  }
}

export async function claimSession() {
  const clerk = await initClerk();
  if (!clerk?.isSignedIn || !clerk.session) return false;
  if (lastClaimedSessionId === clerk.session.id) return true;
  const response = await fetch("/api/v1/auth/claim", {
    method: "POST",
    headers: await authHeaders(),
    credentials: "same-origin",
  });
  if (!response.ok) throw new Error(rateLimitMessage(response) || t("account.unavailable"));
  lastClaimedSessionId = clerk.session.id;
  return true;
}

export async function signOut() {
  const clerk = await initClerk();
  if (!clerk?.isSignedIn) return;
  await fetch("/api/v1/auth/logout", {
    method: "POST",
    headers: await authHeaders(),
    credentials: "same-origin",
  });
  await clerk.signOut({ redirectUrl: "/" });
}

function renderNavigation(clerk) {
  const signedOut = document.getElementById("authSignedOut");
  const signedIn = document.getElementById("authSignedIn");
  if (!signedOut || !signedIn) return;
  signedOut.hidden = Boolean(clerk?.isSignedIn);
  signedIn.hidden = !clerk?.isSignedIn;
  const mount = document.getElementById("clerkUserButton");
  if (clerk?.isSignedIn && mount && !mount.childElementCount) {
    clerk.mountUserButton(mount, {
      afterSignOutUrl: "/",
      appearance: ACCOUNT_APPEARANCE,
      userProfileProps: {
        appearance: {
          ...ACCOUNT_APPEARANCE,
          elements: { profileSection__danger: { display: "none" } },
        },
        customPages: [
          { label: "account" },
          { label: "security" },
          accountPage("draftwork-documents", t("deletion.documents_section"), "▤", mountDocuments),
          accountPage("draftwork-delete-account", t("deletion.account_section"), "×", mountAccountDeletion),
        ],
      },
      customMenuItems: [
        { label: "manageAccount" },
        {
          label: t("account.my_exams"),
          onClick: () => {
            document.dispatchEvent(new CustomEvent("draftwork:open-my-exams"));
          },
          mountIcon: (element) => { element.textContent = "📄"; },
          unmountIcon: (element) => { if (element) element.textContent = ""; },
        },
        { label: "signOut" },
      ],
    });
  }
}

function accountPage(url, label, icon, mount) {
  return {
    url,
    label,
    mountIcon: (host) => { host.textContent = icon; },
    unmountIcon: (host) => { host.textContent = ""; },
    mount,
    unmount: (host) => host.replaceChildren(),
  };
}

export async function initAuthNavigation() {
  const signIn = document.querySelector("#authSignedOut a");
  if (signIn) signIn.addEventListener("click", () => {
    signIn.href = destinationLink("/sign-in.html", safeDestination(location.pathname + location.search + location.hash));
  });
  let clerk;
  try {
    clerk = await initClerk();
  } catch (_) {
    renderNavigation(null);
    return;
  }
  renderNavigation(clerk);
  if (!clerk) return;
  let wasSignedIn = Boolean(clerk.isSignedIn);
  if (clerk.isSignedIn) await claimSession().catch(() => {});
  const dashboard = document.getElementById("dashboardLink");
  let permissionCheck = 0;
  async function updateDashboardLink() {
    if (!dashboard) return;
    dashboard.hidden = true;
    const check = ++permissionCheck;
    const sessionId = clerk.session?.id;
    if (!clerk.isSignedIn || !sessionId) return;
    const response = await fetch("/api/v1/evaluation/access", {
      credentials: "same-origin", headers: await authHeaders(),
    }).catch(() => null);
    if (check === permissionCheck && sessionId === clerk.session?.id) dashboard.hidden = !response?.ok;
  }
  await updateDashboardLink();
  clerk.addListener(async () => {
    const signedIn = Boolean(clerk.isSignedIn);
    const signedOut = wasSignedIn && !signedIn;
    wasSignedIn = signedIn;
    renderNavigation(clerk);
    const dashboardUpdate = updateDashboardLink();
    if (signedOut) {
      lastClaimedSessionId = null;
      await fetch("/api/v1/auth/session/reset", {
        method: "POST",
        credentials: "same-origin",
        keepalive: true,
      }).catch(() => {});
    }
    if (signedIn) await claimSession().catch(() => {});
    await dashboardUpdate;
  });
}
