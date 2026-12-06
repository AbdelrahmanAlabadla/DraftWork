import { ApiError, apiGet } from "./api.js";
import { authState, errorState, kpi, loadingState, mountHeader, notice, panel, setFreshness } from "./components.js";
import { COLORS, lineChart } from "./charts.js";
import { num } from "./utils.js";

const categories = [
  ["rate_limited", "Rate-limit violations", COLORS.warning, "Enforced API rate-limit rejections."],
  ["auth_failed", "Failed authentication", COLORS.danger, "Backend credential rejections, including expired sessions and invalid webhook signatures. Clerk password attempts are outside this feed."],
  ["authorization_denied", "Unauthorized access", COLORS.info, "Confirmed administrator authorization and origin denials."],
];
const body = document.getElementById("pageBody");
const period = document.getElementById("windowSelect");
let revision = 0;

async function load() {
  const current = ++revision;
  body.innerHTML = loadingState();
  setFreshness({ loading: true });
  try {
    const data = await apiGet("/security", { window: period.value });
    if (current !== revision) return;
    const warning = data.coverage.degraded || data.coverage.dropped
      ? notice("Security monitoring is incomplete. Some events could not be written or are awaiting delivery.", "warn")
      : data.coverage.pending ? notice("Recent events are waiting to be recorded.") : "";
    const format = new Intl.DateTimeFormat(undefined, {
      ...(data.window === "24h" ? { hour: "2-digit", minute: "2-digit" } : { month: "short", day: "numeric" }),
      timeZone: "UTC",
    });
    const series = categories.map(([key, name, color]) => ({
      name, color, values: data.activity.map(point => point[key]),
    }));
    body.innerHTML = `${warning}<div class="grid grid-4">
      ${kpi({ label: "Total security events", value: num(data.totals.total), hint: "Sum of the three recorded categories in the selected period." })}
      ${categories.map(([key, label, , hint]) => kpi({ label, value: num(data.totals[key]), hint })).join("")}
    </div>${panel({ title: "Security activity", subtitle: "UTC · recorded events after monitoring was enabled",
      body: lineChart({ labels: data.activity.map(point => format.format(new Date(point.at))), series }) })}`;
    setFreshness({ fetchedAt: data.generated_at });
  } catch (error) {
    if (current !== revision) return;
    body.innerHTML = error instanceof ApiError && error.isAuth ? authState() : errorState(error.message);
    setFreshness();
  }
}

mountHeader("security", { onRefresh: load });
period.addEventListener("change", load);
load();
