const destinations = new Set([
  "/", "/index.html", "/eval.html", "/evaluation", "/evaluation/",
  "/evaluation/index.html", "/evaluation/overview.html", "/evaluation/pipeline.html",
  "/evaluation/reports.html", "/evaluation/benchmarks.html",
]);

export function safeDestination(value) {
  if (!value?.startsWith("/") || value.startsWith("//") || /[\\\u0000-\u0020]/.test(value)) return "/";
  const url = new URL(value, window.location.origin);
  if (url.origin !== window.location.origin || !destinations.has(url.pathname)) return "/";
  return (url.pathname === "/evaluation" ? "/evaluation/" : url.pathname) + url.search + url.hash;
}

export function requestedDestination() {
  return safeDestination(new URLSearchParams(window.location.search).get("redirect_url"));
}

export function destinationLink(page, destination) {
  return page + "?" + new URLSearchParams({ redirect_url: safeDestination(destination) });
}

export function isDashboardDestination(destination) {
  return destination.startsWith("/evaluation") || destination.split(/[?#]/)[0] === "/eval.html";
}
