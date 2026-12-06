// Show a recovery message if the main module has not booted within five seconds.
window.addEventListener("error", function () {}, true);
setTimeout(function () {
  if (!window.__dwBooted) {
    const banner = document.createElement("div");
    banner.style.cssText =
      "position:fixed;bottom:16px;left:50%;transform:translateX(-50%);" +
      "background:#3a1010;color:#ff9a9a;border:1px solid #ff4d4d;" +
      "padding:12px 18px;border-radius:8px;font-family:monospace;font-size:13px;z-index:999;";
    banner.textContent =
      "UI failed to start. Run the server (python run.py) and open http://127.0.0.1:8000/";
    document.body.appendChild(banner);
  }
}, 5000);
