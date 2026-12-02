import { initI18n, uiLanguage } from "./i18n.js";

function showLanguage() {
  const heading = document.querySelector("h1[data-i18n]");
  if (heading) document.title = heading.textContent + " · DraftWork";
  for (const article of document.querySelectorAll("[data-legal-locale]")) {
    article.hidden = article.lang !== uiLanguage();
    if (!article.hidden) document.title = article.querySelector("h1").textContent + " · DraftWork";
  }
}
document.addEventListener("draftwork:language-changed", showLanguage);
initI18n();
