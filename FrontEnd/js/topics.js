import { state } from "./state.js";
import { applyContentDirection, t } from "./i18n.js";

export function initTopics() {
  document.getElementById("selectAllBtn").addEventListener("click", toggleSelectAll);
  for (const [id, expanded] of [["expandTopicsBtn", true], ["collapseTopicsBtn", false]]) {
    document.getElementById(id).addEventListener("click", () => {
      document.querySelectorAll("#sectionsTree .topic-disclosure").forEach((button) => {
        setExpanded(button, expanded);
      });
    });
  }
}

function setExpanded(button, expanded) {
  document.getElementById(button.getAttribute("aria-controls")).hidden = !expanded;
  button.setAttribute("aria-expanded", String(expanded));
}

function topicNumber(path) {
  if (path.length === 1) return `${path[0]}.`;
  if (path.length !== 3) return path.join(".");
  let letter = "";
  for (let n = path[2]; n > 0; n = Math.floor((n - 1) / 26)) {
    letter = String.fromCharCode(97 + (n - 1) % 26) + letter;
  }
  return `${letter}.`;
}

function setSelectAllLabel() {
  const btn = document.getElementById("selectAllBtn");
  const total = availableIds.length;
  btn.textContent = state.selectedChildren.size >= total && total > 0
    ? t("sections.unselect_all") : t("sections.select_all");
}

// Selection groups are keyed by their checkboxes, independent of visual depth.
let selectionGroups = new Map();
let availableIds = [];

export function showSectionsLoading() {
  hideSectionsError();
  document.getElementById("sectionsLoading").classList.add("show");
  document.getElementById("sectionsTree").innerHTML = "";
  document.getElementById("sectionsCount").textContent = "";
  document.getElementById("expandTopicsBtn").hidden = true;
  document.getElementById("collapseTopicsBtn").hidden = true;
}

export function hideSectionsLoading() {
  document.getElementById("sectionsLoading").classList.remove("show");
}

export function showSectionsError(message) {
  hideSectionsLoading();
  const panel = document.getElementById("sectionsError");
  document.getElementById("sectionsErrorMessage").textContent = message;
  panel.classList.add("show");
}

export function hideSectionsError() {
  document.getElementById("sectionsError")?.classList.remove("show");
}

function titleKey(title) {
  return title.trim().replace(/\s+/g, " ").toLowerCase();
}

function topicsForDisplay(data) {
  if (data.hierarchy_version === 3 && data.topics?.length) return data.topics;
  return (data.sections || []).map((section) => {
    const children = (section.subsections || []).map((sub) => ({
      title: sub.title || t("sections.title_unavailable"),
      child_ids: [sub.child_id],
      children: [],
    }));
    const visibleIds = new Set(children.flatMap((child) => child.child_ids));
    return {
      title: section.title || t("sections.title_unavailable"),
      child_ids: (section.child_ids || []).filter((id) => !visibleIds.has(id)),
      children,
    };
  });
}

function simplifyTopic(topic) {
  const childIds = new Set(topic.child_ids);
  const children = [];
  const title = titleKey(topic.title);
  const addChild = (child) => {
    if (titleKey(child.title) === title) {
      child.child_ids.forEach((id) => childIds.add(id));
      child.children.forEach(addChild);
    } else {
      children.push(simplifyTopic(child));
    }
  };
  topic.children.forEach(addChild);
  return { title: topic.title, childIds: [...childIds], children };
}

function topicIds(topic) {
  return [...topic.child_ids, ...topic.children.flatMap(topicIds)];
}

export function renderSectionsTree(data, { preserveSelection = false } = {}) {
  const tree = document.getElementById("sectionsTree");
  const previousSelection = preserveSelection ? new Set(state.selectedChildren) : new Set();
  const topics = topicsForDisplay(data);
  tree.replaceChildren();
  selectionGroups = new Map();
  availableIds = [...new Set(topics.flatMap(topicIds))];
  state.selectedChildren.clear();
  hideSectionsError();

  const selectAllBtn = document.getElementById("selectAllBtn");
  selectAllBtn.style.display = topics.length ? "" : "none";
  const displayTopics = topics.map(simplifyTopic);
  const hasBranches = displayTopics.some((topic) => topic.children.length);
  document.getElementById("expandTopicsBtn").hidden = !hasBranches;
  document.getElementById("collapseTopicsBtn").hidden = !hasBranches;
  if (!topics.length) {
    showSectionsError(t("sections.empty"));
    return false;
  }

  let disclosureIndex = 0;
  const renderTopic = (topic, parent, path) => {
    const node = document.createElement("div");
    node.className = "section-node";
    const heading = document.createElement("div");
    heading.className = "section-row";
    heading.dataset.topicLevel = Math.min(path.length, 3);
    const row = document.createElement("label");
    row.className = "topic-label";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.className = "topic-check";
    const label = document.createElement("span");
    label.className = "topic-name";
    label.textContent = topic.title;
    applyContentDirection(label, topic.title);
    const number = document.createElement("bdi");
    number.className = "topic-number";
    number.dir = "ltr";
    number.textContent = topicNumber(path);
    row.append(checkbox, number);
    if (path.length === 1) {
      const folder = document.createElement("span");
      folder.className = "topic-folder";
      folder.setAttribute("aria-hidden", "true");
      row.append(folder);
    }
    row.append(label);
    heading.append(row);
    node.append(heading);

    let descendantIds = [];
    if (topic.children.length) {
      const body = document.createElement("div");
      body.className = "subsection-list";
      body.hidden = true;
      const disclosure = document.createElement("button");
      const index = ++disclosureIndex;
      label.id = `topic-disclosure-label-${index}`;
      body.id = `topic-disclosure-body-${index}`;
      disclosure.type = "button";
      disclosure.className = "topic-disclosure";
      disclosure.setAttribute("aria-labelledby", label.id);
      disclosure.setAttribute("aria-controls", body.id);
      disclosure.setAttribute("aria-expanded", "false");
      disclosure.addEventListener("click", () => {
        setExpanded(disclosure, body.hidden);
      });
      heading.append(disclosure);
      descendantIds = topic.children.flatMap((child, i) => renderTopic(child, body, [...path, i + 1]));
      node.append(body);
    }
    const ids = [...new Set([...topic.childIds, ...descendantIds])];
    bindSelection(checkbox, ids);
    parent.append(node);
    return ids;
  };

  displayTopics.forEach((topic, i) => renderTopic(topic, tree, [i + 1]));
  availableIds.forEach((id) => {
    if (previousSelection.has(id)) state.selectedChildren.add(id);
  });
  refreshSelection();
  hideSectionsLoading();
  return true;
}

function bindSelection(checkbox, ids) {
  selectionGroups.set(checkbox, ids);
  checkbox.addEventListener("change", () => {
    for (const id of ids) {
      if (checkbox.checked) state.selectedChildren.add(id);
      else state.selectedChildren.delete(id);
    }
    refreshSelection();
  });
}

function refreshSelection() {
  for (const [checkbox, ids] of selectionGroups) {
    const count = ids.filter((id) => state.selectedChildren.has(id)).length;
    checkbox.disabled = ids.length === 0;
    checkbox.checked = count > 0 && count === ids.length;
    checkbox.indeterminate = count > 0 && count < ids.length;
  }
  updateSectionsCount();
}

function toggleSelectAll() {
  if (!document.getElementById("sectionsTree").children.length) return;
  const select = state.selectedChildren.size < availableIds.length;
  state.selectedChildren.clear();
  if (select) availableIds.forEach((id) => state.selectedChildren.add(id));
  refreshSelection();
}

function updateSectionsCount() {
  document.getElementById("sectionsCount").textContent =
    t("sections.selected", { n: state.selectedChildren.size });
  setSelectAllLabel();
}

document.addEventListener("draftwork:language-changed", () => {
  if (document.getElementById("sectionsTree")?.children.length) updateSectionsCount();
});
