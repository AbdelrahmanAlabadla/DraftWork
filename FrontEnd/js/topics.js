import { state } from "./state.js";
import { applyContentDirection, t } from "./i18n.js";

export function initTopics() {
  document.getElementById("selectAllBtn").addEventListener("click", toggleSelectAll);
}

function setSelectAllLabel() {
  const btn = document.getElementById("selectAllBtn");
  const total = countAllCheckboxes();
  btn.textContent = state.selectedChildren.size >= total && total > 0
    ? t("sections.unselect_all") : t("sections.select_all");
}

function countAllCheckboxes() {
  return document.querySelectorAll(".child-check").length +
    [...document.querySelectorAll(".section-check")].filter(
      (s) => !document.querySelectorAll(`.child-check[data-section="${s.dataset.section}"]`).length
    ).length;
}

export function showSectionsLoading() {
  hideSectionsError();
  document.getElementById("sectionsLoading").classList.add("show");
  document.getElementById("sectionsTree").innerHTML = "";
  document.getElementById("sectionsCount").textContent = "";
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

export function renderSectionsTree(data, { preserveSelection = false } = {}) {
  const tree = document.getElementById("sectionsTree");
  const previousSelection = preserveSelection ? new Set(state.selectedChildren) : new Set();
  tree.innerHTML = "";
  state.selectedChildren.clear();
  hideSectionsError();

  if (data.hierarchy_version === 3 && data.topics?.length) {
    const renderTopic = (topic, parent) => {
      const node = document.createElement("div");
      node.className = "section-node";
      const row = document.createElement("label");
      row.className = "section-row";
      const toggle = document.createElement("input");
      toggle.type = "checkbox";
      toggle.className = "topic-check";
      row.append(toggle);
      const label = document.createElement("span");
      label.textContent = topic.title;
      applyContentDirection(label, topic.title);
      row.append(label);
      node.append(row);
      const body = document.createElement("div");
      body.className = "subsection-list";
      for (const [index, id] of topic.child_ids.entries()) {
        const owned = document.createElement("label");
        owned.className = "subsection-row";
        const box = document.createElement("input");
        box.type = "checkbox";
        box.className = "child-check";
        box.dataset.child = id;
        box.checked = previousSelection.has(id);
        if (box.checked) state.selectedChildren.add(id);
        owned.append(box, `${topic.title} (${index + 1})`);
        body.append(owned);
      }
      for (const child of topic.children) renderTopic(child, body);
      node.append(body);
      parent.append(node);
    };
    for (const topic of data.topics) renderTopic(topic, tree);
    tree.querySelectorAll(".topic-check, .child-check").forEach((box) => {
      box.addEventListener("change", () => {
        const leaves = box.classList.contains("child-check")
          ? [box] : box.closest(".section-node").querySelectorAll(".child-check");
        for (const leaf of leaves) {
          leaf.checked = box.checked;
          if (leaf.checked) state.selectedChildren.add(leaf.dataset.child);
          else state.selectedChildren.delete(leaf.dataset.child);
        }
        refreshTopicState(tree);
        updateSectionsCount();
      });
    });
    document.getElementById("selectAllBtn").style.display = "";
    refreshTopicState(tree);
    hideSectionsLoading();
    updateSectionsCount();
    return true;
  }

  const sections = data.sections || [];
  const selectAllBtn = document.getElementById("selectAllBtn");
  if (selectAllBtn) selectAllBtn.style.display = sections.length ? "" : "none";

  if (!sections.length) {
    showSectionsError(t("sections.empty"));
    return false;
  }

  const frag = document.createDocumentFragment();
  sections.forEach((section, si) => {
    const subs = section.subsections || [];
    const node = document.createElement("div");
    node.className = "section-node";

    const srow = document.createElement("label");
    srow.className = "section-row";
    const sbox = document.createElement("input");
    sbox.type = "checkbox";
    sbox.className = "section-check";
    sbox.dataset.section = String(si);
    sbox.checked = false;
    sbox.dataset.childIds = (section.child_ids || []).join(",");
    srow.appendChild(sbox);
    const stitle = document.createElement("span");
    stitle.className = "section-title";
    stitle.textContent = section.title || t("sections.title_unavailable");
    applyContentDirection(stitle, stitle.textContent);
    srow.appendChild(stitle);
    node.appendChild(srow);

    const slist = document.createElement("div");
    slist.className = "subsection-list";
    subs.forEach((sub) => {
      const lrow = document.createElement("label");
      lrow.className = "subsection-row";
      const cbox = document.createElement("input");
      cbox.type = "checkbox";
      cbox.className = "child-check";
      cbox.dataset.child = sub.child_id;
      cbox.dataset.section = String(si);
      cbox.checked = previousSelection.has(String(sub.child_id));
      if (cbox.checked) state.selectedChildren.add(String(sub.child_id));
      lrow.appendChild(cbox);
      const ctitle = document.createElement("span");
      ctitle.className = "subsection-title";
      ctitle.textContent = sub.title || t("sections.title_unavailable");
      applyContentDirection(ctitle, ctitle.textContent);
      lrow.appendChild(ctitle);
      slist.appendChild(lrow);
    });
    node.appendChild(slist);
    frag.appendChild(node);
  });
  tree.appendChild(frag);

  tree.querySelectorAll(".section-check").forEach((box) => {
    box.addEventListener("change", () => {
      const si = box.dataset.section;
      const cbs = tree.querySelectorAll(`.child-check[data-section="${si}"]`);
      if (cbs.length) {
        cbs.forEach((cb) => {
          cb.checked = box.checked;
          if (box.checked) state.selectedChildren.add(cb.dataset.child);
          else state.selectedChildren.delete(cb.dataset.child);
        });
      } else if (box.dataset.childIds) {
        box.dataset.childIds.split(",").forEach((id) => {
          if (!id) return;
          if (box.checked) state.selectedChildren.add(id);
          else state.selectedChildren.delete(id);
        });
      }
      refreshSectionState(tree, si);
      updateSectionsCount();
    });
  });

  tree.querySelectorAll(".child-check").forEach((cb) => {
    cb.addEventListener("change", () => {
      if (cb.checked) state.selectedChildren.add(cb.dataset.child);
      else state.selectedChildren.delete(cb.dataset.child);
      refreshSectionState(tree, cb.dataset.section);
      updateSectionsCount();
    });
  });

  tree.querySelectorAll(".section-check").forEach((box) => {
    const childIds = (box.dataset.childIds || "").split(",").filter(Boolean);
    const visibleChildren = tree.querySelectorAll(
      `.child-check[data-section="${box.dataset.section}"]`
    );
    if (!visibleChildren.length && childIds.length &&
        childIds.every((id) => previousSelection.has(id))) {
      box.checked = true;
      childIds.forEach((id) => state.selectedChildren.add(id));
    }
    refreshSectionState(tree, box.dataset.section);
  });

  hideSectionsLoading();
  updateSectionsCount();
  return true;
}

function refreshTopicState(tree) {
  tree.querySelectorAll(".topic-check").forEach((box) => {
    const leaves = [...box.closest(".section-node").querySelectorAll(".child-check")];
    const checked = leaves.filter((leaf) => leaf.checked).length;
    box.disabled = leaves.length === 0;
    box.checked = leaves.length > 0 && checked === leaves.length;
    box.indeterminate = checked > 0 && checked < leaves.length;
  });
}

function refreshSectionState(tree, si) {
  const sbox = tree.querySelector(`.section-check[data-section="${si}"]`);
  const cbs = tree.querySelectorAll(`.child-check[data-section="${si}"]`);
  // Sections without visible subsections are selected via child_ids directly.
  if (!cbs.length) return;
  const checked = [...cbs].filter((cb) => cb.checked).length;
  sbox.checked = checked === cbs.length;
  sbox.indeterminate = checked > 0 && checked < cbs.length;
}

function toggleSelectAll() {
  const total = countAllCheckboxes();
  applySelectAll(!(total > 0 && state.selectedChildren.size >= total));
}

function applySelectAll(select) {
  const tree = document.getElementById("sectionsTree");
  if (!tree || !tree.children.length) return;
  tree.querySelectorAll(".child-check").forEach((cb) => {
    cb.checked = select;
    if (select) state.selectedChildren.add(cb.dataset.child);
    else state.selectedChildren.delete(cb.dataset.child);
  });
  tree.querySelectorAll(".section-check").forEach((sbox) => {
    sbox.checked = select;
    (sbox.dataset.childIds || "").split(",").forEach((id) => {
      if (!id) return;
      if (select) state.selectedChildren.add(id);
      else state.selectedChildren.delete(id);
    });
    refreshSectionState(tree, sbox.dataset.section);
  });
  refreshTopicState(tree);
  updateSectionsCount();
}

function updateSectionsCount() {
  document.getElementById("sectionsCount").textContent =
    t("sections.selected", { n: state.selectedChildren.size });
  setSelectAllLabel();
}

document.addEventListener("draftwork:language-changed", () => {
  if (document.getElementById("sectionsTree")?.children.length) updateSectionsCount();
});
