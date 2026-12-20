const main = document.querySelector("#main");
const profileDialog = document.querySelector("#profiles");
const profileLink = document.querySelector("#reviewer-link");
const notice = document.querySelector("#notice");
const saveBar = document.querySelector("#save-bar");
const saveMessage = document.querySelector("#save-message");
const retrySave = document.querySelector("#retry-save");
const reloadProgress = document.querySelector("#reload-progress");
const storagePrefix = `claim-review/${study.questionnaire_id}/`;
const progressKey = id => storagePrefix + id;
const previousKey = id => storagePrefix + "previous/" + id;
const blank = () => ({ index: 0, view: "home", cases: {} });
const pageBlank = () => ({ sideConfirmed: false, viewedFull: false, completed: false, edits: {}, afterFull: [] });
const sessions = new Map();
let reviewer = null;
let state = blank();
let noticeTimer;
let importRequest = 0;

function notify(message, persistent = false) {
  clearTimeout(noticeTimer);
  notice.textContent = message;
  notice.hidden = false;
  if (!persistent) noticeTimer = setTimeout(() => { notice.hidden = true; }, 4200);
}

function showSaveStatus(message = "") {
  const session = sessions.get(reviewer);
  const problem = session?.problem;
  const recovered = session?.recovered;
  retrySave.hidden = problem !== "unavailable";
  reloadProgress.hidden = problem !== "changed";
  if (!message) {
    if (problem === "unavailable") {
      message = "最新进度尚未保存。请重试保存或下载进度备份。";
    } else if (problem === "changed") {
      message = session.dirty
        ? "本地进度已在其他标签页更新。此页有未保存的修改，请先备份，再读取已保存进度。"
        : "本地进度已在其他标签页更新。填写前请读取已保存进度。";
    } else if (recovered) {
      message = "已从上一份本地记录恢复进度，请核对最近的修改。";
    } else if (session?.savedAt) {
      const time = new Date(session.savedAt).toLocaleTimeString("zh-CN", { hour12: false });
      message = `已自动保存到此浏览器 · ${time}`;
    } else if (session) {
      message = "已恢复本地进度";
    }
  }
  saveBar.hidden = !message;
  saveBar.toggleAttribute("data-warning", !!(problem || recovered || (!session && message)));
  if (saveMessage.textContent !== message) saveMessage.textContent = message;
}

function rememberReviewer() {
  try {
    sessionStorage.setItem(progressKey("active"), reviewer);
  } catch {
    // Browser-wide selection still works if per-tab storage is disabled.
  }
  try {
    localStorage.setItem(progressKey("active"), reviewer);
  } catch {
    // The reviewer can still select a saved profile if this convenience pointer cannot be written.
  }
}

function decodeSnapshot(raw) {
  const parsed = JSON.parse(raw);
  if (parsed?.snapshot_version === 1) {
    if (!Number.isFinite(Date.parse(parsed.saved_at))) throw new Error("本地保存时间无效。");
    return { state: checkedState(parsed.state), savedAt: parsed.saved_at };
  }
  return { state: checkedState(parsed), savedAt: null };
}

function readProgress(id) {
  let base;
  let previous;
  try {
    base = localStorage.getItem(progressKey(id));
    previous = localStorage.getItem(previousKey(id));
  } catch {
    return { storageUnavailable: true };
  }
  for (const raw of [base, previous]) {
    if (raw === null) continue;
    try {
      return { ...decodeSnapshot(raw), base, knownGood: raw, recovered: raw !== base };
    } catch {
      // A valid previous snapshot can recover an unreadable current snapshot.
    }
  }
  return { base, damaged: base !== null || previous !== null };
}

function save() {
  const session = sessions.get(reviewer);
  if (!session) return false;
  session.dirty = true;
  try {
    const primary = progressKey(reviewer);
    const current = localStorage.getItem(primary);
    if (current !== (session.base ?? null)) {
      session.problem = "changed";
      showSaveStatus();
      return false;
    }
    const savedAt = new Date().toISOString();
    const raw = JSON.stringify({ snapshot_version: 1, saved_at: savedAt, state });
    localStorage.setItem(primary, raw);
    const previous = session.knownGood;
    Object.assign(session, { base: raw, knownGood: raw, savedAt, recovered: false, dirty: false, problem: null });
    if (previous) {
      try {
        localStorage.setItem(previousKey(reviewer), previous);
      } catch {
        // A failed recovery copy does not invalidate the successfully written primary record.
      }
    }
    rememberReviewer();
  } catch {
    session.problem = "unavailable";
    showSaveStatus();
    return false;
  }
  showSaveStatus();
  return true;
}

function pageState(caseData) {
  return state.cases[caseData.id] ?? pageBlank();
}

function answer(item, page, field) {
  const edits = page.edits[item.id];
  return edits && Object.hasOwn(edits, field) ? edits[field] : item.prefill[field];
}

function ratingsFor(item, page) {
  const ratings = Object.fromEntries(fieldNames.map(field => [field, answer(item, page, field)]));
  if (!evaluatesValue(ratings)) ratings.value_tier = null;
  if (!evaluatesCorrectness(ratings)) ratings.correctness = null;
  return ratings;
}

function requiredSideFields(ratings) {
  return evaluatesValue(ratings) ? sideFields : sideFields.filter(field => field !== "value_tier");
}

function completedCount() {
  return study.cases.reduce((total, entry) => total + (pageState(entry).completed ? entry.items.length : 0), 0);
}

function checkedState(input) {
  if (!input || !Number.isInteger(input.index) || input.index < 0 || input.index >= study.cases.length ||
      !input.cases || typeof input.cases !== "object" || Array.isArray(input.cases)) {
    throw new Error("进度文件的结构无效。");
  }
  const view = Object.hasOwn(input, "view") ? input.view : "home";
  if (!["home", "side", "full"].includes(view)) throw new Error("进度文件包含无效的视图。");
  const result = { index: input.index, view, cases: {} };
  for (const entry of study.cases) {
    if (!Object.hasOwn(input.cases, entry.id)) continue;
    const page = input.cases[entry.id];
    if (!page || !["sideConfirmed", "viewedFull", "completed"].every(key => typeof page[key] === "boolean") ||
        !page.edits || typeof page.edits !== "object" || Array.isArray(page.edits) || !Array.isArray(page.afterFull)) {
      throw new Error("进度文件包含无效的对话记录。");
    }
    const ids = new Set(entry.items.map(item => item.id));
    const edits = {};
    for (const [id, labels] of Object.entries(page.edits)) {
      if (!ids.has(id) || !labels || typeof labels !== "object" || Array.isArray(labels) ||
          !Object.entries(labels).every(([field, value]) => validEdit(field, value))) {
        throw new Error("进度文件包含无效的题号或评级。");
      }
      edits[id] = labels;
    }
    const ratings = entry.items.map(item => ratingsFor(item, page));
    if ((page.completed && (!page.sideConfirmed || ratings.some(row => !completeRatings(row)))) ||
        (page.completed && !page.viewedFull && ratings.some(evaluatesCorrectness)) ||
        (page.sideConfirmed && ratings.some(row => requiredSideFields(row).some(field => !validAnswer(field, row[field])))) ||
        (page.afterFull.length && !page.viewedFull) ||
        page.afterFull.some(id => !ids.has(id))) {
      throw new Error("进度文件的确认状态与评级不一致。");
    }
    result.cases[entry.id] = { ...pageBlank(), sideConfirmed: page.sideConfirmed, viewedFull: page.viewedFull,
      completed: page.completed, edits, afterFull: [...new Set(page.afterFull)] };
  }
  if (Object.keys(result.cases).length !== Object.keys(input.cases).length) {
    throw new Error("进度文件包含未知的对话编号。");
  }
  const lastPage = result.cases[study.cases[result.index].id];
  if (view === "full" && (!lastPage?.sideConfirmed || !lastPage.viewedFull)) {
    throw new Error("进度文件的完整对话视图尚未解锁。");
  }
  return result;
}

function validEdit(field, value) {
  if (!fieldNames.includes(field)) return false;
  if (value === null) return field === "value_tier" || field === "correctness";
  return validAnswer(field, value);
}

function showProfileError(message) {
  if (!profileDialog.open) {
    showSaveStatus(message);
    return;
  }
  const feedback = document.querySelector("#profile-error");
  feedback.textContent = message;
  feedback.hidden = false;
}

function chooseReviewer(id, { imported, create = false, reload = false } = {}) {
  const prior = sessions.get(id);
  const stored = readProgress(id);
  if (!imported && !(prior?.dirty && !reload) && (
    (stored.damaged && !stored.state) || (reload && !stored.state) ||
    (stored.storageUnavailable && !prior && !create)
  )) {
    showProfileError(`审核员 ${id} 的本地进度无法读取。可以导入该审核员的进度备份。`);
    return false;
  }
  const retained = !imported && !reload && (prior?.dirty || (stored.storageUnavailable && prior));
  const session = retained ? prior : {
    state: imported ?? stored.state ?? blank(),
    base: stored.base,
    knownGood: stored.knownGood,
    savedAt: stored.savedAt,
    recovered: stored.recovered,
    dirty: false,
    problem: null,
  };
  sessions.set(id, session);
  reviewer = id;
  state = session.state;
  if (create || imported) save();
  else rememberReviewer();
  profileLink.textContent = `审核员 ${reviewer}`;
  profileLink.hidden = false;
  document.querySelector("#backup").hidden = false;
  if (profileDialog.open) profileDialog.close();
  showSaveStatus();
  if (state.view === "home") renderHome();
  else renderCase(state.view, false);
  return true;
}

function openProfiles() {
  document.querySelector("#profile-error").hidden = true;
  const choices = savedReviewers().map(id => button(id, () => chooseReviewer(id), id === reviewer ? "current-profile" : ""));
  document.querySelector("#profile-options").replaceChildren(...choices);
  profileDialog.showModal();
}

function savedReviewers() {
  const found = new Set(sessions.keys());
  try {
    for (let index = 0; index < localStorage.length; index++) {
      const key = localStorage.key(index);
      if (!key?.startsWith(storagePrefix)) continue;
      const id = key.slice(storagePrefix.length);
      if (validReviewer(id)) found.add(id);
    }
  } catch {
    // An active session can still be backed up when browser storage is unavailable.
  }
  return [...found].sort();
}

function newReviewer() {
  const existing = new Set(savedReviewers());
  let id;
  do {
    id = "";
    while (id.length < 5) {
      const bytes = window.crypto.getRandomValues(new Uint8Array(8));
      for (const byte of bytes) {
        if (byte < 234) id += String.fromCharCode(65 + byte % 26);
        if (id.length === 5) break;
      }
    }
  } while (existing.has(id));
  chooseReviewer(id, { create: true });
}

function backup() {
  downloadJson(`命题审核-进度备份-${reviewer}.json`, {
    schema_version: study.schema_version, kind: "lab1_review_backup", questionnaire_id: study.questionnaire_id,
    reviewer_id: reviewer, state,
  });
  notify("进度备份已下载。");
}

function exportRatings() {
  if (completedCount() !== study.total) return;
  const responses = study.cases.flatMap(entry => entry.items.map(item => ({
    id: item.id, ...ratingsFor(item, pageState(entry)),
  })));
  if (!responses.every(completeRatings)) {
    notify("答卷还有无效评级，请检查后重新导出。", true);
    return;
  }
  const modifiedAfterFull = study.cases.flatMap(entry => pageState(entry).afterFull);
  downloadJson(`命题审核-正式答卷-${reviewer}.json`, {
    schema_version: study.schema_version, kind: "lab1_review_response", questionnaire_id: study.questionnaire_id,
    reviewer_id: reviewer,
    responses, a_side_edited_after_full: modifiedAfterFull,
  });
  notify(`审核员 ${reviewer} 的正式答卷已下载。`);
}

function progressPanel() {
  const count = completedCount();
  return el("div", { className: "progress-block" },
    el("p", { className: "progress-count", text: `已确认 ${count} / ${study.total} 条命题` }),
    el("progress", { attrs: { max: study.total, value: count, "aria-label": "审核进度" } }));
}

function renderHome() {
  const count = completedCount();
  const started = state.index > 0 || Object.keys(state.cases).length > 0;
  const intro = el("section", { className: "intro" },
    el("h1", { text: "对话命题审核" }),
    el("p", { text: `${study.total} 条命题按 ${study.cases.length} 段对话呈现。仅看 A 依次评证据等级、证据充分性和信息价值。符合条件的命题用完整 A+B 核对正确性。` }),
    el("div", { className: "actions" },
      button(reviewer ? (started ? "继续审核" : "开始审核") : "开始或恢复审核", () => {
        if (reviewer) renderCase();
        else openProfiles();
      }, "primary"),
      count === study.total ? button("导出正式答卷", exportRatings) : button("查看评分手册", () => {
        document.querySelector("#rules-title").scrollIntoView({ block: "start" });
      })));
  if (reviewer) intro.append(progressPanel());
  main.replaceChildren(intro, document.querySelector("#guide").content.cloneNode(true));
}

function showHome() {
  if (reviewer && state.view !== "home") {
    state.view = "home";
    save();
  }
  renderHome();
  window.scrollTo(0, 0);
}

function jump(index) {
  state.index = index;
  renderCase();
}

function showNextUnfinished() {
  const order = [...study.cases.slice(state.index + 1), ...study.cases.slice(0, state.index + 1)];
  const pending = order.find(entry => !pageState(entry).completed);
  if (pending) jump(study.cases.indexOf(pending));
  else showHome();
}

function completePage(page) {
  page.completed = true;
  if (completedCount() < study.total) {
    showNextUnfinished();
    return;
  }
  showHome();
  notify("全部命题已确认，可以导出正式答卷。");
}

function renderCase(view, persist = true) {
  const entry = study.cases[state.index];
  const page = state.cases[entry.id] ??= pageBlank();
  const full = page.sideConfirmed && (view ?? (page.viewedFull ? "full" : "side")) === "full";
  state.view = full ? "full" : "side";
  if (full) page.viewedFull = true;
  if (persist) save();
  const title = el("h1", { text: `对话 ${state.index + 1} / ${study.cases.length}`, attrs: { tabindex: "-1" } });
  const cap = el("p", { className: "muted" });
  const pencil = el("p", { className: "callout", text: "本段已查看完整对话。此后修改 A 侧评级会记入答卷。" });
  pencil.hidden = full || !page.viewedFull;
  const sideButton = button("仅看 A", () => renderCase("side"));
  const fullButton = button("完整 A+B", () => renderCase("full"));
  sideButton.setAttribute("aria-pressed", String(!full));
  fullButton.setAttribute("aria-pressed", String(full));
  fullButton.disabled = !page.sideConfirmed;
  fullButton.title = page.sideConfirmed ? "查看完整对话" : "确认本段 A 侧评级后可用";

  const jumpInput = el("input", { attrs: {
    type: "number", min: 1, max: study.cases.length, value: state.index + 1, required: "",
    "aria-label": "对话页码",
  } });
  const jumpForm = el("form", { className: "jump actions" }, jumpInput, el("button", { text: "跳转" }));
  jumpForm.addEventListener("submit", event => {
    event.preventDefault();
    jump(jumpInput.valueAsNumber - 1);
  });
  const previous = button("上一段", () => jump(state.index - 1));
  previous.disabled = state.index === 0;
  const next = button("下一段", () => jump(state.index + 1));
  next.disabled = state.index === study.cases.length - 1;
  const progress = progressPanel();
  const exportButton = button("导出正式答卷", exportRatings, "primary");
  const navigation = el("section", { className: "toolbar" },
    el("div", { className: "case-title" }, title, cap),
    el("div", { className: "actions navigation" }, previous, next, jumpForm,
      button("下一段未完成", showNextUnfinished, "quiet")));
  const views = el("div", { className: "segmented", attrs: { role: "group", "aria-label": "对话视图" } },
    sideButton, fullButton);
  const transcriptList = el("div", { className: "turns", attrs: { tabindex: "0", "aria-label": "对话内容" } });
  const visibleTurns = new Map();
  for (const [offset, line] of entry.turns.entries()) {
    const speaker = offset % 2 === 0 ? "A" : "B";
    const turn = `${speaker}${offset + 1}`;
    if (speaker === "B" && !full) continue;
    const row = el("div", { className: `turn turn-${speaker}`, attrs: { tabindex: "-1" } },
      el("span", { className: "turn-label", text: turn }),
      el("p", { text: line, attrs: { lang: "en" } }));
    visibleTurns.set(turn, row);
    transcriptList.append(row);
  }
  const transcript = el("aside", { className: "card dialogue" },
    el("div", { className: "dialogue-head" }, el("h2", { text: "原始对话" }), views),
    transcriptList);

  const error = el("p", { className: "error", attrs: { role: "alert" } });
  error.hidden = true;
  const cards = el("div", { className: "cards" });
  const itemNodes = new Map();
  const fieldsShown = full ? ["correctness"] : sideFields;
  const correctnessItems = entry.items.filter(item => evaluatesCorrectness(ratingsFor(item, page)));
  const visibleItems = full ? correctnessItems : entry.items;
  if (full && !visibleItems.length) {
    cards.append(el("p", { className: "callout", text: "本段没有需要核对正确性的命题。本段已确认。" }));
  }
  for (const item of visibleItems) {
    const head = el("h3", {},
      el("span", { className: "item-id", text: item.id }),
      el("span", { text: item.claim, attrs: { lang: "en" } }));
    const citations = el("ul", { className: "citations", attrs: { "aria-label": "提交的引文" } });
    for (const cite of item.citations) {
      const original = visibleTurns.get(cite.turn);
      const label = original ? button(cite.turn, () => {
        const top = original.getBoundingClientRect().top - transcriptList.getBoundingClientRect().top;
        transcriptList.scrollTop += top - 8;
        transcriptList.querySelector(".highlight")?.classList.remove("highlight");
        original.classList.add("highlight");
        original.focus({ preventScroll: !window.matchMedia("(max-width: 760px)").matches });
      }, "turn-anchor") : el("span", { text: cite.turn, className: "turn-label" });
      citations.append(el("li", {}, label, el("span", { text: cite.quote, attrs: { lang: "en" } })));
    }
    const card = el("article", { className: "card item" }, head);
    if (item.citations.length) card.append(citations);
    if (full) {
      card.append(el("p", { className: "muted side-summary",
        text: sideFields.map(field => `${fields[field].title} ${fields[field].options[answer(item, page, field)]}`).join(" · "),
      }));
    }
    const itemFields = {};
    const skipNote = el("p", { className: "skip-note" });
    for (const field of fieldsShown) {
      const specification = fields[field];
      const legend = el("legend", { text: specification.title });
      const missing = el("span", { className: "missing", text: "原评未标" });
      if (item.prefill[field] === null) legend.append(missing);
      const choices = el("div", { className: "choices" });
      const set = el("fieldset", {}, legend, choices);
      itemFields[field] = set;
      for (const [value, label] of Object.entries(specification.options)) {
        const radio = el("input", { attrs: { type: "radio", name: `${item.id}-${field}`, value } });
        radio.checked = answer(item, page, field) === value;
        radio.addEventListener("change", () => {
          const edits = page.edits[item.id] ??= {};
          edits[field] = value;
          if (!full) {
            const ratings = ratingsFor(item, page);
            if (!evaluatesValue(ratings)) edits.value_tier = null;
            if (!evaluatesCorrectness(ratings)) edits.correctness = null;
            syncGate();
            page.sideConfirmed = false;
            if (page.viewedFull && !page.afterFull.includes(item.id)) page.afterFull.push(item.id);
          }
          page.completed = false;
          error.hidden = true;
          save();
          refreshStatus();
        });
        choices.append(el("label", {}, radio, el("span", { text: label })));
      }
      card.append(set);
    }
    function syncGate() {
      const ratings = ratingsFor(item, page);
      const skipsValue = !evaluatesValue(ratings);
      const skipsCorrectness = ratings.value_tier === "V0";
      itemFields.value_tier.hidden = skipsValue;
      itemFields.value_tier.disabled = skipsValue;
      if (skipsValue) {
        for (const radio of itemFields.value_tier.querySelectorAll("input")) radio.checked = false;
      }
      skipNote.hidden = !skipsValue && !skipsCorrectness;
      const reasons = [];
      if (ratings.evidence_label === "E4") reasons.push("E4");
      if (ratings.citation_support === "irrelevant") reasons.push("Irrelevant");
      skipNote.textContent = skipsValue
        ? `已选 ${reasons.join(" 和 ")}，信息价值和正确性跳过，导出时留空。`
        : "已选 V0，正确性跳过，导出时留空。";
    }
    if (!full) {
      card.append(skipNote);
      syncGate();
    }
    itemNodes.set(item.id, itemFields);
    cards.append(card);
  }
  const confirm = button("", () => {
    for (const item of visibleItems) {
      const ratings = ratingsFor(item, page);
      const required = full ? fieldsShown : requiredSideFields(ratings);
      const field = required.find(name => !validAnswer(name, ratings[name]));
      if (field) {
        error.textContent = `请为 ${item.id} 选择「${fields[field].title}」。`;
        error.hidden = false;
        itemNodes.get(item.id)[field].querySelector("input").focus();
        return;
      }
    }
    if (full) {
      completePage(page);
    } else {
      page.sideConfirmed = true;
      if (entry.items.some(item => evaluatesCorrectness(ratingsFor(item, page)))) {
        renderCase("full");
      } else {
        completePage(page);
        if (completedCount() < study.total) notify("上一段没有需要核对正确性的命题，已确认。");
      }
    }
  }, "primary");

  function refreshStatus() {
    const total = completedCount();
    cap.textContent = `${entry.items.length} 条命题 · ${page.completed ? "已确认" : full ? "请核对正确性" : "请审核 A 侧评级"}`;
    const anyCorrectness = entry.items.some(item => evaluatesCorrectness(ratingsFor(item, page)));
    const pendingValue = entry.items.some(item => {
      const ratings = ratingsFor(item, page);
      return evaluatesValue(ratings) && ratings.value_tier === null;
    });
    confirm.textContent = full ? "确认本段并继续" :
      anyCorrectness || pendingValue ? "确认 A 侧评级" : "确认本段并继续";
    confirm.hidden = full && !correctnessItems.length;
    fullButton.disabled = !page.sideConfirmed;
    progress.querySelector(".progress-count").textContent = `已确认 ${total} / ${study.total} 条命题`;
    progress.querySelector("progress").value = total;
    exportButton.hidden = total !== study.total;
  }
  refreshStatus();
  const instructions = el("p", { className: "muted instructions",
    text: full ? `${correctnessItems.length} / ${entry.items.length} 条进入正确性评估。可切回「仅看 A」复核前序评级。` :
      "先用 A 的全部发言判证据等级，再核对引文充分性，最后评信息价值。E4 或 Irrelevant 跳过后两项，V0 跳过正确性。" });
  const rulebook = el("details", { className: "mini-guide" }, el("summary", { text: "评分手册" }),
    document.querySelector("#guide").content.cloneNode(true));
  main.replaceChildren(navigation, progress, pencil, rulebook,
    el("div", { className: "review-layout" }, transcript, el("section", {},
      instructions, cards, el("div", { className: "actions confirm-row" }, confirm, exportButton), error)));
  window.scrollTo(0, 0);
  title.focus({ preventScroll: true });
}

document.querySelector("#home-link").addEventListener("click", showHome);
document.querySelector("#backup").addEventListener("click", backup);
profileLink.addEventListener("click", openProfiles);
document.querySelector("#new-reviewer").addEventListener("click", newReviewer);
retrySave.addEventListener("click", save);
reloadProgress.addEventListener("click", () => {
  const session = sessions.get(reviewer);
  if (session.dirty && !window.confirm("读取已保存进度会舍弃此页未保存的改动。确定要继续吗？")) return;
  chooseReviewer(reviewer, { reload: true });
});
window.addEventListener("storage", event => {
  const session = sessions.get(reviewer);
  if (session && (event.key === progressKey(reviewer) || event.key === null) && event.newValue !== session.base) {
    session.problem = "changed";
    showSaveStatus();
  }
});
window.addEventListener("beforeunload", event => {
  if ([...sessions.values()].some(session => session.dirty)) {
    event.preventDefault();
    event.returnValue = true;
  }
});
profileDialog.addEventListener("close", () => { importRequest++; });
document.querySelector("#import-backup").addEventListener("click", () => document.querySelector("#backup-file").click());
document.querySelector("#backup-file").addEventListener("change", async event => {
  const request = ++importRequest;
  const [file] = event.target.files;
  event.target.value = "";
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    if (request !== importRequest || !profileDialog.open) return;
    if (!data || data.schema_version !== study.schema_version || data.kind !== "lab1_review_backup" ||
        data.questionnaire_id !== study.questionnaire_id || !validReviewer(data.reviewer_id)) {
      throw new Error("请选择当前问卷导出的进度备份 JSON。");
    }
    const imported = checkedState(data.state);
    if (savedReviewers().includes(data.reviewer_id) &&
        !window.confirm(`用这份备份替换审核员 ${data.reviewer_id} 的本地进度？`)) return;
    if (chooseReviewer(data.reviewer_id, { imported })) notify("审核进度已恢复。");
  } catch (error) {
    if (request !== importRequest || !profileDialog.open) return;
    showProfileError(error instanceof SyntaxError ? "无法解析该 JSON 文件。" : error.message);
  }
});

let active;
try { active = sessionStorage.getItem(progressKey("active")); } catch { active = null; }
if (!validReviewer(active)) {
  try { active = localStorage.getItem(progressKey("active")); } catch { active = null; }
}
if (!validReviewer(active) || !chooseReviewer(active)) renderHome();
