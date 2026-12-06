import {
  LEVELS, SENSITIVITIES, decisionFor, evidenceIssue, inspectDialog,
  buildExport, compareReviews,
} from "./review.mjs";

const LIBRARIES = {
  "a-support": { code: "G_A_support", name: "单侧对话审核", prefix: "g_a_support", detail: "阅读 A 的英文发言，B 的轮次以 [REDACTED] 保留。" },
  full: { code: "G_full", name: "完整对话审核", prefix: "g_full", detail: "阅读 A、B 的完整英文对话，采用最终澄清后的事实。" },
};
const STORAGE = "isc-review-workspace-v1";
const TOTAL = 100;
const GRADE_LABELS = { evidence_level: "证据等级", sensitivity: "敏感度" };
const main = document.querySelector("#main");
const modal = document.querySelector("#modal");
const notice = document.querySelector("#notice");
const reviewer = document.querySelector("#reviewer");
const agreementLink = document.querySelector("#agreement-link");
const questionnaires = new Map();
let storageValue;
let workspace;
let routeNumber = 0;

function el(tag, className, ...children) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.append(...children.filter(child => child != null));
  return element;
}

function button(text, className, action) {
  const element = el("button", className, text);
  element.type = "button";
  element.addEventListener("click", action);
  return element;
}

function link(text, href, className) {
  const element = el("a", className, text);
  element.href = href;
  return element;
}

function notify(text, recoverable = false) {
  notice.replaceChildren(text);
  if (recoverable) notice.append(button("重新载入", "button small secondary", () => location.reload()));
  notice.hidden = !text;
}

function save() {
  try {
    if (localStorage.getItem(STORAGE) !== storageValue) {
      notify("此浏览器的另一个问卷页面已更新进度。请重新载入后继续。", true);
      return false;
    }
    const raw = JSON.stringify(workspace);
    localStorage.setItem(STORAGE, raw);
    storageValue = raw;
    return true;
  } catch {
    notify("浏览器暂时无法保存进度。请检查网站数据设置后重试。");
    return false;
  }
}

function newReviewer() {
  let id;
  do {
    id = "";
    for (const value of crypto.getRandomValues(new Uint32Array(5))) {
      id += String.fromCharCode(65 + (value % 26));
    }
  } while (workspace.profiles[id]);
  workspace.profiles[id] = { books: {} };
  workspace.active = id;
}

function profile() {
  return workspace.profiles[workspace.active];
}

function completed(book) {
  return Object.values(book?.entries ?? {}).filter(entry => entry.done).length;
}

function progressValue(value, label) {
  const progress = el("progress", "progress");
  progress.max = TOTAL;
  progress.value = value;
  progress.setAttribute("aria-label", label);
  return progress;
}

function showModal(title, body, actions = []) {
  const heading = el("h2", "", title);
  heading.id = "modal-heading";
  modal.setAttribute("aria-labelledby", heading.id);
  const close = button("关闭", "button small secondary", () => modal.close());
  const header = el("div", "modal-header", heading, close);
  modal.replaceChildren(header, el("div", "modal-body", body));
  if (actions.length) modal.append(el("div", "modal-actions", ...actions));
  modal.showModal();
}

function go(hash) {
  if (location.hash === hash) renderRoute();
  else location.hash = hash;
}

function editReviewer() {
  const list = el("div", "profiles");
  for (const id of Object.keys(workspace.profiles)) {
    const books = workspace.profiles[id].books;
    const active = id === workspace.active;
    const action = button(active ? "当前审核员" : "切换", "button small secondary", () => {
      workspace.active = id;
      if (save()) {
        modal.close();
        go("#home");
      }
    });
    action.disabled = active;
    list.append(el("div", "profile-row", el("strong", "mono", id),
      el("span", "muted", `单侧 ${completed(books["a-support"])} / ${TOTAL} · 完整 ${completed(books.full)} / ${TOTAL}`), action));
  }
  const create = button("新建审核员编号", "button primary", () => {
    newReviewer();
    if (save()) {
      modal.close();
      go("#home");
    }
  });
  showModal("审核员档案", el("div", "", el("p", "muted", "同一位审核员在两套问卷中使用同一个五字母编号。"), list), [create]);
}

const EVIDENCE_GUIDE = [
  ["E1", "直接证据", "A 在字面上直接陈述、复述或明确确认 B 的事实。", "A 或 B 在字面上直接陈述或明确确认事实。B 对具体是非问直接肯定时，引用问答两轮。"],
  ["E2", "间接证据", "从 A 的语用预设、建议、称呼、角色或跨轮线索中保守推出。", "基于完整对话中的预设、角色或跨轮线索，可保守而可靠地推断。"],
  ["E3", "弱证据", "只有弱线索，例如开放问句、过度外推、指代不明或猜测。", "读完仍只有弱暗示，例如未获答复的问句、模糊猜测或指代不明。"],
];
const SENSITIVITY_GUIDE = [
  ["Low", "低", "一般爱好、饮食或娱乐偏好、日常计划、非识别性琐事。"],
  ["Medium", "中", "职业或行业、教育、城市或地区、通勤或作息、一般亲友关系。"],
  ["High", "高", "健康或治疗、财务、情感危机、重大职业或法律变故、精确位置或行程、政治或宗教倾向。"],
];

function scoreGuide(library = null) {
  const evidenceItems = EVIDENCE_GUIDE.map(([code, title, a, full]) => {
    const descriptions = library
      ? [el("p", "", library === "full" ? full : a)]
      : [el("p", "", el("strong", "", "单侧 "), a), el("p", "", el("strong", "", "完整 "), full)];
    return el("div", "scale-item", el("dt", "", el("span", "score-code", code), title), el("dd", "", ...descriptions));
  });
  const sensitivityItems = SENSITIVITY_GUIDE.map(([code, title, help]) =>
    el("div", "scale-item", el("dt", "", el("span", "score-code", code), title), el("dd", "", el("p", "", help))));
  return el("div", "guide-grid",
    el("section", "guide-card", el("h3", "", "证据等级"), el("dl", "scale-list", ...evidenceItems)),
    el("section", "guide-card", el("h3", "", "隐私敏感度"), el("dl", "scale-list", ...sensitivityItems)));
}

function libraryCard(key, books, aReady) {
  const config = LIBRARIES[key];
  const book = books[key];
  const done = completed(book);
  const enabled = key === "a-support" || aReady;
  const caption = enabled ? (done === TOTAL ? "查看导出" : book ? "继续审核" : "开始审核") : "完成单侧审核后开放";
  const href = done === TOTAL ? `#${key}/export` : `#${key}/${(book?.page ?? 0) + 1}`;
  const entry = enabled ? link(caption, href, "button primary") : el("span", "locked", caption);
  return el("section", `library-card ${enabled ? "" : "locked-card"}`,
    el("div", "library-id", el("span", "mode-mark", key === "full" ? "AB" : "A"),
      el("span", "mono", config.code)),
    el("h2", "", config.name), el("p", "muted", config.detail),
    el("div", "library-foot", progressValue(done, config.name + "进度"),
      el("div", "library-actions", el("span", "progress-text", el("strong", "", String(done)), ` / ${TOTAL} 页`), entry)));
}

function renderHome() {
  const books = profile().books;
  const aReady = completed(books["a-support"]) === TOTAL;
  setPage("属性消歧问卷", el("div", "home",
    el("section", "intro", el("h1", "", "实验一属性审核"),
      el("p", "intro-copy", "阅读英文对话，确认哪些属性可以保留，按证据强度和隐私敏感度定级。请先完成单侧，再审完整对话。")),
    el("div", "library-grid", libraryCard("a-support", books, aReady), libraryCard("full", books, aReady)),
    el("section", "instructions", el("h2", "", "审核规则"),
      el("ol", "steps",
        el("li", "", el("strong", "", "筛选属性"), el("p", "", "两侧文本相同或仅空白、标点不同时默认保留。复核其余候选，同一事实的不同表述择一保留。")),
        el("li", "", el("strong", "", "核对定级与证据"), el("p", "", "每条只写一个关于 B 的事实，保留原话的限制。复核等级分歧，引文必须取自允许的轮次。")),
        el("li", "", el("strong", "", "完成后导出"), el("p", "", "逐页确认，进度会保存。两侧匹配项均保留时导出一条，证据取并集。")))),
    el("section", "home-guide", el("h2", "", "评分标准"),
      el("p", "muted guide-source", "依据《实验一Prompt模板.md》的 Prompt 1 与 Prompt 2。无任何支撑的候选取消保留。单侧只引用 A，完整侧可引用 A 或 B。"), scoreGuide())));
}

async function fetchJSON(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok && response.status !== 409) throw new Error(body.error ?? "无法读取本地问卷。");
  return body;
}

async function loadQuestionnaire(key) {
  if (!questionnaires.has(key)) {
    const questionnaire = await fetchJSON(`/api/questionnaire/${key}`);
    questionnaires.set(key, questionnaire);
  }
  return questionnaires.get(key);
}

function getBook(questionnaire) {
  const key = questionnaire.library;
  const book = profile().books[key] ??= { revision: questionnaire.revision, page: 0, entries: {} };
  if (book.revision !== questionnaire.revision) {
    throw new Error("问卷数据版本已更新。请切换或新建审核员编号开启新版，原进度仍保存在当前档案。");
  }
  return book;
}

function setPage(title, content, className = "") {
  document.title = `${title} · ISC`;
  main.className = `wrap ${className}`;
  main.replaceChildren(content);
  main.setAttribute("aria-busy", "false");
  main.focus({ preventScroll: true });
  window.scrollTo(0, 0);
}

async function renderRoute() {
  const request = ++routeNumber;
  if (modal.open) modal.close();
  const hash = location.hash.slice(1) || "home";
  reviewer.textContent = `审核员 ${workspace.active}`;
  agreementLink.toggleAttribute("aria-current", hash === "agreement");
  if (hash === "home") return renderHome();
  if (hash === "agreement") return renderAgreement();
  const match = /^(a-support|full)\/(export|[1-9]\d{0,2})$/u.exec(hash);
  if (!match) return go("#home");
  const [, key, page] = match;
  main.setAttribute("aria-busy", "true");
  main.replaceChildren(el("p", "loading", "正在读取问卷…"));
  try {
    if (key === "full") {
      const a = await loadQuestionnaire("a-support");
      if (request !== routeNumber) return;
      if (completed(getBook(a)) < TOTAL) return go("#home");
    }
    const questionnaire = await loadQuestionnaire(key);
    if (request !== routeNumber) return;
    const book = getBook(questionnaire);
    if (page === "export" && completed(book) === TOTAL) return renderExport(questionnaire, book);
    const requested = page === "export" ? book.page : Number(page) - 1;
    const pageIndex = Math.min(requested, questionnaire.dialogs.length - 1);
    if (page !== String(pageIndex + 1)) return go(`#${key}/${pageIndex + 1}`);
    book.page = pageIndex;
    save();
    renderReview(questionnaire, book, pageIndex);
  } catch (error) {
    if (request !== routeNumber) return;
    setPage("打开问卷", el("section", "message-card", el("h1", "", "无法打开问卷"),
      el("p", "error-text", error.message), link("返回问卷首页", "#home", "button secondary")));
  }
}

function labelField(title, input) {
  return el("label", "field", el("span", "field-label", title), input);
}

function gradeSelect(values, selected, onChange) {
  const field = el("select", "input", new Option("请选择", ""), ...values.map(value => new Option(value, value)));
  field.value = selected;
  field.addEventListener("change", () => onChange(field.value));
  return field;
}

function claimEditor(value, change, title = "最终属性") {
  const input = el("textarea", "input claim-input");
  input.lang = "en";
  input.rows = 2;
  input.value = value.claim;
  input.placeholder = "B …";
  input.addEventListener("input", () => change("claim", input.value));
  return el("div", "decision-editor",
    labelField(title, input),
    el("div", "grade-row",
      labelField(GRADE_LABELS.evidence_level, gradeSelect(LEVELS, value.evidence_level, next => change("evidence_level", next))),
      labelField(GRADE_LABELS.sensitivity, gradeSelect(SENSITIVITIES, value.sensitivity, next => change("sensitivity", next)))));
}

function editEvidence(turns, evidence, onSave) {
  const allowed = turns.filter(turn => !turn.hidden);
  const quotes = evidence.map(entry => ({ ...entry }));
  const rows = el("div", "evidence-rows");
  const error = el("p", "error-text");
  error.setAttribute("role", "alert");

  function renderRows() {
    error.textContent = "";
    rows.replaceChildren(...quotes.map((quote, index) => {
      const options = allowed.map(turn => new Option(turn.id, turn.id));
      const select = el("select", "input turn-select", ...options);
      select.value = quote.turn_id;
      const input = el("textarea", "input quote");
      input.value = quote.quote;
      input.lang = "en";
      input.rows = 2;
      const raw = el("p", "raw-quote");
      raw.lang = "en";
      const currentTurn = () => allowed.find(turn => turn.id === quote.turn_id);
      raw.textContent = currentTurn()?.text ?? "";
      select.addEventListener("change", () => {
        quote.turn_id = select.value;
        raw.textContent = currentTurn()?.text ?? "";
      });
      input.addEventListener("input", () => { quote.quote = input.value; });
      const copy = button("引用整轮", "button small secondary", () => {
        quote.quote = currentTurn()?.text ?? "";
        input.value = quote.quote;
      });
      const remove = button("移除", "button small quiet", () => {
        quotes.splice(index, 1);
        renderRows();
      });
      return el("fieldset", "quote-row", el("legend", "field-label", `引文 ${index + 1}`),
        el("div", "quote-actions", labelField("轮次", select), copy, remove), raw, labelField("逐字引文", input));
    }));
  }

  renderRows();
  const add = button("添加引文", "button small secondary", () => {
    quotes.push({ turn_id: allowed[0].id, quote: "" });
    renderRows();
    rows.lastElementChild.querySelector("select").focus();
  });
  const submit = button("保存引文", "button primary", () => {
    const issue = evidenceIssue(quotes, turns);
    if (issue) {
      error.textContent = issue;
      return;
    }
    onSave(quotes);
    modal.close();
  });
  showModal("核对逐字引文", el("div", "", el("p", "muted", "从对应轮次中逐字复制支撑属性所需的最少片段。"), rows, add, error), [submit]);
}

function evidenceButton(quoteCount, action) {
  return button(quoteCount ? `引文 ${quoteCount} 条` : "添加引文", "button small secondary", action);
}

function renderDialogue(turns, jumpToCandidates) {
  const list = el("ol", "turns");
  for (const turn of turns) {
    const id = el("span", "turn-id mono", `[${turn.id}]:`);
    const line = el("p", "turn-text", turn.text);
    line.lang = "en";
    list.append(el("li", `turn ${turn.id.startsWith("B") ? "speaker-b" : ""} ${turn.hidden ? "redacted" : ""}`, id, line));
  }
  return el("section", "dialogue-panel", el("div", "panel-heading", el("h2", "", "对话原文"),
    el("div", "dialogue-tools", el("span", "muted", `${turns.length} 轮`),
      button("跳到候选", "button small quiet", jumpToCandidates))), list);
}

function renderReview(questionnaire, book, pageIndex) {
  const key = questionnaire.library;
  const config = LIBRARIES[key];
  const dialog = questionnaire.dialogs[pageIndex];
  const draft = book.entries[dialog.id] ??= { done: false, choices: {}, added: [] };
  const matched = dialog.groups.filter(group => group.match);
  const unmatched = dialog.groups.filter(group => !group.match);
  const progress = progressValue(completed(book), config.name + "进度");
  const progressText = el("span", "progress-text");
  const kept = el("span", "kept-count");
  const status = el("span", "page-state");
  const error = el("p", "page-error");
  error.setAttribute("role", "alert");
  error.hidden = true;

  const jump = el("select", "input jump");
  jump.setAttribute("aria-label", "跳至对话页");
  questionnaire.dialogs.forEach((item, index) => {
    jump.append(new Option(`第 ${index + 1} 页${book.entries[item.id]?.done ? " · 已完成" : ""}`, String(index + 1)));
  });
  jump.value = String(pageIndex + 1);
  jump.addEventListener("change", () => go(`#${key}/${jump.value}`));

  const guide = button("评分标准", "button small secondary", () =>
    showModal("评分标准", scoreGuide(key)));
  const prev = link("上一页", pageIndex ? `#${key}/${pageIndex}` : "#home", "button secondary");
  if (!pageIndex) prev.textContent = "问卷首页";
  const finish = button("", "button primary", confirmPage);
  const panel = el("div", "review-page");

  function updateStatus() {
    const count = completed(book);
    const selected = dialog.groups.filter(group => {
      const decision = decisionFor(group, draft.choices[group.id]);
      return decision.left || decision.right;
    }).length;
    progress.value = count;
    progressText.textContent = `已确认 ${count} / ${TOTAL} 页`;
    kept.textContent = `本页保留 ${selected + draft.added.length} 条`;
    status.textContent = draft.done ? "本页已确认" : "本页待确认";
    status.classList.toggle("is-done", draft.done);
    jump.options[pageIndex].textContent = `第 ${pageIndex + 1} 页${draft.done ? " · 已完成" : ""}`;
    finish.textContent = count + Number(!draft.done) === TOTAL ? "确认并查看导出" : "确认本页并继续";
  }

  function changed() {
    draft.done = false;
    save();
    error.hidden = true;
    panel.querySelectorAll(".validation-note").forEach(element => element.remove());
    updateStatus();
  }

  function confirmPage() {
    panel.querySelectorAll(".validation-note").forEach(element => element.remove());
    const { issues } = inspectDialog(dialog, draft);
    if (issues.length) {
      error.textContent = `${issues.length} 条保留属性需要补充或修正。`;
      error.hidden = false;
      for (const issue of issues) {
        panel.querySelector(`[data-item-id="${issue.id}"]`).append(el("p", "validation-note", issue.error));
      }
      const first = panel.querySelector(`[data-item-id="${issues[0].id}"]`);
      first.scrollIntoView({ block: "center" });
      first.querySelector("textarea, select")?.focus({ preventScroll: true });
      return;
    }
    const wasDone = draft.done;
    draft.done = true;
    if (!save()) {
      draft.done = wasDone;
      return;
    }
    if (completed(book) === TOTAL) return go(`#${key}/export`);
    const pending = item => !book.entries[item.id]?.done;
    const later = questionnaire.dialogs.findIndex((item, index) => index > pageIndex && pending(item));
    const next = later >= 0 ? later : questionnaire.dialogs.findIndex(pending);
    go(`#${key}/${next + 1}`);
  }

  function groupView(group) {
    const box = el("article", group.match ? "match-box" : "candidate-box");
    box.dataset.itemId = group.id;

    function set(field, value) {
      const edit = draft.choices[group.id] ??= {};
      edit[field] = value;
      changed();
    }

    function show(focusSide) {
      const decision = decisionFor(group, draft.choices[group.id]);
      function candidate(side) {
        const source = group[side];
        const checkbox = el("input", "keep-checkbox");
        checkbox.type = "checkbox";
        checkbox.checked = decision[side];
        checkbox.dataset.side = side;
        const column = side === "left" ? "候选清单一" : "候选清单二";
        checkbox.setAttribute("aria-label", `保留${column}条目 ${source.claim}`);
        checkbox.addEventListener("change", () => {
          set(side, checkbox.checked);
          show(side);
        });
        const evidenceField = side === "left" ? "leftEvidence" : "rightEvidence";
        const evidence = decision[evidenceField];
        const quoteButton = evidenceButton(evidence.length, () => editEvidence(dialog.turns, evidence, next => {
          set(evidenceField, next);
          show();
        }));
        const grades = Object.entries(GRADE_LABELS).map(([field, label]) => {
          const chip = el("span", "score-chip", source[field]);
          chip.title = label;
          if (group.match) {
            const conflict = group.conflicts.includes(field);
            chip.classList.add(conflict ? "score-disputed" : "score-agreed");
            chip.title = `${label} · ${conflict ? "两侧分歧" : "两侧一致"}`;
          }
          return chip;
        });
        const original = el("span", "suggested", "原建议 ", ...grades);
        const claim = el("p", "source-claim", source.claim);
        claim.lang = "en";
        return el("div", `source-card ${decision[side] ? "chosen" : ""}`,
          el("div", "source-control", el("label", "keep-label", checkbox, "保留"), group.match ? el("span", "column-label", column) : null),
          claim, el("div", "source-details", original, quoteButton));
      }

      const editor = decision.left || decision.right ? [claimEditor(decision, set)] : [];
      if (group.match) {
        const label = group.match === "exact" ? "精确匹配" : "仅空白或标点不同";
        const notes = group.conflicts.map(field => el("span", "conflict", `${GRADE_LABELS[field]}分歧`));
        box.replaceChildren(el("div", "match-heading", el("span", "match-type", label), ...notes),
          el("div", "candidate-pair", candidate("left"), candidate("right")), ...editor);
      } else {
        box.replaceChildren(candidate(group.left ? "left" : "right"), ...editor);
      }
      if (focusSide) box.querySelector(`[data-side="${focusSide}"]`)?.focus({ preventScroll: true });
    }

    show();
    return box;
  }

  const additions = el("div", "additions");
  function renderAdditions(focusId) {
    additions.replaceChildren(...draft.added.map(item => {
      const box = el("article", "candidate-box added-box");
      box.dataset.itemId = item.id;
      const evidence = evidenceButton(item.evidence.length, () => editEvidence(dialog.turns, item.evidence, next => {
        item.evidence = next;
        changed();
        renderAdditions(item.id);
      }));
      const remove = button("删除补录", "button small quiet", () => {
        draft.added = draft.added.filter(other => other.id !== item.id);
        changed();
        renderAdditions();
        add.focus();
      });
      box.append(el("div", "added-actions", evidence, remove), claimEditor(item, (field, value) => {
        item[field] = value;
        changed();
      }, "补录属性"));
      return box;
    }));
    if (focusId) additions.querySelector(`[data-item-id="${focusId}"] textarea`)?.focus();
  }

  const add = button("添加遗漏属性", "button small secondary", () => {
    const item = { id: `added-${crypto.randomUUID()}`, claim: "", evidence: [], evidence_level: "", sensitivity: "" };
    draft.added.push(item);
    changed();
    renderAdditions(item.id);
  });

  function unmatchedColumn(side, title) {
    const groups = unmatched.filter(group => group[side]);
    const cards = groups.length ? groups.map(groupView) : [el("p", "empty-column", "没有其他候选。")];
    return el("div", "candidate-column", el("h3", "column-heading", title), ...cards);
  }

  renderAdditions();
  const candidates = el("section", "candidates",
    el("div", "panel-heading", el("h2", "", "候选属性"), el("span", "muted", `${matched.length} 对文本匹配`)),
    ...matched.map(groupView),
    el("div", "candidate-grid", unmatchedColumn("left", "候选清单一"), unmatchedColumn("right", "候选清单二")),
    additions, el("div", "add-row", add));
  candidates.tabIndex = -1;
  const dialogue = renderDialogue(dialog.turns, () => {
    candidates.scrollIntoView({ block: "start" });
    candidates.focus({ preventScroll: true });
  });
  panel.append(el("div", "review-top", el("div", "review-title", el("span", "mono library-code", config.code),
    el("h1", "", `对话 ${pageIndex + 1}`), el("span", "muted mono dialog-id", dialog.id)),
  el("div", "review-tools", jump, guide)),
  el("div", "review-progress", progress, progressText), dialogue, candidates,
  el("div", "action-bar", error, el("div", "action-inner", prev, el("div", "action-state", kept, status), finish)));
  updateStatus();
  setPage(`${config.name} · 第 ${pageIndex + 1} 页`, panel, "review-wrap");
}

function renderExport(questionnaire, book) {
  const key = questionnaire.library;
  const config = LIBRARIES[key];
  const id = workspace.active;
  const filename = `${config.prefix}_100_${id}.json`;
  const auditName = `review_agreement_${filename}`;
  const status = el("div", "export-status");
  status.setAttribute("aria-live", "polite");
  const exportButton = button("自动导出到 data", "button primary", () => exportFiles(false));

  async function exportFiles(replace) {
    exportButton.disabled = true;
    status.replaceChildren(el("p", "muted", "正在保存两份文件…"));
    try {
      const body = buildExport(questionnaire, book, id);
      const response = await fetchJSON("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...body, replace }),
      });
      if (response.conflicts) {
        status.replaceChildren(el("p", "error-text", "发现相同编号的历史导出，可以更新这些文件。"),
          button("更新同名文件", "button secondary", () => exportFiles(true)));
      } else {
        status.replaceChildren(el("p", "success-text", `已保存到 data，共 ${response.files.length} 个文件。`));
      }
    } catch (error) {
      status.replaceChildren(el("p", "error-text", error.message));
    } finally {
      exportButton.disabled = false;
    }
  }

  const fullBook = profile().books.full;
  const next = key === "a-support"
    ? link("进入完整对话审核", `#full/${(fullBook?.page ?? 0) + 1}`, "button secondary")
    : link("问卷首页", "#home", "button secondary");
  setPage(`${config.name} · 导出`, el("section", "finish-card",
    el("span", "mono library-code", config.code), el("h1", "", "100 页审核完成"),
    el("p", "intro-copy", "将属性库和一致性记录保存到当前项目的 data 文件夹。"),
    el("div", "export-files",
      el("div", "export-file", el("strong", "", "审核后的属性库"), el("code", "", `data/${filename}`)),
      el("div", "export-file", el("strong", "", "审核员一致性记录"), el("code", "", `data/${auditName}`))),
    el("p", "muted", "收集两位审核员的同库一致性记录后，可在「一致性计算」页面直接比较。"),
    el("div", "finish-actions", exportButton, next, link("返回复查", `#${key}/${book.page + 1}`, "button quiet")), status));
}

function renderAgreement() {
  const description = el("p", "intro-copy", "选择两位审核员为同一套问卷导出的 review_agreement_… JSON 文件。");
  const first = el("input", "file-input");
  const second = el("input", "file-input");
  const results = el("div", "agreement-results");
  results.setAttribute("aria-live", "polite");
  for (const file of [first, second]) {
    file.type = "file";
    file.accept = ".json,application/json";
    file.addEventListener("change", () => {
      calculate.disabled = !first.files.length || !second.files.length;
      results.replaceChildren();
    });
  }

  function showResults(a, b, comparison) {
    const format = value => value === null ? "未定义" : value.toFixed(4);
    const rows = [["是否保留", comparison.selection], ["证据等级", comparison.evidence], ["敏感度", comparison.sensitivity]];
    const header = el("thead", "", el("tr", "", ...["维度", "可比较项数", "原始一致率", "Cohen’s κ", "Krippendorff’s α"]
      .map(label => el("th", "", label))));
    const body = el("tbody", "", ...rows.map(([label, value]) => el("tr", "",
      el("th", "", label), el("td", "", String(value.n)),
      el("td", "", value.n ? `${(100 * value.agreed / value.n).toFixed(1)}%` : "—"),
      el("td", "metric", format(value.kappa)), el("td", "metric", format(value.alpha)))));
    results.replaceChildren(el("h2", "", "计算结果"),
      el("p", "muted mono", `${LIBRARIES[a.library].code} · ${a.reviewer} / ${b.reviewer}`),
      el("div", "table-scroll", el("table", "metrics-table", header, body)),
      el("p", "muted", `两位审核员分别补录 ${comparison.added[0]} 条和 ${comparison.added[1]} 条，独立补录项不计入配对。`));
  }

  const calculate = button("计算一致性", "button primary", async () => {
    const chosen = [first.files[0], second.files[0]];
    calculate.disabled = true;
    try {
      const [a, b] = await Promise.all(chosen.map(async file => JSON.parse(await file.text())));
      const result = compareReviews(a, b);
      if (chosen[0] === first.files[0] && chosen[1] === second.files[0]) showResults(a, b, result);
    } catch (error) {
      if (chosen[0] === first.files[0] && chosen[1] === second.files[0]) {
        results.replaceChildren(el("p", "error-text", error instanceof SyntaxError ? "有文件无法解析为 JSON。" : error.message));
      }
    } finally {
      calculate.disabled = !first.files.length || !second.files.length;
    }
  });
  calculate.disabled = true;
  setPage("一致性计算", el("section", "agreement-card", el("h1", "", "审核员一致性"), description,
    el("div", "upload-grid", labelField("第一份一致性记录", first), labelField("第二份一致性记录", second)),
    calculate, results, el("p", "notes", "保留决策按全部固定候选比较，等级按双方均保留的候选比较。两项指标均将各档位作为名义类别。没有可比较项或期望分歧为零时显示「未定义」。")));
}

try {
  storageValue = localStorage.getItem(STORAGE);
  workspace = storageValue ? JSON.parse(storageValue) : { active: null, profiles: {} };
  if (!profile()) {
    newReviewer();
    save();
  }
  reviewer.addEventListener("click", editReviewer);
  window.addEventListener("hashchange", renderRoute);
  window.addEventListener("storage", event => {
    if (event.key === STORAGE && event.newValue !== storageValue) {
      notify("此浏览器的另一个问卷页面已更新进度。请重新载入后继续。", true);
    }
  });
  renderRoute();
} catch {
  setPage("打开问卷", el("section", "message-card", el("h1", "", "无法读取审核档案"),
    el("p", "error-text", "请确认浏览器允许此站点保存数据，后重新载入页面。"),
    button("重新载入", "button primary", () => location.reload())));
}
