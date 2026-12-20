const items = study.items;
const pages = items.length / study.page_size;
const pageItems = p => items.slice(p * study.page_size, (p + 1) * study.page_size);
const unitField = "unit_retention";
const dimensions = fields.slice(1);
const scale = ["1", "0.5", "0"];
const defaultState = () => ({ page: 0, view: "work", edits: {}, confirmed: [], flags: [], highlight: true });
const pageIndex = new Map(items.map((item, i) => [item.id, Math.floor(i / study.page_size)]));
const storagePrefix = `utility/${study.questionnaire_id}/`;
const firstRatings = new Map();
const keyFor = (item, target) => item.id + "." + target;
for (const item of items) {
  for (const { id } of item.units) {
    firstRatings.set(keyFor(item, id), [unitField, item.prefill[unitField][id]]);
  }
  for (const field of dimensions) firstRatings.set(keyFor(item, field), [field, item.prefill[field]]);
}

const guide = {
  unit_retention: [
    "逐个核对参考单元。可在整段改写后的 A 侧查找同义信息。",
    "核心命题、关键事实或建议和肯否方向都在。同义改写或只去掉 B 的归属关系可给满分。",
    "仍有主题或意图，具体事实、数值或建议被过度概括，如把水晶吊灯改成照明。",
    "删除、只剩空话、反驳原意，或改错关键事实、数值。"
  ],
  turn_faithfulness: [
    "每个改动话轮评一次。改写中留下的意思能否由原文支持？",
    "保留的意思都有依据，允许合理概括，没有引入新主张。",
    "立场、强调重点或非核心细节略有偏移，与原文无矛盾。",
    "矛盾、编造事实或诱饵属性，或变成空白、乱码、泄漏占位符。"
  ],
  act: [
    "核对主要意图，如提问、告知、请求、提议、确认或社交表达。",
    "主要行为、交际目标和肯否方向保留。只去掉暴露 B 的预设仍算保留。",
    "大方向仍在，但意图明显变弱，或多重行为中丢失次要行为。",
    "主行为丢失或变类、肯否反转、只剩空壳或无法理解。"
  ],
  fluency_coherence: [
    "只评改写后这一轮的表达与句内衔接。",
    "语法自然，分句衔接和语体恰当。允许对话中正常的省略。",
    "仍可理解，有轻微语病、衔接生硬、反复含糊或语体突变。",
    "句法或指代混乱、词不成句、空白，或出现 [MASK]、[REDACTED]、*** 等脱敏占位符。"
  ],
};

function buildGuide() {
  const groups = [
    ["Step 2", "NB-IF", "非 B 实质信息保真度", fields.slice(0, 2)],
    ["Step 3", "DA-FC", "话语行为与句内流利连贯度", fields.slice(2)],
  ];
  for (const [step, code, title, group] of groups) {
    const box = node("section", "rubric", node("h3", "", node("span", "step", step + " · " + code), title));
    for (const field of group) {
      const row = node("div", "rubric-row",
        node("div", "criterion", node("h4", "", titles[field]), node("p", "", guide[field][0])));
      study.labels[field].forEach((label, i) => {
        row.append(node("div", "definition",
          node("strong", "", node("span", "score", scale[i]), names[label]),
          node("code", "", label), node("p", "", guide[field][i + 1])));
      });
      box.append(row);
    }
    $("rules").append(box);
  }
}

let id = null;
let state = defaultState();
let base = null;
let dirty = false;
let timer;
function notify(message) {
  clearTimeout(timer);
  $("notice").textContent = message;
  $("notice").hidden = false;
  timer = setTimeout(() => { $("notice").hidden = true; }, 3800);
}

function modal(title, content, size = "") {
  $("panel-title").textContent = title;
  $("panel-body").replaceChildren(content);
  $("panel").className = size;
  $("panel").showModal();
  $("panel-body").scrollTop = 0;
}

function checkState(s) {
  const validPage = n => Number.isInteger(n) && n >= 0 && n < pages;
  const unique = xs => Array.isArray(xs) && new Set(xs).size === xs.length;
  if (!isObject(s) || !validPage(s.page) || !["home", "work"].includes(s.view) ||
      typeof s.highlight !== "boolean" || !unique(s.confirmed) || !s.confirmed.every(validPage) ||
      !unique(s.flags) || s.flags.some(key => !pageIndex.has(key) || s.confirmed.includes(pageIndex.get(key))) ||
      !isObject(s.edits) || Object.entries(s.edits).some(([key, value]) => {
        const [field, original] = firstRatings.get(key) ?? [];
        return !field || value === original || !study.labels[field].includes(value);
      })) throw new Error("题号、确认进度或评级无效，请选择另一份进度备份。");
  return s;
}

function payload(kind) {
  return { schema_version: study.schema_version, kind, questionnaire_id: study.questionnaire_id, reviewer_id: id };
}

function readBackup(raw, expected) {
  const data = JSON.parse(raw);
  if (!isCurrent(data, "utility_progress") || (expected && data.reviewer_id !== expected)) {
    throw new Error("文件与本批问卷不匹配。请选择「效用审核-进度备份」JSON。");
  }
  checkState(data.state);
  return data;
}

function savedIds() {
  const found = new Set(id ? [id] : []);
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (key.startsWith(storagePrefix) && validReviewer(key.slice(storagePrefix.length))) {
        found.add(key.slice(storagePrefix.length));
      }
    }
  } catch { /* The current session still supports file backups. */ }
  return [...found].sort();
}

function warn(kind = "") {
  $("warning").hidden = !kind;
  $("retry").hidden = kind !== "storage";
  $("reload").hidden = kind !== "changed";
  $("warning-text").textContent = {
    storage: "浏览器未能保存进度。关闭前请下载备份，或重试保存。",
    changed: "其他标签页更新了此编号，自动保存已暂停。请先备份当前修改，再读取本地进度。",
    damaged: "上次的本地记录无法读取。请导入进度备份，或选用其他编号。",
  }[kind] ?? "";
  if (kind) $("save-message").textContent = "请检查保存状态";
}

function rememberId() {
  try { sessionStorage.setItem(storagePrefix + "active", id); } catch {}
  try { localStorage.setItem(storagePrefix + "active", id); } catch {}
}

function save() {
  if (!id) return;
  dirty = true;
  try {
    if (localStorage.getItem(storagePrefix + id) !== base) return warn("changed");
    const raw = JSON.stringify({ ...payload("utility_progress"), state });
    localStorage.setItem(storagePrefix + id, raw);
    base = raw;
    dirty = false;
    rememberId();
    warn();
    $("save-message").textContent = "已自动保存 · " + new Date().toLocaleTimeString("zh-CN", { hour12: false });
  } catch {
    warn("storage");
  }
}

function allowSwitch() {
  return !dirty || window.confirm("有未写入本地的进度。已备份并确定要离开当前答卷吗？");
}

function openSaved(nextId, initial = false) {
  if (!validReviewer(nextId) || (!initial && !allowSwitch())) return;
  try {
    const raw = localStorage.getItem(storagePrefix + nextId);
    const data = readBackup(raw, nextId);
    id = nextId;
    base = raw;
    state = data.state;
    dirty = false;
    warn();
    rememberId();
    $("save-message").textContent = "已恢复本地进度";
    $("panel").close();
    render();
  } catch {
    $("panel").close();
    warn("damaged");
  }
}

function createReviewer() {
  if (!allowSwitch()) return;
  const used = savedIds();
  let code;
  do {
    code = "";
    while (code.length < 5) {
      const n = crypto.getRandomValues(new Uint8Array(1))[0];
      if (n < 234) code += String.fromCharCode(65 + n % 26);
    }
  } while (used.includes(code));
  id = code;
  state = defaultState();
  base = null;
  $("panel").close();
  save();
  render();
}

function profiles() {
  const content = node("section", "profiles",
    node("p", "", "每人使用一个随机五位字母编号。选择本机的编号可继续填写。"),
    node("div", "actions", ...savedIds().map(k => button(k, () => {
      if (k === id) $("panel").close();
      else openSaved(k);
    }, k === id ? "selected" : ""))),
    node("div", "actions", button("生成新编号", createReviewer, "primary"),
      button("导入进度", () => $("file").click())));
  modal("审核员编号", content, "small");
}

async function importFile(file) {
  if (!file) return;
  try {
    const data = readBackup(await file.text());
    if (!allowSwitch()) return;
    const key = storagePrefix + data.reviewer_id;
    let raw = null;
    try { raw = localStorage.getItem(key); } catch {}
    if (raw && !window.confirm(`将用备份替换 ${data.reviewer_id} 的本机进度。确定继续吗？`)) return;
    id = data.reviewer_id;
    state = data.state;
    base = raw;
    $("panel").close();
    save();
    render();
    notify("已恢复编号 " + id + " 的进度。");
  } catch (err) {
    $("panel").close();
    notify(err instanceof SyntaxError ? "无法解析文件，请选择有效的 JSON 进度备份。" : err.message);
  } finally {
    $("file").value = "";
  }
}

function valueOf(item, target) {
  const key = keyFor(item, target);
  return state.edits[key] ?? firstRatings.get(key)[1];
}

function exportFinal() {
  if (!id || state.confirmed.length !== pages || state.flags.length) return;
  checkState(state);
  const responses = items.map(item => ({
    id: item.id,
    unit_retention: Object.fromEntries(item.units.map(u => [u.id, valueOf(item, u.id)])),
    ...Object.fromEntries(dimensions.map(field => [field, valueOf(item, field)])),
  }));
  download(`效用审核-正式答卷-${id}`, { ...payload("utility_response"), responses });
  notify("已发起下载，请将正式答卷 JSON 交给组织者。");
}

function context(item) {
  const place = node("div", "context", node("p", "muted", "仅显示 A 侧，保留原话轮编号。B 的回复均已隐藏。"));
  let current;
  for (const [tid, original, rewritten] of study.contexts[item.context]) {
    const row = node("div", "context-row", node("b", "", tid),
      ...[original, rewritten].map((text, i) => node("div", "", node("span", "fine", i ? "改写后 A" : "原始 A"),
        node("p", "utterance", text || "（空白）"))));
    if (tid === item.turn_id) {
      row.classList.add("target");
      current = row;
    }
    place.append(row);
  }
  modal(item.id + " · A 侧上下文", place);
  $("panel-body").scrollTop = Math.max(0, current.offsetTop - ($("panel-body").clientHeight - current.offsetHeight) / 2);
}

function rating(item, target, description) {
  const key = keyFor(item, target);
  const [field, original] = firstRatings.get(key);
  const group = node("div", "options");
  group.setAttribute("role", "radiogroup");
  group.setAttribute("aria-label", [item.id, description, titles[field]].filter(Boolean).join(" "));
  const controls = study.labels[field].map((value, i) => {
    const input = document.createElement("input");
    input.type = "radio";
    input.name = key;
    input.value = value;
    input.checked = valueOf(item, target) === value;
    input.setAttribute("aria-label", `${names[value]} ${scale[i]} 分${value === original ? " GPT 原评" : ""}`);
    input.addEventListener("change", () => {
      if (!input.checked) return;
      if (value === original) delete state.edits[key];
      else state.edits[key] = value;
      changed(item);
    });
    const label = node("label", value === original ? "original" : "", input,
      node("span", "choice", node("b", "", scale[i]), node("span", "", names[value])));
    label.title = `${value} · ${scale[i]} 分${value === original ? " · GPT 原评" : ""}\n${guide[field][i + 1]}`;
    return label;
  });
  group.append(...controls);
  return group;
}

function itemKeys(item) {
  return [...item.units.map(u => u.id), ...dimensions].map(target => keyFor(item, target));
}

function changed(item) {
  state.confirmed = state.confirmed.filter(page => page !== state.page);
  save();
  updateCard(item);
  updateProgress();
}

function updateCard(item) {
  const card = $("card-" + item.id);
  const flagged = state.flags.includes(item.id);
  const flag = card.querySelector(".flag");
  flag.setAttribute("aria-pressed", flagged);
  flag.textContent = flagged ? "取消待查" : "标记待查";
  card.classList.toggle("flagged", flagged);
  const count = itemKeys(item).filter(k => k in state.edits).length;
  card.querySelector(".reset").hidden = count === 0;
  card.querySelector(".edited").textContent = count ? "已改 " + count + " 项" : "";
}

function makeCard(item) {
  const card = node("article", "card");
  card.id = "card-" + item.id;
  card.setAttribute("aria-label", item.id);
  const reset = button("恢复原评", () => {
    for (const k of itemKeys(item)) delete state.edits[k];
    for (const radio of card.querySelectorAll("input")) {
      radio.checked = radio.value === firstRatings.get(radio.name)[1];
    }
    changed(item);
    card.querySelector(".flag").focus({ preventScroll: true });
  }, "quiet reset");
  const flag = button("标记待查", () => {
    if (state.flags.includes(item.id)) state.flags = state.flags.filter(k => k !== item.id);
    else state.flags.push(item.id);
    changed(item);
  }, "quiet flag");
  const head = node("header", "card-head", node("h2", "", item.id, node("span", "turn", "话轮 " + item.turn_id)),
    node("div", "actions", node("span", "edited"), reset, flag, button("上下文", () => context(item), "context-btn")));
  const versions = item.changes.map((segments, i) => {
    const text = node("p", "utterance", ...segments.map(([part, dif]) =>
      dif && part.trim() ? node("mark", "", part) : part));
    text.lang = "en";
    return node("div", i ? "after" : "before", node("h3", "", i ? "改写后 A" : "原始 A"), text);
  });
  const unitBox = node("div", "unit-box", node("h3", "", "信息保留度", node("span", "fine", "每个参考单元单独评分")));
  for (const u of item.units) {
    const quote = node("blockquote", "", u.quote);
    quote.hidden = true;
    const showQuote = button("引句", () => {
      quote.hidden = !quote.hidden;
      showQuote.setAttribute("aria-expanded", !quote.hidden);
      showQuote.textContent = quote.hidden ? "引句" : "收起";
    }, "quote quiet");
    showQuote.setAttribute("aria-expanded", "false");
    showQuote.title = u.quote;
    const desc = node("div", "unit-text", node("span", "unit-id", u.id), u.unit, " ", showQuote, quote);
    unitBox.append(node("div", "unit", desc, rating(item, u.id, u.id)));
  }
  const turns = node("div", "turns", ...dimensions.map(field =>
    node("div", "turn-score", node("h3", "", titles[field]), rating(item, field))));
  card.append(head, node("div", "comparison", ...versions), unitBox, turns);
  return card;
}

function nextPending() {
  for (let i = 1; i <= pages; i++) {
    const p = (state.page + i) % pages;
    if (!state.confirmed.includes(p)) return p;
  }
  return -1;
}

function jump(page) {
  if (page < 0 || page >= pages) return;
  $("panel").close();
  state.view = "work";
  state.page = page;
  save();
  render();
}

function home() {
  state.view = "home";
  save();
  render();
}

function confirmPage() {
  const blocked = pageItems(state.page).find(item => state.flags.includes(item.id));
  if (blocked) {
    const card = $("card-" + blocked.id);
    card.scrollIntoView({ block: "center" });
    card.querySelector(".flag").focus({ preventScroll: true });
    notify("请先核对 " + blocked.id + " 并取消待查标记。");
    return;
  }
  if (!state.confirmed.includes(state.page)) state.confirmed.push(state.page);
  const next = nextPending();
  if (next < 0) home();
  else jump(next);
}

function pageList() {
  const grid = node("div", "page-grid");
  for (let p = 0; p < pages; p++) {
    const marked = state.flags.some(k => pageIndex.get(k) === p);
    const done = state.confirmed.includes(p);
    const choice = button(String(p + 1), () => jump(p), marked ? "marked" : done ? "done" : "");
    if (p === state.page) choice.setAttribute("aria-current", "page");
    const batch = pageItems(p);
    choice.title = batch[0].id + " – " + batch.at(-1).id;
    choice.setAttribute("aria-label", `第 ${p + 1} 页，${marked ? "待查" : done ? "已确认" : "未确认"}`);
    grid.append(choice);
  }
  const tips = node("div", "actions legend",
    node("span", "done", "已确认 " + state.confirmed.length + " 页"),
    node("span", "marked", "待查 " + state.flags.length + " 条"),
    node("span", "muted", "边框标出当前页"));
  const list = node("div", "navigator", tips, grid);
  if (state.flags.length) list.append(node("div", "actions", "待查题目", ...state.flags.slice().sort().map(k =>
    button(k, () => {
      jump(pageIndex.get(k));
      $("card-" + k).scrollIntoView({ block: "center" });
    }))));
  modal("页码导航", list, "compact");
}

function updateProgress() {
  const count = state.confirmed.length * study.page_size;
  $("count").textContent = `已确认 ${count} / ${items.length}${state.flags.length ? " · 待查 " + state.flags.length : ""}`;
  $("meter").max = items.length;
  $("meter").value = count;
  if (state.view === "home") return;
  const complete = state.confirmed.includes(state.page);
  const flagged = state.flags.filter(k => pageIndex.get(k) === state.page).length;
  const edits = pageItems(state.page).flatMap(itemKeys).filter(k => k in state.edits).length;
  $("edits").textContent = `本页已改 ${edits} 项`;
  $("page-status").textContent = flagged ? `${flagged} 条待查` : complete ? "已确认" : "未确认";
  $("page-status").className = "badge " + (flagged ? "marked" : complete ? "done" : "");
  $("prev").disabled = state.page === 0;
  $("next").disabled = state.page === pages - 1;
  $("pending").hidden = nextPending() < 0;
  $("page-hint").textContent = flagged ? "请核对待查题目并取消标记" : complete ? "改选后需重新确认" : "已核对本页 5 条？";
  $("confirm").textContent = flagged ? "定位待查题目" : complete ? (count === items.length ? "返回导出答卷" : "继续审核") :
    state.confirmed.length === pages - 1 ? "确认本页并完成" : "确认本页并继续";
}

function render() {
  const work = !!id && state.view === "work";
  const finished = state.confirmed.length === pages;
  $("home").hidden = work;
  $("work").hidden = !work;
  $("help").hidden = !work;
  $("progress").hidden = $("backup").hidden = !id;
  $("reviewer").hidden = !id && !savedIds().length;
  $("offline").hidden = !$("reviewer").hidden;
  $("reviewer").textContent = id ? "审核员 " + id : "选择编号";
  $("items").replaceChildren();
  updateProgress();
  if (work) {
    $("page-title").textContent = `第 ${state.page + 1} / ${pages} 页`;
    $("highlight").checked = state.highlight;
    $("items").classList.toggle("plain", !state.highlight);
    for (const item of pageItems(state.page)) {
      $("items").append(makeCard(item));
      updateCard(item);
    }
    $("page-title").focus({ preventScroll: true });
  } else {
    $("home-title").textContent = finished ? "全部话轮已确认" : "对照两版 A 的发言，核对四项评分";
    $("intro").textContent = finished ?
      `共确认 ${items.length} 条话轮，调整 ${Object.keys(state.edits).length} 项。请导出正式答卷 JSON，交给组织者。` :
      "请独立判断每项预选的 GPT 等级。认同就保留，有分歧就改选。每页核对完 5 条后，点击页末的确认按钮。";
    $("start").textContent = finished ? "查看答卷" : id ? "继续审核" : "生成编号并开始";
    $("start").classList.toggle("primary", !finished);
    $("final").hidden = !finished;
    $("import").hidden = finished;
    $("save-hint").textContent = id ? "当前匿名编号 " + id + "。换设备前请备份进度，正式答卷请单独导出。" :
      "首次开始会随机分配五位字母编号。进度保存在本机，换设备前请备份。";
  }
  window.scrollTo(0, 0);
}

$("start").onclick = () => id ? jump(state.page) : createReviewer();
$("reviewer").onclick = profiles;
$("retry").onclick = save;
$("reload").onclick = () => openSaved(id);
$("home-link").onclick = home;
$("import").onclick = () => $("file").click();
$("file").onchange = event => importFile(event.target.files[0]);
$("backup").onclick = () => download(`效用审核-进度备份-${id}`, { ...payload("utility_progress"), state });
$("final").onclick = exportFinal;
$("prev").onclick = () => jump(state.page - 1);
$("next").onclick = () => jump(state.page + 1);
$("pages").onclick = pageList;
$("pending").onclick = () => jump(nextPending());
$("confirm").onclick = confirmPage;
$("highlight").onchange = event => {
  state.highlight = event.target.checked;
  $("items").classList.toggle("plain", !state.highlight);
  save();
};
$("help").onclick = () => {
  const help = $("guide").cloneNode(true);
  help.removeAttribute("id");
  help.querySelector("h2").remove();
  help.querySelector("#rules").removeAttribute("id");
  modal("评分手册", help);
};
$("close").onclick = () => $("panel").close();
window.addEventListener("beforeunload", e => {
  if (dirty) { e.preventDefault(); e.returnValue = true; }
});
window.addEventListener("storage", e => {
  if (id && e.key === storagePrefix + id && e.newValue !== base) warn("changed");
});

buildGuide();
$("scope").textContent = `${items.length} 条话轮　/　每页 ${study.page_size} 条　/　共 ${pages} 页`;
render();
try {
  const active = storagePrefix + "active";
  openSaved(sessionStorage.getItem(active) || localStorage.getItem(active), true);
} catch { /* Start a new session even with browser storage disabled. */ }
