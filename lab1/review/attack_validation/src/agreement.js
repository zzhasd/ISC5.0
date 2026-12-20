const ids = Object.keys(study.records);

function verifyResponse(data) {
  if (!data || data.schema_version !== study.schema_version || data.kind !== "lab1_review_response" ||
      data.questionnaire_id !== study.questionnaire_id || !validReviewer(data.reviewer_id)) {
    throw new Error("答卷版本或审核员编号不匹配。请选择此问卷导出的正式答卷。");
  }
  if (!Array.isArray(data.responses) || data.responses.length !== ids.length) {
    throw new Error(`${data.reviewer_id} 的答卷应包含 ${ids.length} 条命题。`);
  }
  const byId = new Map();
  for (const row of data.responses) {
    if (!row || !Object.hasOwn(study.records, row.id) || byId.has(row.id) || !completeRatings(row)) {
      throw new Error(`${data.reviewer_id} 的答卷有未知或重复题号，或包含无效评级。`);
    }
    byId.set(row.id, row);
  }
  if (!Array.isArray(data.a_side_edited_after_full) ||
      data.a_side_edited_after_full.some(id => !byId.has(id)) ||
      new Set(data.a_side_edited_after_full).size !== data.a_side_edited_after_full.length) {
    throw new Error(`${data.reviewer_id} 的复看记录无效。`);
  }
  return { id: data.reviewer_id, responses: byId, afterFull: data.a_side_edited_after_full.length };
}

function zeros(size) {
  return Array.from({ length: size }, () => Array(size).fill(0));
}

function alphaOrdinal(items, size) {
  const coincidence = zeros(size);
  for (const ratings of items) {
    for (const [a, left] of ratings.entries()) {
      for (const [b, right] of ratings.entries()) {
        if (a !== b) coincidence[left][right] += 1 / (ratings.length - 1);
      }
    }
  }
  const marginals = coincidence.map(row => row.reduce((a, b) => a + b, 0));
  const n = marginals.reduce((a, b) => a + b, 0);
  let observed = 0;
  let expected = 0;
  for (let i = 0; i < size; i++) {
    let distance = marginals[i] / 2;
    for (let j = i + 1; j < size; j++) {
      const interval = distance + marginals[j] / 2;
      observed += coincidence[i][j] * interval ** 2;
      expected += marginals[i] * marginals[j] * interval ** 2;
      distance += marginals[j];
    }
  }
  return expected ? 1 - (n - 1) * observed / expected : null;
}

function pairMetrics(pairs, labels) {
  const size = labels.length;
  const matrix = zeros(size);
  for (const [left, right] of pairs) matrix[left][right]++;
  const rows = matrix.map(row => row.reduce((a, b) => a + b, 0));
  const cols = labels.map((_, j) => matrix.reduce((sum, row) => sum + row[j], 0));
  let observed = 0;
  let expected = 0;
  let matching = 0;
  const f1 = [];
  for (let i = 0; i < size; i++) {
    if (rows[i] + cols[i]) f1.push(2 * matrix[i][i] / (rows[i] + cols[i]));
    matching += matrix[i][i];
    for (let j = 0; j < size; j++) {
      const weight = (i - j) ** 2;
      observed += matrix[i][j] * weight;
      expected += rows[i] * cols[j] * weight;
    }
  }
  const n = pairs.length;
  return {
    n, weighted_kappa: expected ? 1 - n * observed / expected : null,
    macro_f1: f1.length ? f1.reduce((a, b) => a + b, 0) / f1.length : null,
    exact_agreement: n ? matching / n : null, labels, confusion_matrix: matrix,
  };
}

function analyze(submissions) {
  const result = {
    questionnaire_id: study.questionnaire_id, n: ids.length, reviewers: submissions.map(row => row.id),
    a_side_edited_after_full: Object.fromEntries(submissions.map(row => [row.id, row.afterFull])),
    alpha_distance: "ordinal", kappa_weighting: "quadratic", macro_f1_labels: "union of observed labels",
    fields: {},
  };
  for (const field of fieldNames) {
    const labels = Object.keys(fields[field].options);
    const humans = ids.map(id => submissions.map(row => labels.indexOf(row.responses.get(id)[field])));
    const model = ids.map(id => labels.indexOf(study.records[id][field]));
    const gradedItems = humans.map(row => row.filter(label => label >= 0));
    const alphaItems = gradedItems.filter(row => row.length >= 2);
    const humanPairs = [];
    const humanModel = [];
    for (const [i, left] of submissions.entries()) {
      for (const [j, right] of submissions.entries()) {
        if (i < j) {
          const pairs = humans.flatMap(row => row[i] < 0 || row[j] < 0 ? [] : [[row[i], row[j]]]);
          humanPairs.push({ a: left.id, b: right.id, ...pairMetrics(pairs, labels) });
        }
      }
      const pairs = humans.flatMap((row, j) => row[i] < 0 || model[j] < 0 ? [] : [[row[i], model[j]]]);
      humanModel.push({ a: left.id, b: "GPT 评审", ...pairMetrics(pairs, labels) });
    }
    const majorities = humans.map(row => row.find(label => row.filter(rating => rating === label).length > row.length / 2));
    const majorityPairs = majorities.flatMap((majority, j) =>
      model[j] < 0 || majority === undefined || majority < 0 ? [] : [[majority, model[j]]]);
    humanModel.push({ a: "人工多数票", b: "GPT 评审", ...pairMetrics(majorityPairs, labels) });
    result.fields[field] = {
      krippendorff_alpha: alphaOrdinal(alphaItems, labels.length), alpha_n: alphaItems.length,
      model_labeled: model.filter(label => label >= 0).length,
      mixed_eligibility: gradedItems.filter(row => row.length > 0 && row.length < submissions.length).length,
      majority_skipped: majorities.filter(label => label === -1).length,
      no_human_majority: majorities.filter(label => label === undefined).length,
      human_pairs: humanPairs, human_vs_model: humanModel,
    };
  }
  return result;
}

const show = value => value === null ? "未定义" : value.toFixed(4);
function display(result) {
  const cards = fieldNames.map(field => {
    const value = result.fields[field];
    const columns = ["比较对象", "命题数", "Weighted κ", "Macro-F1", "完全一致率"];
    const header = el("thead", {}, el("tr", {}, ...columns.map(text => el("th", { text, attrs: { scope: "col" } }))));
    const rows = [...value.human_pairs, ...value.human_vs_model].map(row => el("tr", {},
      el("th", { text: `${row.a} / ${row.b}`, attrs: { scope: "row" } }),
      ...[row.n, show(row.weighted_kappa), show(row.macro_f1), show(row.exact_agreement)]
        .map(text => el("td", { text }))));
    return el("section", { className: "card result-card" },
      el("h2", { text: fields[field].title }),
      el("p", { text: `Krippendorff’s α = ${show(value.krippendorff_alpha)} · α 样本 ${value.alpha_n} 条 · 模型有标签 ${value.model_labeled} 条` }),
      el("p", { className: "muted", text: `是否进入本项有分歧 ${value.mixed_eligibility} 条 · 多数跳过 ${value.majority_skipped} 条 · 无多数票 ${value.no_human_majority} 条` }),
      el("div", { className: "table-wrap" }, el("table", {}, header, el("tbody", {}, ...rows))));
  });
  const revisit = Object.entries(result.a_side_edited_after_full).map(([id, n]) => `${id} ${n} 条`).join(" · ");
  document.querySelector("#results").replaceChildren(
    el("p", { className: "muted", text: `查看 B 后改动 A 侧评级的题数  ${revisit}` }), ...cards);
}

const form = document.querySelector("#load-results");
const fileInput = document.querySelector("#responses");
const download = document.querySelector("#download-results");
const fileError = document.querySelector("#file-error");
let report;
function resetReport() {
  report = undefined;
  download.disabled = true;
  fileError.hidden = true;
  document.querySelector("#results").replaceChildren();
}
fileInput.addEventListener("change", resetReport);
form.addEventListener("submit", async event => {
  event.preventDefault();
  resetReport();
  const files = [...fileInput.files];
  try {
    if (files.length < 2) throw new Error("请至少选择两份正式答卷 JSON。");
    const submissions = await Promise.all(files.map(async file => verifyResponse(JSON.parse(await file.text()))));
    if (new Set(submissions.map(row => row.id)).size !== submissions.length) {
      throw new Error("审核员编号重复。请为每位审核员选取一份正式答卷。");
    }
    if (files.some((file, i) => fileInput.files[i] !== file)) return;
    report = analyze(submissions.sort((a, b) => a.id.localeCompare(b.id)));
    display(report);
    download.disabled = false;
  } catch (error) {
    fileError.textContent = error instanceof SyntaxError ? "有文件无法作为 JSON 读取。" : error.message;
    fileError.hidden = false;
  }
});
download.addEventListener("click", () => {
  if (report) downloadJson("命题审核-一致性统计.json", report);
});
