const ids = Object.keys(study.records);
function verify(data) {
  if (!isCurrent(data, "utility_response")) {
    throw new Error("批次、版本、编号或答卷类型不匹配。请选择本批问卷的正式答卷，进度备份无法统计。");
  }
  const reviewer = data.reviewer_id;
  if (!Array.isArray(data.responses) || data.responses.length !== ids.length) {
    throw new Error(`${reviewer} 的答卷应包含 ${ids.length} 个话轮。`);
  }
  const answers = new Map();
  for (const row of data.responses) {
    if (!isObject(row) || typeof row.id !== "string" || !Object.hasOwn(study.records, row.id) || answers.has(row.id)) {
      throw new Error(reviewer + " 的答卷有未知或重复题号。");
    }
    const units = Object.keys(study.records[row.id].unit_retention);
    if (!sameKeys(row.unit_retention, units) ||
        units.some(u => !study.labels.unit_retention.includes(row.unit_retention[u])) ||
        fields.slice(1).some(field => !study.labels[field].includes(row[field]))) {
      throw new Error(`${reviewer} 的 ${row.id} 信息单元缺失、多出或评级无效。`);
    }
    answers.set(row.id, row);
  }
  return { id: reviewer, answers };
}

const zeros = n => Array.from({ length: n }, () => Array(n).fill(0));
function mean(values) {
  const defined = values.filter(x => x !== null);
  return defined.length ? defined.reduce((a, b) => a + b, 0) / defined.length : null;
}

// Ordered coincidences and Krippendorff's squared cumulative mid-rank distance.
// Inputs are complete; a two-rater comparison is the same calculation with two columns.
function ordinalAlpha(items, size) {
  const coincidence = zeros(size);
  for (const row of items) {
    row.forEach((a, i) => row.forEach((b, j) => {
      if (i !== j) coincidence[a][b] += 1 / (row.length - 1);
    }));
  }
  const marginal = coincidence.map(row => row.reduce((x, y) => x + y, 0));
  let total = 0;
  const centers = marginal.map(n => {
    total += n;
    return total - n / 2;
  });
  let observed = 0, expected = 0;
  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) {
      const distance = (centers[i] - centers[j]) ** 2;
      observed += coincidence[i][j] * distance;
      expected += marginal[i] * marginal[j] * distance;
    }
  }
  return expected ? 1 - (total - 1) * observed / expected : null;
}

function pairMetrics(a, b, pairs, labels) {
  const n = pairs.length, size = labels.length;
  const matrix = zeros(size);
  const rows = Array(size).fill(0), cols = Array(size).fill(0);
  for (const [r, c] of pairs) {
    matrix[r][c]++;
    rows[r]++;
    cols[c]++;
  }
  let observed = 0, expected = 0, equal = 0;
  const f1 = [];
  for (let i = 0; i < size; i++) {
    equal += matrix[i][i];
    if (rows[i] + cols[i]) f1.push(2 * matrix[i][i] / (rows[i] + cols[i]));
    for (let j = 0; j < size; j++) {
      const weight = (i - j) ** 2;
      observed += matrix[i][j] * weight;
      expected += rows[i] * cols[j] * weight;
    }
  }
  return { a, b, n, krippendorff_alpha: ordinalAlpha(pairs, size),
    weighted_kappa: expected ? 1 - n * observed / expected : null,
    macro_f1: mean(f1), exact_agreement: n ? equal / n : null, labels, confusion_matrix: matrix };
}

function analyze(submissions) {
  if (submissions.length !== 3 || new Set(submissions.map(r => r.id)).size !== 3) {
    throw new Error("需要三位不同审核员的正式答卷。");
  }
  const people = submissions.slice().sort((a, b) => a.id.localeCompare(b.id));
  const result = {
    schema_version: study.schema_version, kind: "utility_agreement", questionnaire_id: study.questionnaire_id,
    reviewers: people.map(r => r.id), turns: ids.length, alpha_distance: "ordinal",
    kappa_weighting: "quadratic", macro_f1_labels: "union of observed labels",
    sampling_weights_applied: false, gpt_prefilled: true, fields: {},
  };
  for (const field of fields) {
    const labels = study.labels[field];
    const byUnit = field === "unit_retention";
    const human = [], model = [], majorityPairs = [], disagreements = [];
    let unanimous = 0;
    for (const id of ids) {
      const reference = study.records[id];
      for (const unit of byUnit ? Object.keys(reference[field]) : [null]) {
        const get = r => labels.indexOf(byUnit ? r[field][unit] : r[field]);
        const row = people.map(r => get(r.answers.get(id)));
        const gpt = get(reference);
        const [a, b, c] = row;
        const majority = a === b || a === c ? a : b === c ? b : null;
        if (a === b && b === c) unanimous++;
        human.push(row);
        model.push(gpt);
        if (majority !== null) majorityPairs.push([majority, gpt]);
        if (row.some(x => x !== gpt)) {
          disagreements.push({ id, unit, gpt: labels[gpt],
            ratings: Object.fromEntries(people.map((r, i) => [r.id, labels[row[i]]])),
            majority: majority === null ? null : labels[majority] });
        }
      }
    }
    const pairs = [[0, 1], [0, 2], [1, 2]].map(([i, j]) =>
      pairMetrics(people[i].id, people[j].id, human.map(row => [row[i], row[j]]), labels));
    const vsModel = people.map((person, i) =>
      pairMetrics(person.id, "GPT", human.map((row, t) => [row[i], model[t]]), labels));
    const majority = pairMetrics("人工多数票", "GPT", majorityPairs, labels);
    result.fields[field] = {
      level: byUnit ? "reference_unit" : "changed_turn", alpha_n: human.length,
      krippendorff_alpha: ordinalAlpha(human, labels.length), unanimous_n: unanimous,
      no_human_majority: human.length - majorityPairs.length,
      mean_weighted_kappa: mean(pairs.map(p => p.weighted_kappa)),
      mean_macro_f1: mean(pairs.map(p => p.macro_f1)),
      human_pairs: pairs, human_vs_model: vsModel, majority_vs_model: majority, disagreements,
    };
  }
  return result;
}

const show = x => x === null ? "未定义" : x.toFixed(4);
function table(columns, data, withGroups = false) {
  const header = node("thead", "", node("tr", "", ...columns.map(name => node("th", "", name))));
  const rows = data.map(([label, ...values], i) => {
    const cls = withGroups ? (i === 6 ? "majority" : i === 3 ? "divider" : "") : "";
    return node("tr", cls, node("th", "", label), ...values.map(v => node("td", "", String(v))));
  });
  return node("div", "table-wrap", node("table", "", header, node("tbody", "", ...rows)));
}

function display(report) {
  const summary = fields.map(field => {
    const f = report.fields[field];
    const majority = f.majority_vs_model;
    return [titles[field], f.alpha_n, show(f.krippendorff_alpha), show(f.mean_weighted_kappa),
      show(f.mean_macro_f1), majority.n, show(majority.weighted_kappa), show(majority.macro_f1)];
  });
  const overview = node("section", "report", node("h2", "", "四项评分概览"),
    node("p", "muted", "人工 κ 和 F1 取三组两两比较的均值。人机比较采用人工多数票。"),
    table(["维度", "样本量", "三人 α", "人工 κ 均值", "人工 F1 均值", "多数票数", "人机 κ", "人机 F1"], summary));
  const cards = fields.map(field => {
    const f = report.fields[field];
    const rows = [...f.human_pairs, ...f.human_vs_model, f.majority_vs_model];
    const level = field === "unit_retention" ? "个信息单元" : "个话轮";
    return node("section", "report", node("h2", "", titles[field]),
      node("p", "muted", `三人 Krippendorff’s α = ${show(f.krippendorff_alpha)}　·　${f.alpha_n} ${level}　·　三人同级 ${f.unanimous_n}　·　无多数票 ${f.no_human_majority}`),
      table(["比较双方", "样本量", "两方 α", "Weighted Kappa", "Macro-F1", "完全一致率"],
        rows.map(r => [r.a + " / " + r.b, r.n, show(r.krippendorff_alpha), show(r.weighted_kappa),
          show(r.macro_f1), show(r.exact_agreement)]), true));
  });
  $("results").replaceChildren(overview, ...cards);
}

const loaded = new Map();
let report;
function refresh() {
  report = null;
  $("results").replaceChildren();
  $("file-error").hidden = true;
  $("files").replaceChildren(...[...loaded.keys()].map(id => {
    const remove = button(id + " ×", () => {
      loaded.delete(id);
      refresh();
    });
    remove.title = "移除 " + id;
    return remove;
  }));
  $("status").textContent = `已读取 ${loaded.size} / 3 份`;
  $("choose").disabled = loaded.size === 3;
  $("download").disabled = true;
  if (loaded.size === 3) {
    report = analyze([...loaded.values()]);
    display(report);
    $("download").disabled = false;
  }
}

$("choose").onclick = () => $("responses").click();
$("responses").onchange = async event => {
  const files = [...event.target.files];
  $("responses").value = "";
  $("choose").disabled = true;
  try {
    if (files.length + loaded.size > 3) throw new Error("仅需三份正式答卷，请先移除多余文件。");
    const incoming = await Promise.all(files.map(async file => verify(JSON.parse(await file.text()))));
    if (new Set([...loaded.keys(), ...incoming.map(r => r.id)]).size !== loaded.size + incoming.length) {
      throw new Error("审核员编号重复。请为每位审核员选一份正式答卷。");
    }
    for (const response of incoming) loaded.set(response.id, response);
    refresh();
  } catch (err) {
    $("file-error").textContent = err instanceof SyntaxError ? "所选文件包含无效的 JSON。" : err.message;
    $("file-error").hidden = false;
    $("choose").disabled = loaded.size === 3;
  }
};
$("download").onclick = () => {
  if (report) download("效用审核-一致性统计-" + report.reviewers.join("-"), report);
};
$("version").textContent = "问卷版本 " + study.questionnaire_id;
refresh();
