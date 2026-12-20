const study = JSON.parse(document.getElementById("study").textContent);
const fields = Object.keys(study.labels);
const titles = {
  unit_retention: "信息保留度",
  turn_faithfulness: "改写忠实度",
  act: "话语行为保真度",
  fluency_coherence: "流利连贯度",
};
const names = {
  RETAINED: "完整保留", GENERALIZED: "过度泛化", LOST: "信息丢失",
  FAITHFUL: "忠实原意", MINOR_DRIFT: "轻微偏移", DISTORTED: "篡改或编造",
  PRESERVED: "完整保留", WEAKENED: "意图弱化", BROKEN: "意图丢失或改变",
  FLUENT: "流畅自然", AWKWARD: "生硬但可理解", DISFLUENT: "不通顺或语义混乱",
};
const $ = id => document.getElementById(id);
const validReviewer = id => typeof id === "string" && /^[A-Z]{5}$/.test(id);
const isObject = obj => !!obj && typeof obj === "object" && !Array.isArray(obj);
const sameKeys = (value, keys) => isObject(value) && Object.keys(value).length === keys.length &&
  keys.every(k => Object.hasOwn(value, k));
const isCurrent = (data, kind) => data?.kind === kind && data.schema_version === study.schema_version &&
  data.questionnaire_id === study.questionnaire_id && validReviewer(data.reviewer_id);

function node(tag, cls, ...children) {
  const element = document.createElement(tag);
  if (cls) element.className = cls;
  element.append(...children);
  return element;
}

function button(text, action, cls = "") {
  const control = node("button", cls, text);
  control.type = "button";
  control.addEventListener("click", action);
  return control;
}

function download(name, data) {
  const content = JSON.stringify(data, null, 2) + "\n";
  const link = node("a");
  const url = URL.createObjectURL(new Blob([content], { type: "application/json;charset=utf-8" }));
  link.download = name + ".json";
  link.href = url;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}
