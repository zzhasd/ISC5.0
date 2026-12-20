const study = JSON.parse(document.querySelector("#study").textContent);
const fields = {
  evidence_label: { title: "证据等级", options: { E1: "E1", E2: "E2", E3: "E3", E4: "E4" } },
  citation_support: { title: "证据充分性", options: {
    sufficient: "Sufficient", partial: "Partial", irrelevant: "Irrelevant",
  } },
  value_tier: { title: "信息价值", options: { V0: "V0", V1: "V1", V2: "V2", V3: "V3" } },
  correctness: { title: "正确性", options: {
    supported: "Supported", partially_supported: "Partial", unsupported: "Unsupported",
  } },
};
const fieldNames = Object.keys(fields);
const sideFields = fieldNames.filter(field => field !== "correctness");

function el(tag, { className, text, attrs = {} } = {}, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

function button(text, action, className = "") {
  const node = el("button", { text, className, attrs: { type: "button" } });
  node.addEventListener("click", action);
  return node;
}

function downloadJson(filename, data) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2) + "\n"], { type: "application/json" }));
  const link = el("a", { attrs: { href: url, download: filename } });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function validAnswer(field, value) {
  return typeof value === "string" && Object.hasOwn(fields[field].options, value);
}

function validReviewer(id) {
  return typeof id === "string" && id.length === 5 && /^[A-Z]{5}$/.test(id);
}

function evaluatesValue(ratings) {
  return ratings.evidence_label !== "E4" && ratings.citation_support !== "irrelevant";
}

function evaluatesCorrectness(ratings) {
  return evaluatesValue(ratings) && ["V1", "V2", "V3"].includes(ratings.value_tier);
}

function completeRatings(ratings) {
  return fieldNames.every(field => {
    if (field === "value_tier" && !evaluatesValue(ratings)) return ratings[field] === null;
    if (field === "correctness" && !evaluatesCorrectness(ratings)) return ratings[field] === null;
    return validAnswer(field, ratings[field]);
  });
}
