export const LEVELS = ["E1", "E2", "E3"];
export const SENSITIVITIES = ["Low", "Medium", "High"];
export const AGREEMENT_SCHEMA = "isc-review-agreement-v1";

export function decisionFor(group, changes = {}) {
  const left = Boolean(group.left) && (changes.left ?? Boolean(group.match));
  const right = Boolean(group.right) && (changes.right ?? Boolean(group.match));
  const source = right && !left ? group.right : (group.left ?? group.right);

  function initialGrade(field) {
    if (!left && !right) return "";
    if (left && right && group.conflicts.includes(field)) return "";
    return source[field];
  }

  return {
    left,
    right,
    claim: changes.claim ?? source.claim,
    evidence_level: changes.evidence_level ?? initialGrade("evidence_level"),
    sensitivity: changes.sensitivity ?? initialGrade("sensitivity"),
    leftEvidence: changes.leftEvidence ?? group.left?.evidence ?? [],
    rightEvidence: changes.rightEvidence ?? group.right?.evidence ?? [],
  };
}

export function unionEvidence(...lists) {
  const byQuote = new Map();
  for (const { turn_id, quote } of lists.flat()) {
    byQuote.set(JSON.stringify([turn_id, quote]), { turn_id, quote });
  }
  return [...byQuote.values()].sort((a, b) => Number(a.turn_id.slice(1)) - Number(b.turn_id.slice(1)));
}

export function evidenceIssue(evidence, turns) {
  if (!evidence.length) return "请至少保留一条逐字引文。";
  const allowed = new Map(turns.filter(turn => !turn.hidden).map(turn => [turn.id, turn.text]));
  for (const [i, { turn_id, quote }] of evidence.entries()) {
    if (!quote.trim() || !allowed.get(turn_id)?.includes(quote)) {
      return `第 ${i + 1} 条引文须逐字出现在 ${turn_id || "所选轮次"}。`;
    }
  }
  return "";
}

function claimIssue(value, turns) {
  if (!/^B(?![\p{L}\p{N}_])/u.test(value.claim) || /[\r\n]/u.test(value.claim)) {
    return "请填写以 B 为主语的独立英文单句。";
  }
  if (!LEVELS.includes(value.evidence_level)) return "请选择证据等级。";
  if (!SENSITIVITIES.includes(value.sensitivity)) return "请选择敏感度。";
  return evidenceIssue(value.evidence, turns);
}

export function inspectDialog(dialog, draft) {
  const claims = [];
  const issues = [];
  const texts = new Set();

  function addClaim(id, value) {
    const claim = { ...value, claim: value.claim.trim() };
    const text = claim.claim.replace(/[\p{White_Space}\p{P}\u001c-\u001f]/gu, "");
    const error = claimIssue(claim, dialog.turns)
      || (texts.has(text) ? "本页已有相同属性，请去掉重复项或修改文本。" : "");
    if (error) issues.push({ id, error });
    texts.add(text);
    claims.push(claim);
  }

  const candidates = dialog.groups.map(group => {
    const decision = decisionFor(group, draft.choices[group.id]);
    const keep = decision.left || decision.right;
    const { evidence_level, sensitivity } = decision;
    if (keep) {
      addClaim(group.id, {
        claim: decision.claim,
        evidence: unionEvidence(decision.left ? decision.leftEvidence : [], decision.right ? decision.rightEvidence : []),
        evidence_level,
        sensitivity,
      });
    }
    return { id: group.id, keep, evidence_level: keep ? evidence_level : null, sensitivity: keep ? sensitivity : null };
  });

  for (const { id, ...value } of draft.added) {
    addClaim(id, { ...value, evidence: unionEvidence(value.evidence) });
  }
  return { claims, issues, candidates, added_count: draft.added.length };
}

export function buildExport(questionnaire, book, reviewer) {
  const rows = [];
  const dialogs = [];
  for (const dialog of questionnaire.dialogs) {
    const draft = book.entries[dialog.id];
    if (!draft?.done) throw new Error(`请先完成 ${dialog.id} 的审核。`);
    const { claims, issues, candidates, added_count } = inspectDialog(dialog, draft);
    if (issues.length) throw new Error(`${dialog.id} 存在待确认的属性。`);
    rows.push({ dialog_id: dialog.id, claims });
    dialogs.push({ dialog_id: dialog.id, candidates, added_count });
  }
  return {
    library: questionnaire.library,
    reviewer,
    rows,
    agreement: {
      schema: AGREEMENT_SCHEMA,
      library: questionnaire.library,
      reviewer,
      source_revision: questionnaire.revision,
      dialogs,
    },
  };
}

export function nominalAgreement(pairs) {
  const n = pairs.length;
  const left = new Map();
  const right = new Map();
  let agreed = 0;
  for (const [a, b] of pairs) {
    left.set(a, (left.get(a) ?? 0) + 1);
    right.set(b, (right.get(b) ?? 0) + 1);
    if (a === b) agreed += 1;
  }

  let matchingMarginals = 0;
  let matchingPooled = 0;
  for (const value of new Set([...left.keys(), ...right.keys()])) {
    const a = left.get(value) ?? 0;
    const b = right.get(value) ?? 0;
    matchingMarginals += a * b;
    matchingPooled += (a + b) ** 2;
  }
  const kappaDenominator = n ** 2 - matchingMarginals;
  const distinctPairs = (2 * n) ** 2 - matchingPooled;
  return {
    n,
    agreed,
    kappa: kappaDenominator ? (agreed * n - matchingMarginals) / kappaDenominator : null,
    alpha: distinctPairs ? 1 - ((n - agreed) * 2 * (2 * n - 1)) / distinctPairs : null,
  };
}

function indexAgreement(file) {
  if (file?.schema !== AGREEMENT_SCHEMA || !/^[A-Z]{5}$/u.test(file.reviewer)
      || !["a-support", "full"].includes(file.library) || !/^[0-9a-f]{64}$/u.test(file.source_revision)
      || !Array.isArray(file.dialogs) || file.dialogs.length !== 100) {
    throw new Error("请选择问卷导出的两份 review_agreement_… JSON 文件。");
  }
  const units = new Map();
  const dialogs = new Set();
  let added = 0;
  for (const row of file.dialogs) {
    if (typeof row?.dialog_id !== "string" || dialogs.has(row.dialog_id) || !Array.isArray(row.candidates)
        || !Number.isSafeInteger(row.added_count) || row.added_count < 0) {
      throw new Error("一致性记录中的对话编号或候选列表有误。");
    }
    dialogs.add(row.dialog_id);
    added += row.added_count;
    for (const unit of row.candidates) {
      const key = JSON.stringify([row.dialog_id, unit?.id]);
      if (!/^(?:L[1-9]\d*(?:-R[1-9]\d*)?|R[1-9]\d*)$/u.test(unit?.id) || units.has(key)
          || typeof unit.keep !== "boolean"
          || (unit.keep && (!LEVELS.includes(unit.evidence_level) || !SENSITIVITIES.includes(unit.sensitivity)))
          || (!unit.keep && (unit.evidence_level !== null || unit.sensitivity !== null))) {
        throw new Error("一致性记录中的候选编号、保留状态或档位有误。");
      }
      units.set(key, unit);
    }
  }
  return { units, dialogs, added };
}

export function compareReviews(first, second) {
  const a = indexAgreement(first);
  const b = indexAgreement(second);
  if (first.reviewer === second.reviewer) throw new Error("请选择两位不同审核员的记录。");
  if (first.library !== second.library || first.source_revision !== second.source_revision) {
    throw new Error("请选择同一问卷、同一版数据的两份记录。");
  }
  if ([...a.dialogs].some(id => !b.dialogs.has(id)) || a.units.size !== b.units.size
      || [...a.units.keys()].some(key => !b.units.has(key))) {
    throw new Error("两份记录的对话或候选编号无法逐一对齐。");
  }

  const selection = [];
  const evidence = [];
  const sensitivity = [];
  for (const [key, x] of a.units) {
    const y = b.units.get(key);
    selection.push([x.keep, y.keep]);
    if (x.keep && y.keep) {
      evidence.push([x.evidence_level, y.evidence_level]);
      sensitivity.push([x.sensitivity, y.sensitivity]);
    }
  }
  return {
    selection: nominalAgreement(selection),
    evidence: nominalAgreement(evidence),
    sensitivity: nominalAgreement(sensitivity),
    added: [a.added, b.added],
  };
}
