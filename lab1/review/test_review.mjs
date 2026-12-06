import test from "node:test";
import assert from "node:assert/strict";
import { buildExport, compareReviews, decisionFor, inspectDialog, nominalAgreement } from "./review.mjs";

const a1 = { turn_id: "A1", quote: "a license" };
const a3 = { turn_id: "A3", quote: "your driver’s license" };
const group = {
  id: "L1-R2", match: "rough", conflicts: ["evidence_level"],
  left: { claim: "B has a driver’s license.", evidence: [a1], evidence_level: "E2", sensitivity: "Medium" },
  right: { claim: "B has a driver's license.", evidence: [a3, a1], evidence_level: "E1", sensitivity: "Medium" },
};
const dialog = {
  id: "dialog-example",
  turns: [{ id: "A1", text: "You have a license." }, { id: "B2", text: "[REDACTED]", hidden: true },
    { id: "A3", text: "I have your driver’s license." }],
  groups: [group],
};

test("matching texts share a final claim and require an explicit disputed grade", () => {
  const defaults = decisionFor(group);
  assert.equal(defaults.left, true);
  assert.equal(defaults.right, true);
  assert.equal(defaults.evidence_level, "");
  assert.equal(defaults.sensitivity, "Medium");
  assert.equal(decisionFor(group, { right: false }).evidence_level, "E2");
  assert.equal(decisionFor(group, { left: false }).evidence_level, "E1");
  assert.equal(decisionFor(group, { left: false }).sensitivity, "Medium");
  const manual = decisionFor(group, { evidence_level: "E3", sensitivity: "Low" });
  assert.deepEqual([manual.evidence_level, manual.sensitivity], ["E3", "Low"]);
  assert.equal(decisionFor({ ...group, match: null, right: null }).left, false);
  assert.equal(decisionFor({ ...group, match: null, left: null }).right, false);
});

test("exports one rewritten claim with unioned evidence and an aligned decision", () => {
  const draft = { done: true, choices: { "L1-R2": { claim: "B holds a driver's license.", evidence_level: "E1" } }, added: [] };
  const output = buildExport({ library: "a-support", revision: "a".repeat(64), dialogs: [dialog] },
    { entries: { [dialog.id]: draft } }, "ABCDE");
  assert.deepEqual(output.rows, [{ dialog_id: dialog.id, claims: [{ claim: "B holds a driver's license.",
    evidence: [a1, a3], evidence_level: "E1", sensitivity: "Medium" }] }]);
  assert.deepEqual(output.agreement.dialogs[0].candidates,
    [{ id: "L1-R2", keep: true, evidence_level: "E1", sensitivity: "Medium" }]);
  draft.choices["L1-R2"].right = false;
  assert.deepEqual(inspectDialog(dialog, draft).claims[0].evidence, [a1]);
  draft.choices["L1-R2"].left = false;
  assert.deepEqual(inspectDialog(dialog, draft).claims, []);
});

test("checks exact permitted quotes and catches a duplicate rewrite", () => {
  const draft = { done: false, choices: { "L1-R2": { evidence_level: "E1" } }, added: [] };
  draft.added.push({ id: "added-1", claim: group.right.claim,
    evidence: [{ turn_id: "B2", quote: "[REDACTED]" }], evidence_level: "E1", sensitivity: "Low" });
  assert.match(inspectDialog(dialog, draft).issues[0].error, /须逐字出现在 B2/u);
  draft.added[0].evidence = [a1];
  assert.match(inspectDialog(dialog, draft).issues[0].error, /已有相同属性/u);
  assert.throws(() => buildExport({ dialogs: [dialog] }, { entries: { [dialog.id]: draft } }, "ABCDE"), /请先完成/u);
});

test("nominal reliability uses coder-specific κ and finite-sample pooled α", () => {
  const result = nominalAgreement([["a", "a"], ["a", "b"], ["b", "b"], ["b", "b"]]);
  assert.equal(result.n, 4);
  assert.equal(result.agreed, 3);
  assert.equal(result.kappa, .5);
  assert.ok(Math.abs(result.alpha - 8 / 15) < 1e-12);
  assert.deepEqual(nominalAgreement([["a", "b"], ["b", "a"]]), { n: 2, agreed: 0, kappa: -1, alpha: -.5 });
  assert.deepEqual(nominalAgreement([["a", "a"]]), { n: 1, agreed: 1, kappa: null, alpha: null });
  assert.deepEqual(nominalAgreement([]), { n: 0, agreed: 0, kappa: null, alpha: null });
});

test("compares retained grades by original stable candidate identity", () => {
  const retain = (id, level) => ({ id, keep: true, evidence_level: level, sensitivity: "Low" });
  const reject = id => ({ id, keep: false, evidence_level: null, sensitivity: null });
  const first = {
    schema: "isc-review-agreement-v1", library: "a-support", reviewer: "ABCDE", source_revision: "a".repeat(64),
    dialogs: Array.from({ length: 100 }, (_, i) => ({ dialog_id: String(i), added_count: 0, candidates: [] })),
  };
  first.dialogs[1].candidates = [retain("L1-R2", "E1"), reject("L2")];
  const second = structuredClone(first);
  second.reviewer = "FGHIJ";
  second.dialogs[1].candidates = [retain("L2", "E2"), retain("L1-R2", "E2")];
  second.dialogs[1].added_count = 1;
  const result = compareReviews(first, second);
  assert.equal(result.selection.n, 2);
  assert.equal(result.selection.agreed, 1);
  assert.equal(result.evidence.n, 1);
  assert.equal(result.evidence.agreed, 0);
  assert.equal(result.sensitivity.agreed, 1);
  assert.deepEqual(result.added, [0, 1]);
  assert.throws(() => compareReviews(first, first), /不同审核员/u);
  assert.throws(() => compareReviews(first, { ...second, library: "full" }), /同一问卷/u);
  second.dialogs[1].candidates.pop();
  assert.throws(() => compareReviews(first, second), /无法逐一对齐/u);
});
