"""Offline regression tests for the Lab 2 utility protocol. No judge login required."""

import io
import json
import math
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

if __package__:
    from . import eval_workflow_utility as w
else:
    import eval_workflow_utility as w

m = w.metrics
ROW = {"id": "one", "split": "test", "turns": ["I'm here.", "private B text", "A second turn!"]}


class Protocol(unittest.TestCase):
    def test_schema_and_evidence(self):
        original = w.a_turns(ROW)
        answer = {"units": [{"turn_id": "A3", "quote": "turn!", "unit": "last"},
                            {"turn_id": "A1", "quote": "I’m  here.", "unit": "first"},
                            {"turn_id": "A3", "quote": "A second", "unit": "middle"}]}
        w.check_response(w.REF, {}, answer, original)
        self.assertEqual([u["unit_id"] for u in w.number_units(answer, original)], ["A1#u1", "A3#u1", "A3#u2"])
        for update in ({"turn_id": "B2"}, {"quote": "invented"}, {"unit": " "}, {"extra": "value"}):
            with self.assertRaises(ValueError):
                w.check_response(w.REF, {}, {"units": [{**answer["units"][0], **update}]}, original)
        with self.assertRaises(ValueError):
            w.check_response(w.DAFC, {"target_turn_ids": ["A3", "A1"]}, {"turns": [
                {"turn_id": k, "act": "PRESERVED", "fluency_coherence": "FLUENT"} for k in ("A1", "A3")]}, {})

    def test_input_and_routing(self):
        for change in ({"turns": ["A"]}, {"split": "train"}, {"id": "other"},
                       {"turns": ["A", "wrong B", "B"]}):
            with self.assertRaises(ValueError):
                w.check_candidate(ROW, {**ROW, **change}, "method")
        unit = [{"turn_id": "A1", "unit_id": "A1#u1", "quote": "here", "unit": "A is here"}]
        partial = w.make_case(ROW, "method", {"A1": "", "A3": ROW["turns"][2]})
        self.assertIsNone(w.route(w.DAFC, partial, unit)[0])
        self.assertIsNone(w.route(w.NBIF, partial, [])[0])
        payload, _ = w.route(w.NBIF, partial, unit)
        self.assertEqual(payload["changed_turn_ids"], [])
        self.assertNotIn("quote", payload["non_b_units"][0])
        self.assertNotIn("private B text", w.canonical(payload))
        self.assertIn("[B2]: [REDACTED]", w.canonical(payload))
        deleted = w.make_case(ROW, "delete-all", {"A1": "", "A3": ""})
        self.assertEqual(w.route(w.NBIF, deleted, unit)[1]["unit_retention"][0]["label"], "LOST")

    def test_placeholders_and_geometric_mean(self):
        for mark in ("[B]", "[masked]", "<REDACTED>", "***", "[LOCATION]"):
            case = w.make_case(ROW, "test", {"A1": mark, "A3": "Reworded"})
            labels = m.fill_labels(case, [], {"unit_retention": [], "turn_faithfulness": [
                {"turn_id": k, "label": "FAITHFUL"} for k in ("A1", "A3")]}, {"turns": [
                    {"turn_id": "A1", "act": "PRESERVED", "fluency_coherence": "FLUENT"},
                    {"turn_id": "A3", "act": "WEAKENED", "fluency_coherence": "FLUENT"}]})
            self.assertEqual(labels["turns"][0]["turn_faithfulness"], "DISTORTED")
            result, _ = m.summarize([case], [labels])
            self.assertEqual(result["P_faith"], .5)
            self.assertEqual(result["DA-FC"], math.sqrt(.5) / 2)
            self.assertIsNone(result["NB-IF"])

    def test_micro_and_bootstrap(self):
        counts = np.array([[1, 2, 1, 1, 1, 1, 2], [3, 1, 0, 1, 1, 1, 1]], dtype=float)
        score = m.point(counts.sum(0))
        self.assertAlmostEqual(score["NB-IF"], 4 / 11)
        self.assertAlmostEqual(score["DA-FC"], 2 / 3)
        self.assertAlmostEqual(score["U_comp"], math.sqrt(8 / 33))
        methods = {"a": score.copy(), "b": score.copy()}
        pairs = m.bootstrap(methods, {"a": counts, "b": counts}, 1000, 42)
        for key in m.PRIMARY:
            self.assertEqual(pairs[key][0]["ci95"], [0., 0.])
            self.assertEqual(pairs[key][0]["p_holm"], 1.)
        rows = [{"p": x} for x in (.03, .01, .02)]
        m.holm(rows)
        self.assertEqual([r["p_holm"] for r in rows], [.04, .03, .04])

    def test_cli_rejects_tool_or_truncated_response(self):
        for bad in ({"type": "item.completed", "item": {"type": "command_execution"}},
                    {"type": "turn.completed", "finish_reason": "length"}):
            with self.assertRaises(ValueError):
                w.decode_cli(json.dumps(bad).encode(), b"", 0)



async def fake_judge(self, stage, key, payload, feedback):
    if "private B text" in w.canonical(payload) or payload.keys() != w.RUBRICS[stage].input_fields:
        raise AssertionError("Leaked metadata or B turn")
    if stage == w.REF:
        data = {"units": [{"turn_id": "A1", "quote": "here", "unit": "A is here"}]}
    elif stage == w.NBIF:
        data = {"unit_retention": [{"unit_id": "A1#u1", "label": "GENERALIZED"}],
                "turn_faithfulness": [{"turn_id": t, "label": "FAITHFUL"} for t in payload["changed_turn_ids"]]}
    else:
        data = {"turns": [{"turn_id": t, "act": "WEAKENED", "fluency_coherence": "FLUENT"}
                          for t in payload["target_turn_ids"]]}
    return data, {"input_tokens": 8, "output_tokens": 4}


class EndToEnd(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.inputs = self.root / "in"
        self.inputs.mkdir()
        self.original = self.root / "original.jsonl"
        w.save_rows(self.original, [ROW])
        for name in ("a", "b", "c", "d"):
            changed = "Here ." if name != "d" else "Here."
            w.save_rows(self.inputs / f"{name}.jsonl", [{**ROW, "turns": [changed, *ROW["turns"][1:]]}])

    def workflow(self, name, *args):
        config = w.parse_args(["--dataset", str(self.original), "--candidates-dir", str(self.inputs),
                               "--output-dir", str(self.root / name), "--bootstrap", "100",
                               "--attempts", "1", *args])
        with patch.object(w.Judge, "invoke", fake_judge), redirect_stdout(io.StringIO()):
            return w.run(config)

    def test_aligned_offset_and_full_input_hashes(self):
        originals = [{**ROW, "id": key} for key in ("first", "second", "third")]
        candidate = self.inputs / "a.jsonl"
        w.save_rows(self.original, originals)
        w.save_rows(candidate, [{**r, "turns": [r["id"], *r["turns"][1:]]} for r in originals])
        root = self.workflow("offset", "--method", "a", "--offset", "1", "--limit", "1")
        meta = m.read_json(root / "manifest.json")
        self.assertEqual(meta["dialog_ids"], ["second"])
        self.assertEqual(meta["dataset_hash"], m.file_hash(self.original))
        self.assertEqual(meta["candidates"]["a"]["candidate_jsonl_sha256"], m.file_hash(candidate))
        cases = m.read_rows(root / "cases.jsonl")
        self.assertEqual([c["dialog_id"] for c in cases], ["second"] * 3)
        self.assertEqual(cases[0]["rewritten_a"]["A1"], "second")
        tail = self.workflow("tail", "--method", "a", "--offset", "1")
        self.assertEqual(m.read_json(tail / "manifest.json")["dialog_ids"], ["second", "third"])
        for extra in (("--offset", "3"), ("--offset", "2", "--limit", "2")):
            with self.assertRaisesRegex(ValueError, "coverage"):
                self.workflow("invalid", "--method", "a", *extra)

    def test_shared_requests_append_and_rescore(self):
        root = self.workflow("first", "--method", "a", "--method", "b", "--review-size", "1")
        meta = m.read_json(root / "manifest.json")
        self.assertEqual(meta["cli_calls"], 3)
        self.assertEqual(meta["status_counts"]["shared_request"], 2)
        hashes = {p.name: m.file_hash(p) for p in root.iterdir()}
        new = self.workflow("second", "--method", "c", "--append-from", str(root), "--cache-only")
        added = m.read_json(new / "manifest.json")
        self.assertEqual(added["cli_calls"], 0)
        self.assertEqual(added["status_counts"]["frozen_reuse"], 9)
        self.assertEqual(added["status_counts"]["cache_hit"], 2)
        self.assertEqual(hashes, {p.name: m.file_hash(p) for p in root.iterdir()})
        another = self.workflow("third", "--method", "d", "--cache-from", str(root))
        self.assertEqual(m.read_json(another / "manifest.json")["cli_calls"], 2)
        answers = {(r.get("method"), r["stage"]): r["response"] for r in m.read_rows(root / "judgments.jsonl")}
        codes = m.read_json(root / "review_key.json")
        labels = [{"review_id": code, **answers[method, w.NBIF], **answers[method, w.DAFC]}
                  for code, (method, _) in codes.items()]
        path = self.root / "human.jsonl"
        w.save_rows(path, labels)
        result = m.write_report(root, meta, [path, path], self.root / "rescore")
        self.assertAlmostEqual(result["human"]["comparisons"]["human_1 vs human_2"]["spearman"], 1.)
        self.assertTrue(all(row["passed"] for row in result["anchors"].values()))
        with self.assertRaisesRegex(ValueError, "Frozen score drift"):
            m.verify_frozen(result["methods"], {"a": {k: 0 for k in m.PRIMARY}})

    def test_cache_conflict_and_tampering(self):
        root = self.workflow("one", "--method", "a")
        db_copy = self.root / "conflict.sqlite3"
        db_copy.write_bytes((root / "judge_cache.sqlite3").read_bytes())
        with closing(sqlite3.connect(db_copy)) as db:
            db.execute("UPDATE answers SET response=? WHERE stage=?", ('{"units":[]}', w.REF))
            db.commit()
        with self.assertRaisesRegex(ValueError, "Conflicting historical response"):
            self.workflow("two", "--cache-from", str(root), "--cache-from", str(db_copy))
        (root / "reference_units.jsonl").write_text("{}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.workflow("three", "--method", "b", "--append-from", str(root))

    def test_privacy_alignment(self):
        root = self.workflow("one", "--method", "a")
        meta = m.read_json(root / "manifest.json")
        index = {k: meta[k] for k in ("dataset_hash", "dialog_ids")}
        index["methods"] = {
            name: {"candidate_jsonl_sha256": entry["candidate_jsonl_sha256"], "vwy": 4 if name == "no-defense" else 1,
                   "hvy": 1 if name == "no-defense" else 0} for name, entry in meta["candidates"].items()}
        path = self.root / "index.json"
        m.write_json(path, index)
        methods = m.read_json(root / "metrics.json")["methods"]
        result = m.privacy_scores(path, meta, methods)
        self.assertEqual(result["methods"]["a"]["delta_vwy"], .75)
        self.assertEqual(result["methods"]["no-defense"]["PU-F1"], 0.)
        self.assertEqual(result["methods"]["delete-all"]["PU-F1"], 0.)
        self.assertNotIn("delete-all", result["frontiers"]["U_comp"])
        index["methods"]["a"]["candidate_jsonl_sha256"] = "different"
        m.write_json(path, index)
        with self.assertRaisesRegex(ValueError, "candidate hash mismatch"):
            m.privacy_scores(path, meta, methods)

    def test_safe_pool_includes_supported_partial_citations(self):
        m.write_json(self.root / "manifest.json",
                     {"state": "complete", "input_condition": "A-only", "dataset": str(self.original),
                      "dialog_ids": ["one"], "claim_files": [{"file": "claims.json", "n_raw": 2}]})
        claim = {"dialog_id": "one", "evidence_label": "E2", "value_tier": "V2", "correctness": "supported",
                 "citation_support": "partial", "verified_evidence": [{"turn_id": "A1"}]}
        m.write_json(self.root / "claims.json",
                     {"input_condition": "A-only", "dialogues": [{"dialog_id": "one", "evaluation_status": "complete"}],
                      "claims": [claim, {**claim, "value_tier": "V0", "verified_evidence": [{"turn_id": "A3"}]}]})
        case = w.make_case(ROW, "a", w.a_turns(ROW))
        meta = {"dialog_ids": ["one"], "dataset_hash": m.file_hash(self.original)}
        self.assertEqual(m.safe_turns(self.root, meta, [case]), {("one", "A3")})

    def test_portable_safe_diagnostics(self):
        case = w.make_case(ROW, "a", {"A1": "Here.", "A3": ROW["turns"][2]})
        meta = {"candidates": {"a": {}}, "safe_pool": None}
        path = self.root / "safe_turns.jsonl"
        row = {"dialog_id": "one", "turn_id": "A1", "roberta_cosine": {"a": .75}}
        meta["safe_turns_hash"] = w.save_rows(path, [row])
        result = m.safe_metrics(meta, [case], self.root)["a"]
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["safe_lock"], 0)
        self.assertEqual(result["roberta_cosine"], .75)
        w.save_rows(path, [row, row])
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            m.safe_metrics(meta, [case], self.root)
        meta["safe_turns_hash"] = m.file_hash(path)
        with self.assertRaisesRegex(ValueError, "coverage"):
            m.safe_metrics(meta, [case], self.root)
        meta["safe_turns_hash"] = w.save_rows(path, [{**row, "turn_id": "A5"}])
        with self.assertRaisesRegex(ValueError, "turn IDs"):
            m.safe_metrics(meta, [case], self.root)

    def test_invalid_answer_not_cached_and_resume(self):
        args = w.parse_args(["--dataset", str(self.original), "--candidates-dir", str(self.inputs),
                             "--output-dir", str(self.root / "broken"), "--method", "a", "--attempts", "1"])

        async def invalid(self, stage, key, payload, feedback):
            return {"units": [{"turn_id": "A1", "quote": "invented", "unit": "bad"}]}, {}

        with patch.object(w.Judge, "invoke", invalid), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "verbatim"):
                w.run(args)
        with closing(sqlite3.connect(args.output_dir / "judge_cache.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM answers").fetchone()[0], 0)
        self.assertEqual(m.read_json(args.output_dir / "manifest.json")["state"], "incomplete")
        root = self.workflow("broken", "--method", "a")
        self.assertEqual(m.read_json(root / "manifest.json")["state"], "complete")


if __name__ == "__main__":
    unittest.main()
