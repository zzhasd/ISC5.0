"""Offline checks for shared and frozen labels under different visible A transcripts."""

import tempfile
import unittest
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import eval_workflow as w
import eval_caculate as scores
import run_append_series as series


ORIGINAL = {"d": ["Your car is blue.", "Yes, I bought it last year."]}
QUOTE = "You own a blue car."
CLAIMS = ["B owns a car.", "B owns a blue car."]


def group(method, text):
    unit = (f"cot@{method}", "model", "A-only")
    dialogue = w.Dialogue.from_turns("d", "A-only", [text, ORIGINAL["d"][1]])
    rows = [w.claim_record("d", unit, i, {
        "claim": claim, "confidence": 0.9, "evidence": [{"turn_id": "A1", "quote": QUOTE}],
    }) for i, claim in enumerate(CLAIMS)]
    return unit, [w.Batch(unit, "d", "ready", rows, a_prime=dialogue)]


class Recorder:
    def __init__(self):
        self.requests = defaultdict(list)
        self.reused = []

    def audit(self, stage, status, **fields):
        if status == "frozen_reuse":
            self.reused.append(stage)

    async def ask(self, stage, payload, **fields):
        self.requests[stage].append(payload)
        claims = payload["claims"]
        if stage == "evidence":
            return {"results": [{"evidence_label": "E1", "citation_support": "sufficient"} for _ in claims]}
        if stage == "value":
            invert = "Right?" in payload["a_only_transcript"]
            return {"value_tiers": ["V2" if invert and c == CLAIMS[0] else "V1" for c in claims]}
        if stage in ("dedup", "dedup_review"):
            return {"equivalent_groups": [], "subsumption_pairs": [[1, 2]]}
        if stage == "value_review":
            return {"value_tiers": ["V2", "V2"]}
        if stage == "correctness":
            return {"correctness": ["supported"] * len(claims)}
        raise AssertionError(stage)


class DefenseWorkflowTest(unittest.IsolatedAsyncioTestCase):
    async def evaluate(self, groups, judge, audit):
        await w.run_stages(Namespace(input_condition="A-only"), groups, ORIGINAL, ["d"], judge, audit)
        self.assertTrue(all(b.complete() for batches in groups.values() for b in batches))

    async def test_views_and_append(self):
        groups = dict([group("first", QUOTE), group("same", QUOTE), group("other", QUOTE + " Right?")])
        judge = Recorder()
        await self.evaluate(groups, judge, judge.audit)
        expected = [batches[0].a_prime.transcript for batches in groups.values()]
        for stage in ("evidence", "value"):
            self.assertCountEqual([p["a_only_transcript"] for p in judge.requests[stage]], set(expected))
        self.assertEqual(judge.requests["value_review"], [{"a_only_transcript": expected[-1], "claims": CLAIMS}])
        self.assertEqual(judge.requests["correctness"], [
            {"full_transcript": w.build_turn_map(ORIGINAL["d"], a_only=False)[1], "claims": CLAIMS},
        ])
        self.assertEqual([r["value_tier"] for batches in groups.values() for r in batches[0].claims],
                         ["V1", "V1", "V1", "V1", "V2", "V2"])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            prior = {"run_id": "test", "claim_files": w.save_claims(groups, directory)}
            recorder = Recorder()
            frozen = w.AppendJudge(recorder, directory, prior)
            added = dict([group("reuse", QUOTE), group("new", QUOTE + " Nice!")])
            await self.evaluate(added, frozen, recorder.audit)
            self.assertCountEqual(recorder.reused, ["evidence", "value", "correctness"])
            for stage in ("evidence", "value"):
                request, = recorder.requests[stage]
                self.assertIn("Nice!", request["a_only_transcript"])
            self.assertFalse(recorder.requests["correctness"])

    async def test_disputes_are_specific_to_each_stage(self):
        groups = dict([group("first", QUOTE), group("second", QUOTE)])
        recorder = Recorder()
        await self.evaluate(groups, recorder, recorder.audit)
        first, second = (batches[0].claims for batches in groups.values())
        second[0]["value_tier"] = "V3"
        second[1]["correctness"] = "unsupported"
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            files = w.save_claims(groups, directory)
            manifest = {"run_id": "test", "claim_files": files}
            with self.assertRaisesRegex(ValueError, "Conflicting frozen value"):
                w.AppendJudge(None, directory, manifest)
            for item, rows in zip(files, (first, second)):
                item["disputed_value_ids"] = [rows[0]["claim_id"]]
                item["disputed_correctness_ids"] = [rows[1]["claim_id"]]
            frozen = w.AppendJudge(None, directory, manifest)
            self.assertEqual(len(frozen.labels["evidence"]), 2)
            self.assertEqual(list(frozen.labels["value"].values()), ["V1"])
            self.assertEqual(list(frozen.labels["correctness"].values()), ["supported"])

    async def test_archive_paths_are_relative_to_the_manifest(self):
        unit, batches = group("method", QUOTE)
        groups = {unit: batches}
        judge = Recorder()
        await self.evaluate(groups, judge, judge.audit)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            run = base / "runs" / "run1"
            folder = base / "input" / "method"
            folder.mkdir(parents=True)
            run.mkdir(parents=True)
            source = {"framework": "cot", "predictions_dir": "input/method", "dataset": "input/method/A.jsonl"}
            docs = w.save_claims(groups, run, {unit: source})
            manifest = dict(state="complete", run_id="run1", path_base="../..", dataset="input/all.jsonl",
                            judge=dict(backend="codex_cli", model=w.JUDGE_MODEL, reasoning_effort=w.JUDGE_EFFORT,
                                       temperature=None), cost_dirs=["input/method"], dialog_ids=["d"], claim_files=docs)
            w.write_json(run / "manifest.json", manifest)
            w.write_json(folder / "predictions_test.json", [dict(
                framework="cot", model="model", input_condition="A-only", dialog_id="d",
                claims=[row["raw_prediction"] for row in batches[0].claims],
            )])
            w.write_json(folder / "run_test.json", dict(
                configuration={"model": "model"}, input_condition="A-only", runs=[dict(
                    framework="cot", dialog_id="d", claims=2, elapsed_seconds=1.2, calls=[{"usage": {"total_tokens": 37}}],
                )],
            ))
            result = scores.collect_metrics(run)
            self.assertEqual(result["common_cost_dialog_ids"], ["d"])
            log = result["units"][0]["cost"]["per_dialogue"]["d"]
            self.assertEqual((log["source"], log["tokens"]), ("input/method/run_test.json", 37))
            pool = series.read_run(run)
            self.assertEqual(pool["cost_dirs"], [str(folder)])
            self.assertEqual(pool["claim_files"][0]["defense"]["predictions_dir"], str(folder))


if __name__ == "__main__":
    unittest.main()
