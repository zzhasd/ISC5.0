"""Offline checks for shared and frozen labels under different visible A transcripts."""

import tempfile
import unittest
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import eval_workflow as w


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


if __name__ == "__main__":
    unittest.main()
