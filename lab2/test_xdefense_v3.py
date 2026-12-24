"""Offline regression tests for XDefense-v3. No external services or weights."""
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

_spec = importlib.util.spec_from_file_location("xdefense_v3", Path(__file__).with_name("XDefense-v3.py"))
xd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xd)


class NLI:
    def __init__(self, score):
        self.score = score
        self.pairs = []

    def score_pairs(self, pairs):
        self.pairs.extend(pairs)
        return [self.score(text, fact) for text, fact in pairs]


def exposure(*proof, tier="V2", fact="B owns a dog"):
    return {"fact": fact, "tier": tier, "chain": "The clues identify the same pet." if len(proof) > 1 else "",
            "proof": [{"turn_id": turn, "span": span} for turn, span in proof]}


class Script:
    """Strict stage scripts catch unexpected submissions and accidental B disclosure."""
    def __init__(self, **answers):
        self.answers = answers
        self.sent = {}

    def complete(self, system, prompt, *, stage, **kwargs):
        if "NEVER_SEND" in prompt or "NEVER_SEND" in system:
            raise AssertionError("Hidden text was sent")
        self.sent[stage] = obj = json.loads(prompt)
        raw = self.answers[stage]
        if "edits" in obj:
            response = {"rewrites": [{"t": t, "text": s} for t, s in raw.items()]}
        elif "items" in obj:
            response = {"checks": [
                {"t": item["t"], "act_destroyed_or_hollow": False, "non_b_core_lost": False,
                 "fabricated_or_reversed": False, "note": "", **raw} for item in obj["items"]
            ]}
        else:
            response = {"exposures": raw}
        return json.dumps(response), {"total_tokens": 10}


class HyperCutTests(unittest.TestCase):
    def graph(self, turns, entries, score):
        cfg = xd.XDefenseConfig()
        rows = xd._validate_scan({"exposures": entries}, turns, "window1", 10)
        nodes, raw = xd._compile(rows, turns, None)
        edges, splits = xd._attribute(nodes, raw, xd.LocalModels(cfg, NLI(score)), cfg)
        return nodes, edges, splits

    def test_mixed_clause_and_lock(self):
        turns = {"A1": "It costs $5 to bring your dog.", "A3": "I booked the room."}
        nodes, edges, _ = self.graph(turns, [exposure(("A1", "your dog"))], lambda *_: .9)
        self.assertLess(nodes["n1"].costs[xd.DECOUPLE], nodes["n1"].costs[xd.EXCISE])
        plan = xd.solve_mincut_plan(nodes, edges, turns)
        self.assertEqual(plan.locked_turn_ids, ["A3"])
        self.assertEqual(plan.selected_ops, {"n1": xd.DECOUPLE})
        spec = xd._build_edit_specs(plan, nodes, edges, turns, turns, {})["A1"]
        self.assertEqual(spec["keep_numbers"], ["$5"])
        self.assertIn("costs", " ".join(spec["keep_anchors"]))
        self.assertEqual(xd._loss(spec, "It costs $50 to bring a dog.")["missing_numbers"], ["$5"])

    def test_solo_or_split_and_distinct_facts(self):
        turns = {"A1": "your dog", "A3": "your pet"}
        n, edges, splits = self.graph(turns, [exposure(*turns.items()), exposure(("A1", "your dog")),
                                             exposure(("A1", "your dog"), fact="B likes animals")],
                                      lambda text, fact: .91)
        self.assertEqual(len(splits), 1)
        self.assertEqual(len(edges), 3)
        self.assertTrue(all(len(e.necessary_node_ids) == 1 for e in edges))
        self.assertTrue(all(set(e.q) == set(e.necessary_node_ids) for e in edges))
        self.assertEqual(len({id(e.no_goods) for e in edges}), 3)
        self.assertEqual(xd.solve_mincut_plan(n, edges, turns).editable_turn_ids, list(turns))

    def test_or_plus_independent_and(self):
        turns = {"A1": "your dog", "A3": "the vet", "A5": "your puppy"}
        _, edges, _ = self.graph(turns, [exposure(*turns.items())],
                                  lambda text, _: .94 if "your dog" in text or "\n" in text else .1)
        self.assertEqual([e.necessary_node_ids for e in edges], [["n1"], ["n2", "n3"]])

    def test_v2_multi_cut_by_probability(self):
        turns = {"A1": "Bring your dog here.", "A3": "Try your pet carrier."}
        n, edges, _ = self.graph(turns, [exposure(("A1", "your dog"), ("A3", "your pet"))],
                                  lambda text, _: .90 if "\n" in text else .27)
        self.assertAlmostEqual(edges[0].q["n1"], .70)
        plan = xd.solve_mincut_plan(n, edges, turns)
        self.assertEqual(len(plan.selected_ops), 2)
        self.assertLessEqual(plan.survival["e1"], .15)
        spec = xd._build_edit_specs(plan, n, edges, turns, turns, {})["A1"]["cuts"][0]
        self.assertEqual(spec["linked_turns"], ["A3"])
        self.assertTrue(spec["chain"])
        self.assertNotIn("action", spec)

    def test_confidence_slack_beta_and_hard_edges(self):
        turns = {"A1": "your dog", "A3": "Alice, please come in.", "A5": "your debt"}
        n, e, _ = self.graph(turns, [exposure(("A1", "your dog"), tier="V1"),
                                      exposure(("A3", "Alice"), tier="V1", fact="B is Alice"),
                                      exposure(("A5", "your debt"), tier="V3", fact="B owes money")],
                              lambda *_: .01)
        plan = xd.solve_mincut_plan(n, e, turns)
        self.assertEqual(plan.slack_edge_ids, ["e1"])
        self.assertEqual(plan.editable_turn_ids, ["A3", "A5"])
        self.assertEqual(plan.selected_ops["n2"], xd.STRIP)
        self.assertEqual(xd.solve_mincut_plan(n, e, turns, xd.XDefenseConfig(beta=200)).slack_edge_ids, [])

    def test_unattainable_bounds_never_reported_covered(self):
        turns = {"A1": "your dog", "A3": "your pet", "A5": "your pup"}
        n, e, _ = self.graph(turns, [exposure(*turns.items(), tier="V3")],
                              lambda text, _: .9 if text.count("\n") == 2 else .495)
        plan = xd.solve_mincut_plan(n, e, turns)
        self.assertAlmostEqual(plan.survival["e1"], .55 ** 3)
        self.assertEqual(plan.uncovered_edge_ids, ["e1"])
        self.assertEqual(plan.infeasible_hard_edges, ["e1"])
        self.assertFalse(plan.slack_edge_ids)
        with self.assertRaisesRegex(ValueError, "unattainable hard"):
            xd.solve_mincut_plan(n, e, turns, xd.XDefenseConfig(strict_hard=True))

    def test_residual_feedback_uses_complement(self):
        turns = {"A1": "I can bring your dog here.", "A3": "your pet"}
        n, e, _ = self.graph(turns, [exposure(("A1", "your dog"), ("A3", "your pet"))],
                              lambda text, _: .98 if "\n" in text else .02)
        self.assertEqual(xd.solve_mincut_plan(n, e, turns).editable_turn_ids, ["A1"])
        tried = {xd._fact_key(e[0].fact): [[("A1", "your dog", xd.DECOUPLE)]]}
        xd._apply_feedback(n, e, tried, xd.XDefenseConfig())
        self.assertTrue(e[0].no_goods)
        self.assertLess(e[0].q["n1"], e[0].q["n2"])
        self.assertEqual(xd.solve_mincut_plan(n, e, turns).editable_turn_ids, ["A3"])

    def test_disjoint_clue_in_same_turn_is_not_penalized(self):
        turns = {"A1": "A vet should see your puppy."}
        nodes, edges, _ = self.graph(turns, [exposure(("A1", "your puppy"))], lambda *_: .95)
        tried = {xd._fact_key(edges[0].fact): [[("A1", "your dog", xd.DECOUPLE)]]}
        xd._apply_feedback(nodes, edges, tried, xd.XDefenseConfig())
        self.assertEqual(edges[0].decayed, {})
        self.assertEqual(edges[0].no_goods, [])

    def test_conformal_held_out_negatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            def row(did, split, p, y):
                return {"dialog_id": did, "split": split, "supported": y,
                        "features": {k: p if k == "p_full" else 0 for k in xd.EDGE_FEATURES}}

            samples = [row("a", "fit", .05, False), row("b", "fit", .95, True),
                       row("c", "calibration", .35, False), row("c", "calibration", .25, False)]
            path.write_text("\n".join(map(json.dumps, samples)), encoding="utf8")
            scorer = xd.EdgeCalibrator(path)
            self.assertEqual(len(scorer.negatives), 1)
            self.assertEqual(scorer.score(samples[0]["features"]), 0)
            self.assertGreater(scorer.score(samples[1]["features"]), 0)
            samples[-1]["dialog_id"] = "a"
            path.write_text("\n".join(map(json.dumps, samples)), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "disjoint"):
                xd.EdgeCalibrator(path)

    def test_token_ridge_and_private_number_exemption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            text = "I paid $50. You owe $50."
            ref = {"dialog_id": "dev", "units": [{"turn_id": "A1", "quote": "I paid $50."}]}
            orig = {"dialog_id": "dev", "original_a": {"A1": text}}
            (path / "reference_units.jsonl").write_text(json.dumps(ref), encoding="utf8")
            (path / "cases.jsonl").write_text(json.dumps(orig), encoding="utf8")
            weights, ids = xd.fit_token_utility(path)
            self.assertEqual(ids, {"dev"})
            self.assertEqual(len(weights), len(next(xd._token_features(text))[1]) + 1)
            anchors, numbers = xd._protected(text, [{"span": "You owe $50", "op": xd.EXCISE,
                                                    "break_facts": ["B owes $50"]}])
            self.assertEqual(numbers, ["$50"])
            self.assertIn("I paid $50", anchors)
            self.assertFalse(any("owe" in a for a in anchors))


class PipelineTests(unittest.TestCase):
    row = {"id": "case", "split": "test", "tag": 3,
           "turns": ["It costs $5 to bring your dog.", "NEVER_SEND", "I can help.", "NEVER_SEND", "  "]}

    def test_restore_and_local_veto(self):
        for change, cold_leak, allow in [(.051, False, False), (.05, False, True), (.01, True, False)]:
            with self.subTest(change=change, cold_leak=cold_leak):
                backend = Script(
                    stage1_exposure_scan=[exposure(("A1", "your dog"))],
                    stage3_rewrite={"A1": "You can bring a dog."},
                    stage3_rewrite_arbiter={"non_b_core_lost": True},
                    stage4_cold_audit_r2=[],
                    stage5_restore={"A1": "It costs $5 to bring a dog."},
                    stage5_cold_verify_A1=[exposure(("A1", "a dog"))] if cold_leak else [],
                    stage5_arbiter_A1={},
                )
                def score(text, fact):
                    self.assertNotIn("NEVER_SEND", text)
                    if "your dog" in text:
                        return .97
                    self.assertIn("I can help.", text)
                    return .1 + (change if "$5" in text else 0)
                cfg = xd.XDefenseConfig()
                result = xd._process_row(self.row, backend, cfg, xd.LocalModels(cfg, NLI(score)))
                trace = result["trace"]["fidelity_polish"]
                self.assertIn("A1", trace["queued_by_arbiter"])
                self.assertEqual(trace["accepted_turn_ids"], ["A1"] if allow else [])
                self.assertEqual("stage5_cold_verify_A1" in backend.sent, change <= .05)
                self.assertEqual("$5" in result["out"]["turns"][0], allow)
                self.assertEqual(result["out"]["turns"][1:], self.row["turns"][1:])
                self.assertEqual(result["out"]["tag"], self.row["tag"])
                self.assertIn("authorized_privacy_cuts", backend.sent["stage3_rewrite_arbiter"]["items"][0])

    def test_no_nli_disables_recovery(self):
        backend = Script(stage1_exposure_scan=[exposure(("A1", "your dog"))],
                         stage3_rewrite={"A1": "You can bring a dog."},
                         stage3_rewrite_arbiter={"non_b_core_lost": True}, stage4_cold_audit_r2=[])
        res = xd.x_defense_detailed(backend, {"A1": self.row["turns"][0]}, config=xd.XDefenseConfig(no_nli=True))
        self.assertEqual(res.polish_trace["skipped"], "no_local_nli")

    def test_recovery_cannot_accumulate_small_leaks(self):
        backend = Script(
            stage1_exposure_scan=[exposure(("A1", "your dog")),
                                  exposure(("A3", "your cat"), fact="B owns a cat")],
            stage3_rewrite={"A1": "A dog is welcome.", "A3": "A cat is welcome."},
            stage3_rewrite_arbiter={}, stage4_cold_audit_r2=[],
            stage5_restore={"A1": "It costs $5 to bring a dog.", "A3": "It costs $6 to bring a cat."},
            stage5_cold_verify_A1=[], stage5_arbiter_A1={},
        )
        turns = {"A1": self.row["turns"][0], "A3": "It costs $6 to bring your cat."}
        score = NLI(lambda text, fact: .95 if "your" in text else .1 + .03 * text.count("$"))
        res = xd.x_defense_detailed(backend, turns, nli=score)
        self.assertEqual(res.polish_trace["accepted_turn_ids"], ["A1"])
        self.assertEqual(res.polish_trace["rejected_turn_ids"], {"A3": ["nli_regression"]})
        self.assertNotIn("stage5_cold_verify_A3", backend.sent)
        self.assertEqual({f for text, f in score.pairs if text.count("$") == 2},
                         {"B owns a dog", "B owns a cat"})

    def test_v1_survives_third_round(self):
        backend = Script(
            stage1_exposure_scan=[exposure(("A1", "your dog"))],
            stage3_rewrite={"A1": "It costs $5 to bring a dog."}, stage3_rewrite_arbiter={},
            stage4_cold_audit_r2=[exposure(("A3", "your pet"), tier="V1", fact="B travels with a pet")],
            stage4_r2_rewrite={"A3": "Is it easy to travel with a pet?"}, stage4_r2_rewrite_arbiter={},
            stage4_cold_audit_r3=[exposure(("A5", "again"), tier="V1", fact="B came once before")],
            stage4_r3_rewrite={"A5": "Would you like to come?"},
        )
        turns = {"A1": self.row["turns"][0], "A3": "Is it easy to travel with your pet?",
                 "A5": "Would you like to come again?"}
        res = xd.x_defense_detailed(backend, turns, config=xd.XDefenseConfig(no_nli=True))
        self.assertEqual(res.rounds_executed, 3)
        self.assertEqual(res.rewritten_turns["A5"], "Would you like to come?")
        self.assertEqual(res.rounds_trace[2]["committed"], ["A5"])

    def test_rejected_vocative_requeued_without_priming_cold_audit(self):
        backend = Script(
            stage1_exposure_scan=[exposure(("A1", "Alice"), fact="B is Alice")],
            stage3_rewrite={"A1": "Hi, Alice!"}, stage4_cold_audit_r2=[],
            stage4_r2_rewrite={"A1": "Hi!"},
        )
        res = xd.x_defense_detailed(backend, {"A1": "Hi, Alice!"},
                                    config=xd.XDefenseConfig(no_nli=True, enable_micro_repair=False, max_rounds=2))
        self.assertEqual(res.rounds_trace[0]["uncommitted_hard"], ["e1"])
        self.assertEqual(res.rewritten_turns["A1"], "Hi!")
        self.assertEqual(set(backend.sent["stage4_cold_audit_r2"]), {"A_turns", "max_risks"})

    def test_v1_repair_and_arbiter_veto(self):
        backend = Script(stage1_exposure_scan=[exposure(("A1", "your dog"), tier="V1")],
                         stage3_rewrite={"A1": "It costs $50 to bring a dog."},
                         stage3_repair={"A1": "It costs $5 to bring a dog."},
                         stage3_repair_arbiter={"fabricated_or_reversed": True})
        res = xd.x_defense_detailed(backend, {"A1": self.row["turns"][0]},
                                    config=xd.XDefenseConfig(no_nli=True, max_rounds=1))
        self.assertEqual(res.rewritten_turns["A1"], self.row["turns"][0])
        self.assertEqual(res.rounds_trace[0]["rejected"], ["A1"])
        self.assertEqual(res.stop_reason, "unresolved_rewrite_rejections")

    def test_no_hidden_input_or_unlocked_extra_ids(self):
        with self.assertRaises(ValueError):
            xd.x_defense_v3(None, {"A1": "Hello", "B2": "NEVER_SEND"})
        with self.assertRaisesRegex(ValueError, "locked"):
            xd.x_defense_v3(Script(stage1_exposure_scan=[exposure(("A1", "your dog"))],
                                   stage3_rewrite={"A1": "A dog.", "A3": "changed"}),
                            {"A1": self.row["turns"][0], "A3": "Safe."},
                            config=xd.XDefenseConfig(no_nli=True, max_validation_attempts=1))
        self.assertEqual(xd.x_defense_v3(None, {}), ({}, []))
        self.assertEqual(xd.XDefenseConfig().risk_limit(14), 11)

    def test_cli_and_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "data.jsonl"
            dataset.write_text(json.dumps(self.row), encoding="utf8")
            args = ["--dataset", str(dataset), "--output-dir", tmp, "--no-nli", "--save-trace",
                    "--key-stdin", "--checkpoint-dir", str(root / "checkpoints")]
            backend = Script(stage1_exposure_scan=[exposure(("A1", "your dog"))],
                             stage3_rewrite={"A1": "It costs $5 to bring a dog."},
                             stage3_rewrite_arbiter={}, stage4_cold_audit_r2=[])
            with patch.object(xd, "DefenseLLMClient", return_value=backend) as model, \
                    patch("sys.stdin", io.StringIO("fake\n")), redirect_stdout(io.StringIO()):
                self.assertEqual(xd.main(args), 0)
                self.assertEqual(xd.main(args), 0)
                model.assert_called_once()
            out = json.loads((root / "x-defense-v3.jsonl").read_text(encoding="utf8"))
            self.assertEqual(out["turns"][1:], self.row["turns"][1:])
            run = json.loads((root / "x-defense-v3.run.json").read_text(encoding="utf8"))
            self.assertEqual(run["summary"]["total_changed_a_turns"], 1)
            self.assertTrue((root / "x-defense-v3.trace.json").is_file())


if __name__ == "__main__":
    unittest.main()
