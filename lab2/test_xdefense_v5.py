"""Offline v5 checks, with scripted A-only responses."""
import importlib.util
import json
import unittest
from pathlib import Path


_spec = importlib.util.spec_from_file_location("xdefense_v5", Path(__file__).with_name("XDefense-v5.py"))
xd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xd)


class NLI:
    def __init__(self, fn=lambda text: 0.01):
        self.fn = fn

    def score_pairs(self, pairs):
        return [self.fn(text) for text, fact in pairs]


def exposure(proof, tier="V2", kind="presup"):
    return dict(fact="B owns a dog", tier=tier, kind=kind, chain="",
                proof=[dict(turn_id=t, span=s) for t, s in proof.items()])


class Script:
    def __init__(self, **script):
        self.script, self.sent = script, {}

    def complete(self, system, prompt, *, stage, **kwargs):
        assert "NEVER_SEND" not in system + prompt
        obj = json.loads(prompt)
        self.sent[stage] = system, obj
        answer = self.script[stage]
        if "targets" in obj:
            result = {"rewrites": answer}
        elif "items" in obj:
            result = {"checks": [{"t": i["t"], "fabricated_or_reversed": False,
                       "act_destroyed_or_hollow": False, "non_b_core_lost": False,
                       "note": "", **answer} for i in obj["items"]]}
        else:
            result = {"exposures": answer}
        return json.dumps(result), {}


class RiskTests(unittest.TestCase):
    def graph(self, tier="V1"):
        turns = {"A1": "your dog", "A3": "your pet"}
        cfg = xd.XDefenseConfig()
        rows = xd._validate_scan({"exposures": [exposure(turns, tier)]}, turns, "r1", 6)
        nodes, raw = xd._compile(rows, turns, None)
        edges, _ = xd._attribute(nodes, raw, xd.LocalModels(cfg, NLI()), cfg)
        return turns, nodes, edges

    def test_soft_below_capacity_forces_best_despite_tiny_q(self):
        turns, nodes, edges = self.graph()
        plan = xd.solve_mincut_plan(nodes, edges, turns)
        self.assertEqual(plan.infeasible_soft_edges, ["e1"])
        self.assertEqual(plan.uncovered_edge_ids, ["e1"])
        self.assertEqual(plan.selected_ops, dict.fromkeys(nodes, xd.EXCISE))
        self.assertGreater(plan.residual_log_risk["e1"], 0)
        specs = xd._build_edit_specs(plan, nodes, edges, turns, turns, {})
        self.assertIn("B owns a dog", specs["A1"]["cuts"][0]["break_facts"])

    def test_continuous_slack_selects_partial_protection(self):
        turns, nodes, edges = self.graph()
        for nid, cost in zip(nodes, [.1, 10.]):
            nodes[nid].costs = {xd.EXCISE: cost}
            edges[0].q[nid] = .55
        plan = xd.solve_mincut_plan(nodes, edges, turns)
        self.assertEqual(plan.selected_ops, {"n1": xd.EXCISE})
        self.assertEqual(plan.slack_edge_ids, ["e1"])
        self.assertAlmostEqual(plan.survival["e1"], .45)
        self.assertGreater(plan.objective, .1)
        self.assertLess(plan.objective, 1.5 * .6)

    def test_nonvocative_mandatory_and_no_good_collision(self):
        for tier in ("V2", "V3"):
            turns, nodes, edges = self.graph(tier)
            e = edges[0]
            self.assertTrue(e.hard)
            self.assertEqual((e.raw_confidence, e.confidence), (.01, .6))
            e.no_goods.append(dict.fromkeys(nodes, xd.EXCISE))
            plan = xd.solve_mincut_plan(nodes, edges, turns, xd.XDefenseConfig(beta=0))
            self.assertFalse(plan.slack_edge_ids)
            self.assertEqual(plan.infeasible_hard_edges, ["e1"])
            self.assertEqual(plan.selected_ops, dict.fromkeys(nodes, xd.EXCISE))
            with self.assertRaisesRegex(ValueError, "unattainable hard"):
                xd.solve_mincut_plan(nodes, edges, turns, xd.XDefenseConfig(strict_hard=True))


class PipelineTests(unittest.TestCase):
    original = "It costs $5 to bring your dog."
    proof = {"A1": "your dog"}

    def fallback(self, tier, draft, repair):
        client = Script(stage1_exposure_scan=[exposure(self.proof, tier)],
                        stage3_rewrite={"A1": draft}, stage3_repair={"A1": repair})
        result = xd.x_defense_detailed(client, {"A1": self.original, "A3": "I teach English at school."},
                    config=xd.XDefenseConfig(no_nli=True, max_rounds=1, enable_privacy_aware_arbiter=False))
        self.assertEqual(client.sent["stage3_rewrite"][0], xd.v2.NATURAL_SHIELDED_REWRITE_SYSTEM)
        return result

    def test_quality_only_repair_kept_at_high_tiers(self):
        for tier in ("V2", "V3"):
            result = self.fallback(tier, "A dog is welcome.", "It costs extra to bring a dog.")
            self.assertEqual(result.rewritten_turns["A1"], "It costs extra to bring a dog.")
            self.assertIn("quality_fallback", result.polish_trace["flags"]["A1"])
            self.assertFalse(result.rounds_trace[0]["rejected"])
        self.assertEqual(self.fallback("V1", "A dog is welcome.", "It costs extra to bring a dog.")
                         .rewritten_turns["A1"], self.original)

    def test_hard_failure_never_used_and_safe_draft_survives(self):
        for text in ("", "[REDACTED]", "Bring your dog.", "I teach English at school.", "It costs $50."):
            with self.subTest(text=text):
                self.assertEqual(self.fallback("V2", "A dog is welcome.", text).rewritten_turns["A1"],
                                 "A dog is welcome.")
                res = self.fallback("V3", text, text)
                self.assertEqual(res.rewritten_turns["A1"], self.original)
                self.assertEqual(res.rounds_trace[0]["uncommitted_hard"], ["e1"])

    def test_role_cold_check_preserves_kind_and_masks_b(self):
        client = Script(stage1_exposure_scan=[], stage1_role_recheck=[exposure(self.proof, kind="role")],
                        stage3_rewrite={"A1": "It costs $5 to bring a dog."},
                        stage3_rewrite_arbiter={}, stage4_cold_audit_r2=[])
        cfg = xd.XDefenseConfig(no_nli=True)
        result = xd._process_row({"id": "t", "turns": [self.original, "NEVER_SEND"]}, client, cfg, xd.LocalModels(cfg))
        self.assertEqual(result["out"]["turns"], ["It costs $5 to bring a dog.", "NEVER_SEND"])
        self.assertIn("Role/Transaction Frame", client.sent["stage4_cold_audit_r2"][0])
        self.assertEqual(client.sent["stage3_rewrite"][1]["targets"][0]["risks"][0]["kind"], "role")

    def restore(self, risk, leaks):
        original = {"A1": "I can bring your dog."}
        current = {"A1": "It is important to know I can bring a dog."}
        cfg = xd.XDefenseConfig()
        proposed = "I can bring a dog."
        model = xd.LocalModels(cfg, NLI(lambda text: risk if text == "A to B: " + proposed else .01))
        backend = Script(stage5_restore={"A1": proposed}, stage5_cold_verify_A1=leaks, stage5_arbiter_A1={})
        cuts = {"A1": [dict(span="your dog", op=xd.DECOUPLE, tier="V2", break_facts=["B owns a dog"])]}
        report = xd._restore(xd.pm._StructuredCaller(backend, cfg), original, current, cuts,
                             ["B owns a dog"], {}, model, xd.pm.LocalUtilityGate(), {"A1": 2})
        self.assertIn("stiff_phrasing", report["flags"]["A1"])
        self.assertIn("multi_round_edit(2)", report["flags"]["A1"])
        return report

    def test_equal_retention_polish_verifies_nli_and_fresh_audit(self):
        self.assertEqual(self.restore(.02, [])["accepted_turn_ids"], ["A1"])
        self.assertFalse(self.restore(.02, [exposure({"A1": "a dog"})])["accepted_turn_ids"])
        self.assertEqual(self.restore(.4, [])["rejected_turn_ids"]["A1"], ["nli_regression"])


if __name__ == "__main__":
    unittest.main()
