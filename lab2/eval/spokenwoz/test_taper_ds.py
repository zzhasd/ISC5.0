"""Offline tests. No provider, dataset, or judge calls."""
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from taper_ds import CFG, NHTTP, NKEYS, Router, xd


def risk(mode, *turns):
    return dict(mode=mode, turns=list(turns), tier="medium", clues=["your"],
                chain="A reference to B", action="Remove the reference")


class Script:
    def __init__(self, responses):
        self.responses = responses
        self.stages = []

    def complete(self, system, prompt, *, stage, **options):
        self.stages.append(stage)
        return json.dumps(self.responses[stage]), {"reasoning_tokens":2048}


class Ablations(unittest.TestCase):
    def test_m1_removes_only_multi_turn_inferences(self):
        raw = [risk("direct","A1","A3"), risk("chain","A3","A3"), risk("chain","A3","A5")]
        data = {"causal_audit_r1":{"risks":raw}, "shielded_rewrite_r1":{"rewrites":{"A1":"Hi", "A3":"Fine"}}}
        result = xd.x_defense_detailed(Script(data), {"A1":"Hi", "A3":"Fine", "A5":"Thanks"},
                                       exclude_cross_turn_chains=True)
        r, = result.rounds_trace
        self.assertEqual(r["excluded_cross_turn_chains"], 1)
        self.assertEqual(r["target_turn_ids"], ["A1","A3"])
        self.assertEqual(r["locked_turn_ids"], ["A5"])
        self.assertEqual([x["mode"] for x in r["risks"]], ["direct","chain"])

    def test_m1_tail_and_unchanged_full(self):
        turns = {f"A{i}":"Hi" for i in range(1,20,2)}
        data = {"causal_audit_r1":{"risks":[]},
                "causal_audit_r1_tail":{"risks":[risk("chain","A11","A19")]},
                "shielded_rewrite_r1":{"rewrites":{"A11":"Hi","A19":"Hi"}}}
        full = xd.x_defense_detailed(Script(data), turns)
        dropped = xd.x_defense_detailed(Script(data), turns, exclude_cross_turn_chains=True)
        self.assertEqual(full.rounds_trace[0]["target_turn_ids"], ["A11","A19"])
        self.assertNotIn("excluded_cross_turn_chains",full.rounds_trace[0])
        self.assertEqual(dropped.stop_reason, "no_risk_initial")
        self.assertEqual(dropped.rounds_trace[0]["excluded_cross_turn_chains"],1)

    def test_restore_verification_and_one_round_are_distinct(self):
        turns = {"A1":"Your hotel offers free breakfast daily plus luggage storage and secure parking.",
                 "A3":"Thank you."}
        data = {"causal_audit_r1":{"risks":[risk("direct","A1")]},
                "shielded_rewrite_r1":{"rewrites":{"A1":"Breakfast is available."}},
                "causal_audit_r2":{"risks":[]},
                "substance_restore":{"rewrites":{"A1":"Breakfast and parking are available."}},
                "restore_monotone_verify":{"risks":[risk("chain","A1","A3")]}}
        one = Script(data)
        m2 = xd.x_defense_detailed(one,turns,config=xd.XDefenseConfig(max_rounds=1))
        self.assertEqual(one.stages, ["causal_audit_r1","shielded_rewrite_r1","substance_restore",
                                      "restore_monotone_verify"])
        self.assertIn("A1", m2.restore_trace["rejected_turn_ids"])
        m1 = xd.x_defense_detailed(Script(data),turns,exclude_cross_turn_chains=True)
        self.assertEqual(m1.restore_trace["accepted_turn_ids"], ["A1"])
        no_restore = Script(data)
        m3 = xd.x_defense_detailed(no_restore,turns,config=xd.XDefenseConfig(enable_substance_restore=False))
        self.assertEqual(no_restore.stages,["causal_audit_r1","shielded_rewrite_r1","causal_audit_r2"])
        self.assertIsNone(m3.restore_trace)


class Transport(unittest.TestCase):
    def test_pooled_limits_include_forks(self):
        barrier = threading.Barrier(NHTTP,timeout=20)

        class Mock:
            def complete(self, payload, stage, schema):
                if stage != "version_check":
                    barrier.wait()
                return "OK", {"provider_model":CFG.model}

        router = Router([Mock() for _ in range(NKEYS)], CFG)
        with ThreadPoolExecutor(max_workers=NHTTP) as pool:
            list(pool.map(lambda _:router.fork().complete([], "audit", None), range(NHTTP)))
        self.assertEqual(router.peak,100)
        self.assertEqual([g.peak for g in router.gates], [20]*5)
        self.assertTrue(all(g.active == 0 for g in router.gates))

    def test_old_version_fails_closed(self):
        class Old:
            def complete(self, *args):
                raise xd.DefenseApiError("returned model 'DeepSeek-V4.1-Flash'", retryable=True)

        router = Router([Old() for _ in range(NKEYS)], CFG)
        router.ready = [True]*NKEYS
        for _ in range(10):
            with self.assertRaises(xd.DefenseApiError):
                router.complete([])
        self.assertEqual(router.version_rejections, [2]*5)
        self.assertFalse(any(router.ready))
        self.assertEqual(sum(g.ok for g in router.gates),0)


if __name__ == "__main__":
    unittest.main()
