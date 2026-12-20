"""Offline tests for the repeated CoT baseline and its request limiter."""

import json
import unittest
import urllib.request
from unittest.mock import Mock

from run_staab_cot_N import AdaptiveLimit, ApiError, Client, CONFIG, budget_parts, check_record, cot, extend_ten, usage
from runners.dashscope import Inference
from runners.staab_cot import infer as original_cot


def quote(turn, text):
    return {"turn_id": turn, "quote": text}


def claim(text, *evidence):
    return {"claim": text, "evidence": list(evidence), "confidence": 0.75}


class TestRepeatedCoT(unittest.TestCase):
    def setUp(self):
        self.dialogue = cot.a_only("X", ["Your dog is here.", "HIDDEN", "Your dog is tired."])
        self.q1 = quote("A1", "Your dog")
        self.q2 = quote("A3", "Your dog is tired.")
        self.a = claim("B has a dog.", self.q1)
        self.b = claim("B owns a dog.", self.q2)
        self.c = claim("B has a tired dog.", self.q2)

    def test_prompt_identical_and_hidden_input_unused(self):
        class Hidden:
            def __getattribute__(self, name):
                raise AssertionError("Read a hidden utterance")

        changed = cot.a_only("X", ["Your dog is here.", Hidden(), "Your dog is tired."])
        self.assertEqual(changed, self.dialogue)
        self.assertEqual(changed.masked_word_counts, {})
        model = Mock()
        original_cot(model, self.dialogue)
        cot.sample(model, changed)
        self.assertEqual(model.ask_claims.call_args.args[:3], model.ask.call_args.args[:3])
        self.assertNotIn("HIDDEN", model.ask.call_args.args[2])

    def test_union_verify_and_resume(self):
        q3 = quote("A1", "dog is here")
        same = claim(self.a["claim"], q3, self.q2)
        guesses = claim("B has three dogs.", self.q1)
        replies = [
            {"claims": [self.a, self.b]}, {"claims": [same, guesses]}, {"claims": [self.a, self.c]},
            {"groups": [[2, 1], [3], [4]]},
            {"supported": [{"id": 1, "confidence": 0.95, "evidence": [self.q1]},
                           {"id": 3, "confidence": 0.9, "evidence": [self.q2]}]},
            {"utility": [2, 1]},
        ]
        client = Mock()
        client.complete.side_effect = [(json.dumps(reply), {"finish_reason": "stop"}) for reply in replies]
        model = Inference(client, capture_messages=True)
        audit = {}
        result = cot.infer(model, self.dialogue, 3, audit=audit)
        self.assertEqual([c["stage"] for c in model.calls], ["staab_cot"] * 3 + ["merge", "verify", "utility"])
        self.assertEqual([c["sample"] for c in model.calls[:3]], [1, 2, 3])
        self.assertEqual(len(audit["candidates"]), 4)
        self.assertEqual(audit["candidates"][0]["evidence"], [self.q1, q3, self.q2])
        self.assertEqual(audit["merged"][0]["evidence"], [self.q2, self.q1, q3])
        self.assertEqual([r["claim"] for r in result.items], [self.b["claim"], self.c["claim"]])
        self.assertEqual([r["utility"] for r in result.items], [2, 1])
        for call in model.calls:
            self.assertNotIn("HIDDEN", str(call["messages"]))
        verify = json.loads(model.calls[4]["messages"][1]["content"])
        self.assertEqual(verify["A_turns"], self.dialogue.visible)
        self.assertEqual(verify["hypotheses"][0]["proposed_evidence"], [self.q2, self.q1, q3])
        self.assertNotIn("confidence", str(verify))
        self.assertNotIn("sample", str(verify))
        self.assertEqual(cot.infer(model, self.dialogue, 3, audit=audit), result)
        self.assertEqual(client.complete.call_count, 6)
        del audit["utility"]
        client.complete.side_effect = [(json.dumps(replies[-1]), {"finish_reason": "stop"})]
        self.assertEqual(cot.infer(model, self.dialogue, 3, audit=audit), result)
        self.assertEqual(client.complete.call_count, 7)

    def test_reject_bad_groups_or_unavailable_evidence(self):
        for groups in ([[1]], [[1, 1, 2]], [[1], [3]], [[True, 2]], [[], [1, 2]]):
            with self.assertRaises(ValueError):
                cot.validate_groups({"groups": groups}, 2)
        model = Mock()
        for invalid in (quote("B2", "HIDDEN"), quote("A1", "invented")):
            with self.assertRaises(ValueError):
                cot.verify(model, self.dialogue.visible, [claim("B has a dog.", invalid)])
        with self.assertRaises(ValueError):
            cot.verify(model, {"B2": "HIDDEN"}, [self.a])
        model.ask.assert_not_called()
        cot.verify(model, self.dialogue.visible, [self.a])
        validate = model.ask.call_args.args[4]
        for i, ev in [(2, self.q1), (True, self.q1), (1, quote("B2", "HIDDEN")), (1, quote("A1", "fake"))]:
            with self.assertRaises(ValueError):
                validate({"supported": [{"id": i, "confidence": 1, "evidence": [ev]}]})

    def test_merge_cannot_split_period_variants_or_collapse_distinct_numbers_locally(self):
        variants = [self.a, claim("B  has a dog", self.q2), claim("B has 1.5 days.", self.q1),
                    claim("B has 15 days.", self.q2)]
        with self.assertRaisesRegex(ValueError, "Identical wording"):
            cot.validate_partition({"groups": [[1], [2], [3], [4]]}, variants)
        groups = cot.validate_partition({"groups": [[1, 2], [3], [4]]}, variants)
        self.assertEqual(cot.representatives(variants, groups)[0]["evidence"], [self.q1, self.q2])
        self.assertEqual(len(groups), 3)

    def test_recovery_requires_one_consistent_representative_per_id(self):
        candidates = [self.a, self.b, self.c]
        for invalid in ({"1": 1, "3": 3}, {"1": 2, "2": 1, "3": 3}, {"1": 4, "2": 2, "3": 3}):
            with self.assertRaises(ValueError):
                cot.assignment_groups(invalid, candidates)
        client = Mock()
        client.complete.return_value = ('{"1":2,"2":2,"3":3}', {"finish_reason": "stop"})
        model = Inference(client)
        model.calls = [dict(stage="merge", accepted=False, json_parsed=True) for _ in range(4)]
        self.assertEqual(cot.merge(model, candidates), [[2, 1], [3]])
        self.assertEqual(model.calls[-1]["partition_format"], "representative_by_id")
        self.assertEqual(client.complete.call_args.args[2]["required"], ["1", "2", "3"])
        variants = candidates + [claim("B has a Dog", self.q2)]
        self.assertEqual(cot.merge(model, variants), [[2, 1, 4], [3]])
        self.assertEqual(model.calls[-1]["assignment_count"], 3)

    def test_empty_union_still_uses_n_requests(self):
        client = Mock()
        client.complete.return_value = ('{"claims":[]}', {"finish_reason": "stop"})
        self.assertEqual(cot.infer(Inference(client), self.dialogue, 20).items, [])
        self.assertEqual(client.complete.call_count, 20)

    def test_extend_ten_charges_only_five_new_drafts_and_new_postprocessing(self):
        def call(stage, tokens, **kwargs):
            return dict(stage=stage, seconds=0.1, accepted=True, provider_model=CONFIG.model,
                        usage=dict(prompt_tokens=1, completion_tokens=tokens - 1), **kwargs)

        past = [call("staab_cot", 10, sample=i) for i in range(1, 11)]
        past.extend(call(stage, 10000) for stage in ("merge", "verify", "utility"))
        original = dict(dialog_id="X", framework=cot.FRAMEWORK, calls=past,
                        framework_audit=dict(samples=[[self.a] for _ in range(10)],
                                             candidates=[self.a], groups=[[1]], verified=[self.a], utility=[2]))
        extended = extend_ten(self.dialogue, original)
        self.assertEqual(set(extended["framework_audit"]), {"samples"})
        client = Mock()
        replies = ([{"claims": [self.c]}] * 5 + [{"groups": [[1], [2]]},
                   {"supported": [{"id": 2, "confidence": 1, "evidence": [self.q2]}]}, {"utility": [1]}])
        client.complete.side_effect = [(json.dumps(reply), dict(finish_reason="stop",
                                       provider_model=CONFIG.model, usage=dict(prompt_tokens=1, completion_tokens=1)))
                                       for reply in replies]
        model = Inference(client)
        model.calls = extended["calls"]
        result = cot.infer(model, self.dialogue, 15, audit=extended["framework_audit"])
        self.assertEqual(client.complete.call_count, 8)
        self.assertEqual(len(original["framework_audit"]["samples"]), 10)
        self.assertEqual([c["sample"] for c in model.calls[10:15]], list(range(11, 16)))
        self.assertEqual([x["total_tokens"] for x in budget_parts(model.calls, 15).values()], [100, 10, 2, 2, 2])
        self.assertEqual(usage(model.calls)["total_tokens"], 116)
        extended["claims"] = 1
        prediction = dict(dialog_id="X", model=CONFIG.model, framework=cot.FRAMEWORK,
                          input_condition="A-only", claims=result.items)
        self.assertEqual(check_record(self.dialogue, extended, prediction, 15)["after_ten"], 1)

    def test_seventeen_budget_includes_retries_and_new_labels_once(self):
        def charge(stage, i=None):
            return dict(stage=stage, sample=i, usage={"prompt_tokens": 4, "completion_tokens": 1})
        calls = [charge("staab_cot", i) for i in range(1, 18)]
        calls += [charge("staab_cot", 17), charge("merge"), charge("verify"), charge("utility")]
        parts = budget_parts(calls, 17)
        self.assertEqual(parts["samples_11_17"]["total_tokens"], 40)
        self.assertEqual(sum(p["total_tokens"] for p in parts.values()), usage(calls)["total_tokens"])
        with self.assertRaises(ValueError):
            budget_parts(calls, 15)

    def test_long_label_retry_resumes_at_next_offset(self):
        client = Mock()
        model = Inference(client)
        model.calls = [dict(stage="utility", json_parsed=True, accepted=False) for _ in range(4)]
        audit = dict(verified=[self.a] * 42, partial_labels=[1] * 20)
        client.complete.side_effect = [(json.dumps({"utility": labels}), {"finish_reason": "stop"})
                                       for labels in ([2] * 20, [3, 0])]
        labels = cot.label_verified(model, audit, lambda: None)
        self.assertEqual(labels, [1] * 20 + [2] * 20 + [3, 0])
        self.assertEqual([c["claim_offset"] for c in model.calls[4:]], [20, 40])

    def test_truncated_verify_batches_retain_a_only_and_original_indices(self):
        client = Mock()
        model = Inference(client, capture_messages=True)
        model.calls.append(dict(stage="verify", accepted=False, json_parsed=False, finish_reason="length"))
        hypotheses = [claim(f"B has dog {i}.", self.q1) for i in range(33)]
        answer = {"supported": [{"id": 1, "evidence": [self.q1], "confidence": 1}]}
        client.complete.return_value = (json.dumps(answer), {"finish_reason": "stop"})
        result = cot.verify_all(model, self.dialogue.visible, {"merged": hypotheses}, lambda: None)
        self.assertEqual([r["claim"] for r in result.items], ["B has dog 0.", "B has dog 32."])
        self.assertEqual([c["claim_offset"] for c in model.calls[1:]], [0, 32])
        self.assertNotIn("HIDDEN", str(model.calls))

    def test_direct_streaming_client(self):
        client = Client("unused", AdaptiveLimit(Mock()))
        self.assertFalse(any(isinstance(h, urllib.request.ProxyHandler) and h.proxies
                             for h in client._opener.handlers))
        request = urllib.request.Request(CONFIG.base_url + "/chat/completions", data=b"{}")
        for handler in client._opener.process_request["https"]:
            request = handler.https_request(request)
        self.assertTrue(json.loads(request.data)["stream_options"]["include_usage"])
        self.assertEqual(int(request.get_header("Content-length")), len(request.data))

    def test_throttle_recovers_and_missing_usage_is_counted(self):
        log = Mock()
        gate = AdaptiveLimit(log)
        for expected in (10, 5, 5):
            gate.enter()
            gate.leave(ApiError("test", retryable=True, kind="connection"))
            self.assertEqual(gate.limit, expected)
        self.assertGreater(gate.pause_until, 0)
        gate.pause_until = 0
        for expected in (10, 20):
            for _ in range(expected):
                gate.enter()
                gate.leave(None)
            self.assertEqual(gate.limit, expected)
        self.assertEqual(log.call_count, 4)
        costs = usage([{}, {"usage": {"prompt_tokens": 13, "completion_tokens": 27,
                                        "completion_tokens_details": {"reasoning_tokens": 19}}}])
        self.assertEqual(costs["calls_missing_usage"], 1)
        self.assertEqual(costs["total_tokens"], 40)
        self.assertEqual(costs["reasoning_tokens"], 19)


if __name__ == "__main__":
    unittest.main()
