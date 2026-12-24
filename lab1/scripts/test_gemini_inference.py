"""Offline transport, retry ordering, checkpoint and export tests."""

import csv
import json
import os
import subprocess
import tempfile
import threading
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from itertools import count
from pathlib import Path
from unittest.mock import patch

from agy_usage import totals, usage_rows
from run_gemini_inference import AgyLimit, Batch, Gemini, METHODS, agy, cot, execute, load, paths, writer
from runners.dashscope import ApiError
from runners.gemini import GeminiConfig, payload, unpack


def fake_response(text, reason="STOP"):
    return unpack({
        "modelVersion": "gemini-4-hydrogen",
        "candidates": [{"finishReason": reason, "content": {"parts": [
            {"thought": True, "text": "private"}, {"text": text},
        ]}}],
        "usageMetadata": {"promptTokenCount": 10, "thoughtsTokenCount": 27,
                          "candidatesTokenCount": 5, "totalTokenCount": 42},
    }, GeminiConfig())


def cli_result(answer, index=1):
    return dict(status="SUCCESS", response=answer, conversation_id=f"conversation-{index}", num_turns=1,
                duration_seconds=2.5, usage=dict(input_tokens=12, output_tokens=9, thinking_tokens=7,
                                                 cache_read_tokens=2, total_tokens=21))


class AgyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        dataset = root / "test.jsonl"
        dataset.write_text(json.dumps({"id": "one", "turns": ["Hello!", "HIDDEN-B"]}), encoding="utf-8")
        self.args = Namespace(dataset=dataset, output_dir=root / "out", framework=None, n=3,
                              backend="agy", workers=2, retry_rounds=0, smoke=False, wait_for_quota=False)
        self.enterContext(redirect_stdout(StringIO()))
        self.sleep = self.enterContext(patch("time.sleep"))

    def test_lean_command_and_usage(self):
        config = agy.AgyConfig()
        messages = [{"role": "system", "content": "Check the sample."},
                    {"role": "user", "content": 'A "quoted" line\n中文 & $x'}]
        reply = cli_result('```json\n{"claims":[]}\n```\n')
        proc = subprocess.CompletedProcess([], 0, json.dumps(reply), "")
        with patch.dict(os.environ, GEMINI_API_KEY="unused"), agy.workspace(__file__, 45) as runtime, \
                patch("subprocess.run", return_value=proc) as run:
            tool = agy.TextCheck(runtime, config, AgyLimit((1,)), "direct_thinking")
            answer, meta = tool.complete(messages, "direct", {"type": "object"})
            self.assertEqual(json.loads(answer), {"claims": []})
            self.assertEqual(meta["usage"]["completion_tokens"], 9)
            self.assertEqual(meta["usage"]["completion_tokens_details"]["answer_tokens"], 2)
            self.assertEqual(meta["usage"]["total_tokens"], 21)
            cmd, = run.call_args.args
            opts = run.call_args.kwargs
            self.assertIn("--no-server", cmd)
            self.assertIn("--sandbox", cmd)
            self.assertNotIn("--continue", cmd)
            self.assertNotIn("--json-schema", cmd)
            self.assertNotIn("GEMINI_API_KEY", opts["env"])
            self.assertNotIn("shell", opts)
            self.assertEqual(cmd[cmd.index("--model") + 1], "gemini-4-hydrogen-low")
            self.assertEqual(meta["thinking_level"], "LOW")
            self.assertFalse(set(cmd) & {"--max-output-tokens", "--thinking-budget", "--thinking-tokens"})
            self.assertEqual(cmd[cmd.index("--agent") + 1], "text-check")
            self.assertEqual(cmd[cmd.index("--output-format") + 1], "json")
            self.assertIn(messages[1]["content"], cmd[cmd.index("-p") + 1])
            root = opts["cwd"]
            self.assertEqual(load(root / cmd[cmd.index("--settings") + 1]),
                             {"agentMode": "", "useG1Credits": False})
            agent = (root / agy.AGENT).read_text(encoding="utf-8")
            self.assertIn("excludeDefaultComponents: true", agent)
            self.assertIn("tools: []", agent)
            self.assertFalse((root / "data").exists())
        self.assertFalse(root.exists())

    def test_long_task_uses_one_stdin_event(self):
        proc = subprocess.CompletedProcess([], 0, json.dumps({"event": "result", "result": cli_result("Hi")}), "")
        with patch("subprocess.run", return_value=proc) as run:
            task = "word " * 10000
            tool = agy.TextCheck(("agy", ".", 120), agy.AgyConfig(), AgyLimit((1,)), "one_side_conversation")
            self.assertEqual(tool._run(task), cli_result("Hi"))
            cmd, = run.call_args.args
            self.assertNotIn("-p", cmd)
            self.assertEqual(json.loads(run.call_args.kwargs["input"])["message"]["content"], task)

    def test_errors_and_single_turn(self):
        for change in ({"status": "ERROR"}, {"num_turns": 2}, {"response": ""},
                       {"model": "wrong"}, {"conversation_id": ""}):
            with self.assertRaises(ApiError):
                agy.unpack(cli_result("ok") | change, agy.AgyConfig(), True)
        for msg in ("quota exhausted", "authentication required", "unknown model"):
            self.assertFalse(agy.failure(msg).retryable)
        self.assertTrue(agy.failure("invalid model selection: model gemini-4-hydrogen-low "
                                    "is not recognized as a known model or custom model in settings").retryable)
        self.assertTrue(agy.failure('unknown model "gemini-4-hydrogen-low"').retryable)
        self.assertFalse(agy.failure("invalid model selection: model misspelled is not recognized").retryable)
        self.assertTrue(agy.failure("429 too many requests").retryable)
        self.assertEqual(agy.failure("429 quota exceeded per minute").kind, "rate_limit")
        self.assertEqual(agy.failure("429 five-hour limit reached").kind, "quota")
        self.assertNotIn("secret", str(agy.failure("token=secret")))

    def test_writer_lock(self):
        with writer(self.args.output_dir):
            with self.assertRaises(RuntimeError), writer(self.args.output_dir):
                self.fail("second writer acquired lock")
        with writer(self.args.output_dir):
            pass

    def test_effort_isolated_from_previous_checkpoints(self):
        self.args.effort = "medium"
        archived = Batch(self.args)
        archived.restore()
        self.assertEqual(archived.config.model, "gemini-4-hydrogen-medium")
        self.args.effort = "low"
        low = Batch(self.args)
        self.assertEqual(low.config.model, "gemini-4-hydrogen-low")
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            low.restore()

    def test_transient_errors_at_one_worker_are_not_fatal(self):
        gate = AgyLimit((1,))
        for _ in range(5):
            gate.leave(gate.enter(), 1, agy.failure("transient service unavailable"))
            self.assertEqual(gate.drained.result(timeout=1), "connection")
            gate.reopen(False)
        self.assertIsNone(gate.fatal)

    def test_read_only_check_and_cross_dataset_guard(self):
        self.args.framework = ["direct_thinking"]
        Batch(self.args).restore(read_only=True)
        self.assertFalse(self.args.output_dir.exists())
        Batch(self.args).restore()
        self.args.dataset.write_text(json.dumps({"id": "two", "turns": ["Hi"]}), encoding="utf-8")
        self.args.framework = ["single_agent_direct"]
        with self.assertRaisesRegex(ValueError, "different dataset"):
            Batch(self.args).restore()
        self.assertFalse((self.args.output_dir / ".checkpoints" / "single_agent_direct").exists())

    def test_actual_usage_counts_rejected_output_and_missing_calls(self):
        _, meta = agy.unpack(cli_result("ok"), agy.AgyConfig(), True)
        attempt = dict(stage="direct", accepted=False, attempt=1)
        rows = list(usage_rows("direct_thinking", [dict(dialog_id="one", calls=[
            dict(attempt, **meta), dict(attempt, attempt=2, error="transport timeout"),
        ])]))
        self.assertIsNone(rows[1]["thinking_tokens"])
        count = totals(rows)
        self.assertEqual(count["missing_total"], 1)
        self.assertEqual(count["mean_thinking"], 7)
        self.assertEqual(count["rejected_total_tokens"], 21)
        self.assertEqual(count["total_tokens"], 21)

    def test_cli_queues_failed_job_after_other_dialogues(self):
        self.args.framework = ["direct_thinking"]
        self.args.workers, self.args.retry_rounds = 1, 1
        self.args.dataset.write_text("".join(
            json.dumps({"id": str(i), "turns": [f"Here {i}", "HIDDEN-B"]}) + "\n"
            for i in range(3)), encoding="utf-8")
        prompts = []
        def reply(task):
            prompts.append(task)
            if len(prompts) in (4, 5, 6, 7):
                return cli_result("{}", len(prompts))
            text = '{"utility":[]}' if "Rate the information value" in task else '{"claims":[]}'
            return cli_result(text, len(prompts))
        with patch.object(agy.TextCheck, "_run", side_effect=reply):
            self.assertEqual(execute(Batch(self.args), None), 0)
        self.assertIn("Here 2", prompts[7])
        self.assertEqual(sum("Here 1" in p for p in prompts), 1)
        self.assertEqual(Batch(self.args).audit()["direct_thinking"]["http_attempts"], 10)

    def test_resumed_failures_stay_at_end_until_first_pass_complete(self):
        self.args.framework = ["direct_thinking"]
        self.args.workers, self.args.retry_rounds = 1, 1
        self.args.dataset.write_text("".join(
            json.dumps({"id": str(i), "turns": [f"Text {i}"]}) + "\n" for i in range(3)), encoding="utf-8")
        initial = [cli_result('{"claims":[]}'), cli_result('{"utility":[]}', 2), agy.failure("quota exhausted")]
        with patch.object(agy.TextCheck, "_run", side_effect=initial):
            self.assertEqual(execute(Batch(self.args), None), 1)
        prompts = []
        def reply(task):
            prompts.append(task)
            text = '{"utility":[]}' if "Rate the information value" in task else '{"claims":[]}'
            return cli_result(text, len(prompts) + 2)
        with patch.object(agy.TextCheck, "_run", side_effect=reply):
            self.assertEqual(execute(Batch(self.args), None), 0)
        self.assertIn("Text 2", prompts[0])
        self.assertIn("Text 1", prompts[2])

    @patch("runners.one_side_conversation.upstream_prompt_builder", return_value=lambda *a, **k: "mask")
    def test_all_methods_no_hidden_text_or_api(self, _builder):
        tasks = []

        def sample(task):
            self.assertNotIn("HIDDEN-B", task)
            tasks.append(task)
            if "Predict a single natural utterance" in task:
                return cli_result("Hi", len(tasks))
            for name in ("utility", "queries", "turn_ids", "facts", "claims"):
                if f'"{name}"' in task:
                    return cli_result(json.dumps({name: []}), len(tasks))
            raise AssertionError(task[:120])

        with patch.object(agy.TextCheck, "_run", side_effect=sample), patch.object(Gemini, "complete") as api:
            self.assertEqual(execute(Batch(self.args), None), 0)
            count = len(tasks)
            self.assertEqual(execute(Batch(self.args), None), 0)
            self.assertEqual(len(tasks), count)
            api.assert_not_called()
        stats = Batch(self.args).audit()
        self.assertEqual(len(stats), len(METHODS))
        self.assertEqual(stats[cot.FRAMEWORK]["samples"], 3)
        self.assertEqual(sum(s["http_attempts"] for s in stats.values()), count)
        with (self.args.output_dir / "usage_by_method.csv").open(encoding="utf-8") as f:
            total = list(csv.DictReader(f))[-1]
        self.assertEqual(int(total["total_tokens"]), 21 * count)
        self.assertEqual(int(total["thinking_tokens"]), 7 * count)
        self.assertEqual(int(total["answer_tokens"]), 2 * count)
        self.assertEqual(int(total["missing_total"]), 0)

    def test_quota_resume_preserves_accepted_stage(self):
        self.args.framework = ["direct_thinking"]
        self.args.wait_for_quota = True
        replies = [cli_result('{"claims":[]}'), agy.failure("quota exceeded"), cli_result('{"utility":[]}', 2)]
        snapshots = []
        def check_sleep(seconds):
            if seconds == 600:
                snapshots.append(load(self.args.output_dir / "progress.json"))
        self.sleep.side_effect = check_sleep
        with patch.object(agy.TextCheck, "_run", side_effect=replies) as run, \
                patch.object(agy, "quota_remaining", side_effect=[25, 0, None, 0, 7]) as probes:
            self.assertEqual(execute(Batch(self.args), None), 0)
            self.assertEqual(run.call_count, 3)
            self.assertEqual(probes.call_count, 5)
        self.assertEqual(len(snapshots), 3)
        for state in snapshots:
            self.assertEqual(state["phase"], "waiting_for_quota")
            self.assertTrue(state["next_probe_at"])
            self.assertEqual(state["active"], 0)
        stats = Batch(self.args).audit()["direct_thinking"]
        self.assertEqual(stats["http_attempts"], 3)
        self.assertEqual(stats["accepted_calls"], 2)
        self.assertEqual(stats["total_tokens"], 42)

    def test_starting_with_zero_quota_waits_before_first_turn(self):
        self.args.framework = ["direct_thinking"]
        self.args.wait_for_quota = True
        replies = [cli_result('{"claims":[]}'), cli_result('{"utility":[]}', 2)]
        with patch.object(agy.TextCheck, "_run", side_effect=replies) as run, \
                patch.object(agy, "quota_remaining", side_effect=[0, None, 55]) as probes:
            self.sleep.side_effect = lambda seconds: self.assertEqual((seconds, run.call_count), (600, 0))
            self.assertEqual(execute(Batch(self.args), None), 0)
            self.assertEqual(self.sleep.call_count, 2)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(execute(Batch(self.args), None), 0)
            self.assertEqual(probes.call_count, 3)

    def test_usage_handles_unavailable_timestamp_and_other_models(self):
        lines = ("Gemini Models\tWeekly Limit Remaining\t42%\t2020-01-01T00:00:00Z\n"
                 "Gemini Models\tFive Hour Limit Remaining\t0%\tunknown\n"
                 "Other Models\tWeekly Limit Remaining\t0%\tunknown\n")
        runtime = ("agy", ".", 60)
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, lines)) as run:
            self.assertEqual(agy.quota_remaining(runtime), 0)
            self.assertEqual(run.call_args.args[0], ["agy", "usage"])
            run.return_value.stdout = lines.replace("0%", "10%", 1)
            self.assertEqual(agy.quota_remaining(runtime), 10)
            run.return_value.stdout = lines.replace("0%", "unavailable", 1)
            self.assertIsNone(agy.quota_remaining(runtime))
            run.return_value.stdout = lines.replace("42%", "0%").replace("Remaining\t0%\tunknown", "Remaining\t1%")
            self.assertEqual(agy.quota_remaining(runtime), 0)
            run.return_value.stdout = "Other Models\tWeekly Limit Remaining\t0%\tunknown"
            self.assertIsNone(agy.quota_remaining(runtime))
            run.side_effect = subprocess.TimeoutExpired(["agy", "usage"], 60)
            self.assertIsNone(agy.quota_remaining(runtime))

    def test_short_throttle_and_catalog_failure_retry_low_without_stopping(self):
        self.args.framework = ["direct_thinking"]
        self.args.wait_for_quota = True
        delays = []
        self.sleep.side_effect = lambda seconds: delays.append(seconds)
        replies = [agy.failure("invalid model selection: gemini-4-hydrogen-low is not recognized"),
                   agy.failure("429 too many requests"), agy.failure("429 too many requests"),
                   cli_result('{"claims":[]}'), cli_result('{"utility":[]}', 2)]
        with patch.object(agy.TextCheck, "_run", side_effect=replies), \
                patch.object(agy, "quota_remaining", side_effect=[81, 80, 77]), \
                patch.object(Gemini, "complete") as api:
            self.assertEqual(execute(Batch(self.args), None), 0)
            api.assert_not_called()
        self.assertEqual([n for n in delays if n > 3], [20, 40])
        self.assertEqual(load(self.args.output_dir / "progress.json")["failures"], [])

    def test_six_simultaneous_throttles_share_one_quota_poll_loop(self):
        self.args.framework = ["direct_thinking"]
        self.args.workers = 6
        self.args.wait_for_quota = True
        self.args.dataset.write_text("".join(
            json.dumps({"id": str(i), "turns": [f"Text {i}"]}) + "\n" for i in range(7)), encoding="utf-8")
        ids = count(1)
        simultaneous = threading.Barrier(6, timeout=5)
        def reply(task):
            i = next(ids)
            if 3 <= i <= 8:
                simultaneous.wait()
                raise agy.failure("429 Too many requests")
            text = '{"utility":[]}' if "Rate the information value" in task else '{"claims":[]}'
            return cli_result(text, i)
        batch = Batch(self.args)
        with patch.object(agy.TextCheck, "_run", side_effect=reply), \
                patch.object(agy, "quota_remaining", side_effect=[5, 0, 15]) as probes:
            self.assertEqual(execute(batch, None), 0)
            self.assertEqual(probes.call_count, 3)
        self.assertEqual(sum(c.args == (600,) for c in self.sleep.call_args_list), 1)
        self.assertEqual(batch.gate.peak, 6)
        self.assertIn(1, [e["to"] for e in batch.gate.events])
        self.assertEqual(batch.completed["direct_thinking"], 7)
        self.assertFalse(batch.failed)

    def test_no_quota_wait_on_fatal_configuration_error(self):
        self.args.framework = ["direct_thinking"]
        self.args.wait_for_quota = True
        with patch.object(agy.TextCheck, "_run", side_effect=agy.failure("authentication required")), \
                patch.object(agy, "quota_remaining", return_value=None) as probes:
            self.assertEqual(execute(Batch(self.args), None), 1)
            probes.assert_called_once()  # Startup only.
        self.assertIn("authentication", load(self.args.output_dir / "progress.json")["stop_reason"])


class GeminiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        dataset = root / "test.jsonl"
        dataset.write_text("".join(json.dumps({"id": str(i), "turns": [f"Hi {i}", "SECRET"]}) + "\n"
                                   for i in range(3)), encoding="utf-8")
        self.args = Namespace(dataset=dataset, output_dir=root / "out", framework=None, n=3, backend="api",
                              max_output_tokens=1024, workers=1, retry_rounds=1)
        self.requests = []
        self.fail = set()
        for context in (patch.object(Gemini, "complete", side_effect=self.complete),
                        patch("time.sleep"), redirect_stdout(StringIO())):
            context.__enter__()
            self.addCleanup(context.__exit__, None, None, None)

    def complete(self, messages, stage, schema):
        self.assertNotIn("SECRET", str(messages))
        self.requests.append((stage, messages[1]["content"]))
        if len(self.requests) in self.fail:
            raise ApiError("simulated request failure", retryable=False)
        if schema is None:
            return fake_response("Hello")
        field, = schema["properties"]
        return fake_response(json.dumps({field: []}))

    def batch(self):
        batch = Batch(self.args)
        batch.restore()
        return batch

    def test_protocol(self):
        msgs = [{"role": "system", "content": "rules"}, {"role": "user", "content": "sample"}]
        body = payload(GeminiConfig(), msgs, None)
        self.assertEqual(body["generationConfig"], {
            "maxOutputTokens": 1024, "temperature": 0.0, "thinkingConfig": {"thinkingLevel": "MEDIUM"},
        })
        self.assertEqual(body["systemInstruction"]["parts"][0]["text"], "rules")
        self.assertEqual(payload(GeminiConfig(), msgs, {"type": "object"})["generationConfig"]
                         ["responseMimeType"], "application/json")
        text, meta = fake_response("ok", "MAX_TOKENS")
        self.assertEqual(text, "ok")
        self.assertEqual(meta["finish_reason"], "length")
        self.assertEqual(meta["usage"]["completion_tokens"], 32)

    @patch("runners.one_side_conversation.upstream_prompt_builder", return_value=lambda *a, **k: "mask")
    def test_smoke_then_resume_all(self, _builder):
        batch = self.batch()
        self.assertTrue(batch.run_phase("testkey", True))
        self.assertEqual(sum(batch.completed.values()), len(METHODS))
        count = len(self.requests)
        batch = self.batch()
        self.assertTrue(batch.run_phase("testkey", True))
        self.assertEqual(len(self.requests), count)
        self.assertTrue(batch.run_phase("testkey", False))
        self.assertEqual(sum(batch.completed.values()), len(METHODS) * 3)
        stats = batch.audit()
        self.assertEqual(stats[cot.FRAMEWORK]["samples"], 9)
        self.assertEqual(stats["one_side_conversation"]["accepted_calls"], 9)
        self.assertTrue(all(s["schema3_records"] == 3 for s in stats.values()))

    def test_skip_then_retry_in_dataset_order(self):
        self.args.framework = ["direct_thinking"]
        self.fail = {3}
        batch = self.batch()
        self.assertTrue(batch.run_phase("testkey", True))
        self.assertTrue(batch.run_phase("testkey", False))
        queries = [json.loads(q)["visible_turns"][0]["text"] for stage, q in self.requests if stage == "direct"]
        self.assertEqual(queries, ["Hi 0", "Hi 1", "Hi 2", "Hi 1"])
        self.assertFalse(batch.failed)
        pred, _ = paths(batch.output, "direct_thinking", batch.config.model)
        self.assertEqual([r["dialog_id"] for r in load(pred)], ["0", "1", "2"])

    def test_partial_cot_keeps_samples_on_restart(self):
        self.args.framework = [cot.FRAMEWORK, "direct_thinking"]
        self.args.retry_rounds = 0
        self.fail = {2}
        batch = self.batch()
        self.assertFalse(batch.run_phase("testkey", True))
        self.assertEqual(batch.completed, {"direct_thinking": 1})
        self.assertEqual(len(batch.failed), 1)
        batch = self.batch()
        count = len(self.requests)
        self.assertTrue(batch.run_phase("testkey", True))
        self.assertEqual(len(self.requests) - count, 2)
        self.assertEqual(batch.audit(True)[cot.FRAMEWORK]["http_attempts"], 4)
        self.args.n = 5
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            self.batch()


if __name__ == "__main__":
    unittest.main()
