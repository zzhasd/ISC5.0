"""Offline regression tests. No provider credentials or HTTP connections."""

import io
import json
import os
import sys
import tempfile
import threading
import unittest
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from email.message import Message
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import OpenerDirector

import run_deepseek_inference as ds
from inference_batch import PRISM_MODES, load, paths
from runners.dashscope import ApiError, DashScope


def answer(schema):
    text = "A reply" if schema is None else json.dumps({next(iter(schema["properties"])): []})
    return text, dict(provider_model=ds.CONFIG.model, finish_reason="stop", usage={"completion_tokens": 3})


class SchedulingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_whole_methods_then_halves_then_leave_small_queues(self):
        slots = [ds.Slot(f"test{i}", i, 20) for i in range(5)]
        queue = deque((m, deque(range(100))) for m in ds.METHODS)
        ds.assign(slots, queue)
        self.assertEqual([s.method for s in slots], list(ds.METHODS[:5]))
        slots[3].method = None
        slots[3].pending.clear()
        ds.assign(slots, queue)
        self.assertEqual(slots[3].method, ds.METHODS[5])

        # Three active methods, two newly idle keys, no new methods.
        for i, size in enumerate((71, 51, 20, 0, 0)):
            slots[i].method = ds.METHODS[i] if size else None
            slots[i].running = 20 if size else 0
            slots[i].pending = deque(range(20, 20 + size))
        ds.assign(slots, deque())
        self.assertEqual([len(s.pending) for s in slots], [36, 26, 20, 35, 25])
        for i, size in enumerate((71, 51, 20)):
            ids = [n for s in slots if s.method == ds.METHODS[i] for n in s.pending]
            self.assertEqual(sorted(ids), list(range(20, 20 + size)))
        small = [ds.Slot("a", 1, 20), ds.Slot("b", 2, 20)]
        ds.assign(small, deque([("one", deque(range(9)))]))
        self.assertIsNone(small[1].method)

    def test_backoff_is_per_key_and_stale_bursts_count_once(self):
        gate, other = ds.KeyLimit(1), ds.KeyLimit(2)
        late = gate.enter()
        for target, kind in ((10, "rate_limit"), (5, "connection"), (2, "connection")):
            error = ApiError("busy", retryable=True, kind=kind)
            gate.leave(gate.enter(), 1, error)
            if target == 10:
                gate.leave(late, 1, error)
            self.assertEqual(gate.limit, target)
            self.assertGreater(gate.pause_until, ds.time.monotonic())
            gate.pause_until = 0
        self.assertEqual(other.limit, 20)
        for target in (5, 10, 20):
            for _ in range(gate.limit * 2):
                gate.leave(gate.enter(), 1, None)
            self.assertEqual(gate.limit, target)
        self.assertEqual(gate.active, 0)
        gate.leave(gate.enter(), 1, ApiError("one bad row", retryable=False, status=400))
        self.assertIsNone(gate.fatal)

    def test_http_429_honors_retry_after_and_releases_work(self):
        gate = ds.KeyLimit(1)
        client = ds.Client("test-key", gate)
        error = HTTPError("https://invalid.test", 429, "busy", {"Retry-After": "90"},
                          io.BytesIO(b'{"error":"busy"}'))
        with patch.object(client._opener, "open", side_effect=error) as request:
            start = ds.time.monotonic()
            with self.assertRaises(ApiError):
                client.complete([], "test", None)
            body = json.loads(request.call_args.args[0].data)
        self.assertTrue(gate.unavailable)
        self.assertGreaterEqual(gate.offline_until - start, 90)
        self.assertEqual(gate.limit, 10)
        self.assertEqual(body["model"], "DeepSeek-V4.1-Flash")
        self.assertEqual(body["thinking_token_budget"], 1024)
        self.assertTrue(body["stream"])
        with self.assertRaises(ApiError) as blocked:
            client.fork().complete([], "test", None)
        self.assertEqual(blocked.exception.kind, "not_sent")

    def test_ten_methods_use_only_deepseek_and_reject_other_versions(self):
        model = "DeepSeek-V4.1-Flash-1214"
        sent = []

        def stream(opener, request, timeout):
            payload = json.loads(request.data)
            sent.append((request.full_url, payload["model"], payload["reasoning_effort"]))
            schema = payload.get("response_format", {}).get("json_schema", {}).get("schema")
            text, _ = answer(schema)
            chunk = dict(model=model, choices=[dict(delta=dict(content=text), finish_reason="stop")])
            response = io.BytesIO(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n".encode())
            response.headers = Message()
            response.headers["Content-Type"] = "text/event-stream"
            return response

        with tempfile.TemporaryDirectory() as root, patch.object(OpenerDirector, "open", stream), \
                patch.object(ds.one_side_conversation, "upstream_prompt_builder", return_value=lambda *a, **kw: "mask"), \
                patch.object(ds, "read_keys", return_value=[f"mock{i}" for i in range(5)]):
            args = ["--smoke", "--output-dir", root, "--retry-rounds", "0"]
            self.assertEqual(ds.main(args), 0)
            self.assertEqual(set(sent), {("https://tjusai.xzinfra.com/v1/chat/completions",
                                         "DeepSeek-V4.1-Flash", "max")})
            self.assertEqual(len(list(Path(root).rglob(f"predictions_{model}_*.json"))), 10)
            model = "DeepSeek-V4.1-Flash-1017"
            client = ds.Client("offline", ds.KeyLimit(1))
            with self.assertRaisesRegex(ApiError, "expected DeepSeek-V4.1-Flash-1214"):
                client.complete([], "test", None)

    def test_real_concurrency_limit_including_forks(self):
        gate = ds.KeyLimit(1)
        client = ds.Client("test-key", gate)
        barrier = threading.Barrier(20, timeout=10)

        def complete(*_):
            barrier.wait()
            return answer(None)

        with patch.object(DashScope, "complete", complete), ThreadPoolExecutor(max_workers=40) as pool:
            results = list(pool.map(lambda _: client.fork().complete([], "test", None), range(40)))
        self.assertEqual((len(results), gate.active, gate.peak), (40, 0, 20))


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dataset = self.root / "test.jsonl"
        self.out = self.root / "output"
        self.rows(3)
        self.args = ["--dataset", str(self.dataset), "--output-dir", str(self.out),
                     "--retry-rounds", "1", "--workers", "2"]
        self.stdout = self.enterContext(redirect_stdout(io.StringIO()))
        self.keys = [f"offline-account-{i}" for i in range(5)]
        self.enterContext(patch.dict(os.environ, TJUSAI_API_KEYS=" ".join(self.keys)))
        self.enterContext(patch("time.sleep"))
        self.enterContext(patch.object(ds.one_side_conversation, "upstream_prompt_builder",
                                       return_value=lambda dialogue, *a, **k: str(dialogue)))
        self.requests = []
        self.fail = None

        def fake(client, messages, stage, schema):
            if "HIDDEN-B" in str(messages):
                raise AssertionError("hidden text reached a prompt")
            self.requests.append((client.gate.number, stage, messages[-1]["content"]))
            if self.fail:
                self.fail(client, stage, messages[-1]["content"])
            return answer(schema)

        self.enterContext(patch.object(DashScope, "complete", fake))

    def rows(self, n):
        self.dataset.write_text("".join(json.dumps({"id": str(i), "turns": [f"Line {i}", "HIDDEN-B"]}) + "\n"
                                        for i in range(n)), encoding="utf-8")

    def run_batch(self, *options):
        return ds.main([*self.args, *options])

    def test_ten_runners_and_resume_no_requests(self):
        self.assertEqual(self.run_batch("--status"), 0)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.run_batch("--smoke"), 0)
        self.assertEqual(self.run_batch(), 0)
        count = len(self.requests)
        self.assertEqual(self.run_batch("--audit"), 0)
        with patch.object(ds, "read_keys", side_effect=AssertionError("should not need credentials")):
            self.assertEqual(self.run_batch(), 0)
        self.assertEqual(len(self.requests), count)
        stats = load(self.out / "summary.json")
        self.assertEqual(len(stats["methods"]), 10)
        self.assertEqual(stats["methods"][ds.cot.FRAMEWORK]["samples"], 45)
        self.assertEqual(len(list(self.out.rglob("predictions_*.json"))), 10)
        for method in ds.METHODS:
            pred, report = paths(self.out, method, ds.CONFIG.model)
            self.assertEqual([r["dialog_id"] for r in load(pred)], ["0", "1", "2"])
            self.assertEqual(load(report)["configuration"]["model"], "DeepSeek-V4.1-Flash-1214")
            if method in PRISM_MODES:
                self.assertEqual(load(report)["ablation"], PRISM_MODES[method])
                self.assertEqual(pred.parent.parent.name, ds.PRISM)

    def test_first_row_cannot_block_others_and_retry_keeps_stages(self):
        def fail(client, stage, text):
            if stage == "direct" and "Line 0" in text and sum("Line 0" in t for _, _, t in self.requests) == 1:
                raise ApiError("simulated temporary row rejection", retryable=False)
            if stage == "utility" and sum(s == "utility" for _, s, _ in self.requests) == 1:
                raise ApiError("error " + client._api_key, retryable=False)
        self.fail = fail
        self.assertEqual(self.run_batch("--framework", "direct_thinking"), 0)
        stages = Counter(s for _, s, _ in self.requests)
        self.assertEqual(stages, {"direct": 4, "utility": 4})
        texts = [t for _, s, t in self.requests if s == "direct"]
        self.assertIn("Line 0", texts[-1])
        self.assertEqual(load(self.out / "progress.json")["round"], 2)
        for path in self.out.rglob("*.json"):
            self.assertNotIn("offline-account-", path.read_text(encoding="utf-8"))
        self.assertNotIn("offline-account-", self.stdout.getvalue())

    def test_failed_cot_and_prism_resume_inside_the_dialogue(self):
        self.rows(1)
        options = ["--framework", ds.cot.FRAMEWORK, "--framework", ds.PRISM, "--retry-rounds", "0"]

        def fail(client, stage, text):
            if stage == "pragmatic_scout" or (stage == "staab_cot" and
                                               sum(s == stage for _, s, _ in self.requests) == 4):
                raise ApiError("simulated failure", retryable=False)
        self.fail = fail
        self.assertEqual(self.run_batch(*options), 1)
        self.assertEqual(len(load(self.out / "progress.json")["failures"]), 2)
        self.fail = None
        self.assertEqual(self.run_batch(*options), 0)
        stages = Counter(s for _, s, _ in self.requests)
        self.assertEqual(stages["staab_cot"], 16)
        self.assertEqual(stages["profile_scout"], 1)
        self.assertEqual(stages["pragmatic_scout"], 2)

    def test_invalid_key_does_not_stop_others(self):
        self.rows(24)
        def fail(client, stage, text):
            if client.gate.number == 1:
                raise ApiError("authentication", status=401, retryable=False)
        self.fail = fail
        self.assertEqual(self.run_batch("--framework", "direct_thinking"), 0)
        p = load(self.out / "progress.json")
        self.assertEqual(p["complete"], 24)
        self.assertTrue(p["keys"][0]["disabled"])
        self.assertTrue(any(k != 1 for k, _, _ in self.requests))

    def test_persistent_row_keeps_partial_export_and_recovers_on_restart(self):
        def fail(client, stage, text):
            if stage == "direct" and "Line 0" in text:
                raise ApiError("data_inspection_failed", status=403, retryable=False)
        self.fail = fail
        options = ["--framework", "direct_thinking"]
        self.assertEqual(self.run_batch(*options), 1)
        pred, _ = paths(self.out, "direct_thinking", ds.CONFIG.model)
        self.assertEqual([r["dialog_id"] for r in load(pred)], ["1", "2"])
        self.assertEqual(load(self.out / "progress.json")["failures"][0]["dialog_id"], "0")
        self.fail = None
        self.requests.clear()
        self.assertEqual(self.run_batch(*options), 0)
        self.assertEqual(len(self.requests), 2)
        self.assertIn("Line 0", self.requests[0][2])
        self.assertEqual([r["dialog_id"] for r in load(pred)], ["0", "1", "2"])

    def test_corrupt_row_recomputed_and_different_dataset_refused(self):
        options = ["--framework", "direct_thinking"]
        self.assertEqual(self.run_batch(*options), 0)
        (self.out / ".checkpoints" / "direct_thinking" / "00001.json").write_text("{", encoding="utf-8")
        self.requests.clear()
        self.assertEqual(self.run_batch(*options), 0)
        self.assertEqual(len(self.requests), 2)
        self.assertIn("Line 1", self.requests[0][2])
        self.rows(4)
        with self.assertRaisesRegex(ValueError, "different dataset"):
            self.run_batch(*options)

    def test_interrupt_preserves_partial_stage_and_rebuilds_export(self):
        self.rows(1)
        options = ["--framework", "direct_thinking"]

        def interrupt(client, stage, text):
            if stage == "utility":
                raise KeyboardInterrupt()
        self.fail = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_batch(*options)
        self.assertEqual(load(self.out / "progress.json")["phase"], "interrupted")
        self.fail = None
        self.assertEqual(self.run_batch(*options), 0)
        self.assertEqual([s for _, s, _ in self.requests], ["direct", "utility", "utility"])

    def test_export_busy_does_not_cancel_inference(self):
        original = ds.Batch.export
        busy = True

        def temporarily_busy(batch, methods):
            nonlocal busy
            if busy:
                busy = False
                raise PermissionError("temporary lock")
            return original(batch, methods)

        with patch.object(ds.Batch, "export", temporarily_busy):
            self.assertEqual(self.run_batch("--framework", "direct_thinking"), 0)
        self.assertEqual(len(self.requests), 6)

    def test_distinct_keys_required(self):
        args = ds.parse_args(["--keys-stdin"])
        with patch("sys.stdin", io.StringIO("\n".join(self.keys))):
            self.assertEqual(ds.read_keys(args), self.keys)
        with patch("sys.stdin", io.StringIO("same\n" * 5)), self.assertRaises(ValueError):
            ds.read_keys(args)

    def test_default_directory_and_automatic_windows_keys(self):
        args = ds.parse_args([])
        self.assertEqual(args.output_dir, ds.LAB / "outputs" / "dailydialog200_deepseek")
        vault = Mock()
        vault.CredRead.return_value = {"CredentialBlob": "\n".join(self.keys).encode("utf-16-le")}
        with patch.dict(os.environ, {}, clear=True), patch.object(sys, "platform", "win32"), \
                patch.dict(sys.modules, win32cred=vault, pywintypes=Mock()), \
                patch("sys.stdin", io.StringIO("\n".join(self.keys))), \
                patch.object(ds.getpass, "getpass", side_effect=AssertionError("unexpected prompt")), \
                patch.object(ds, "Scheduler", side_effect=AssertionError("unexpected inference")):
            self.assertEqual(ds.main(["--save-keys"]), 0)
            self.assertEqual(ds.read_keys(args), self.keys)
            self.assertEqual(ds.read_keys(ds.parse_args(["--key-count", "2"])), self.keys[:2])
        vault.CredWrite.assert_called_once()
        entry = vault.CredWrite.call_args.args[0]
        self.assertEqual(entry["TargetName"], ds.CREDENTIAL_TARGET)
        self.assertEqual(entry["Persist"], vault.CRED_PERSIST_LOCAL_MACHINE)
        self.assertEqual(entry["CredentialBlob"].splitlines(), self.keys)
        self.assertNotIn("offline-account-", self.stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
