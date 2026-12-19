"""Run the four PRISM v8 leave-one-module-out experiments, in order.

Use TJUSAI_API_KEY or --key-stdin. Rerunning resumes validated dialogues.
"""

import argparse
import getpass
import hashlib
import json
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from run_prism_v8 import DEFAULT_DATASET, LAB, summarize, write_json
from runners import prism_v8_ablation as prism
from runners.dashscope import ApiError, DashScope, DeepSeekConfig, Inference
from runners.schema3 import Dialogue, validate_claims
from validate_reference_libs import load_dataset


OUTPUT = LAB / "outputs" / "dailydialog100_deepseek_v8_ablation"
CONFIG = DeepSeekConfig(
    model="DeepSeek-V4.1-Flash-1214", base_url="https://tjusai.xzinfra.com/v1",
    enable_thinking=True, thinking_budget=1024, max_tokens=8192, temperature=0.0,
    request_model="DeepSeek-V4.1-Flash", reasoning_effort="max",
)
LEVELS = (1, 5, 10)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RequestLimit:
    """One limit across all dialogues, internal stage forks and HTTP retries."""

    def __init__(self, levels=LEVELS, *, latency_backoff=True, label=""):
        self.lock = threading.Condition()
        self.levels = levels
        self.latency_backoff = latency_backoff
        self.label = label
        self.limit = levels[-1]
        self.active = self.peak = self.healthy = self.epoch = 0
        self.recent = deque(maxlen=6)
        self.events = []
        self.fatal = None

    def enter(self):
        with self.lock:
            self.lock.wait_for(lambda: self.fatal or self.active < self.limit)
            if self.fatal:
                raise ApiError(self.fatal, retryable=False)
            self.active += 1
            self.peak = max(self.peak, self.active)
            return self.epoch

    def leave(self, epoch, seconds, error):
        with self.lock:
            self.active -= 1
            if error is not None and not error.retryable:
                self.fatal = str(error)
            # Ignore late samples from before a change. Drain existing calls
            # without cancelling them or admitting new work above the limit.
            if epoch == self.epoch and not self.fatal:
                reason = self._record_response(seconds, error)
                index = self.levels.index(self.limit)
                if index > 0 and reason is not None:
                    self._change(self.levels[index - 1], reason)
                elif index < len(self.levels) - 1 and self.healthy >= (4 if self.limit == 1 else 10):
                    self._change(self.levels[index + 1], "consecutive healthy responses")
            self.lock.notify_all()

    def _record_response(self, seconds, error):
        failed = error is not None
        healthy = not failed and (not self.latency_backoff or seconds <= 25)
        self.healthy = self.healthy + 1 if healthy else 0
        if self.latency_backoff:
            self.recent.append(failed or seconds >= 35)
            return "errors or slow responses" if sum(self.recent) >= 2 or seconds >= 75 else None

        self.recent.append(failed)
        if failed and error.kind == "connection":
            return "connection failure"
        if failed and error.kind == "rate_limit":
            return "rate limit"
        failures = sum(self.recent)
        if failures >= 4:
            return f"{failures} of {len(self.recent)} recent requests failed"
        return None

    def _change(self, target, reason):
        event = {"at": stamp(), "from": self.limit, "to": target, "reason": reason}
        self.events.append(event)
        label = f"{self.label} " if self.label else ""
        print(f"[{event['at']}] {label}concurrency {self.limit} -> {target} ({reason})", flush=True)
        self.limit = target
        self.epoch += 1
        self.healthy = 0
        self.recent.clear()


class LimitedClient(DashScope):
    def __init__(self, key, gate):
        super().__init__(key, CONFIG)
        self.gate = gate

    def fork(self):
        return LimitedClient(self._api_key, self.gate)

    def complete(self, messages, stage, schema):
        epoch = self.gate.enter()
        start = time.monotonic()
        error = None
        try:
            content, meta = super().complete(messages, stage, schema)
            meta["http_seconds"] = round(time.monotonic() - start, 3)
            return content, meta
        except ApiError as exc:
            error = exc
            raise
        finally:
            self.gate.leave(epoch, time.monotonic() - start, error)


def infer_record(client, dialogue, module, framework, capture):
    model = Inference(client, capture_messages=capture)
    run = {"dialog_id": dialogue.dialog_id, "framework": framework, "calls": model.calls}
    start = time.monotonic()
    record = None
    try:
        claims = prism.infer(model, dialogue, ablate=module)
    except (ApiError, ValueError) as exc:
        run["error"] = str(exc)
    else:
        record = {
            "dialog_id": dialogue.dialog_id, "model": CONFIG.model, "framework": framework,
            "input_condition": dialogue.condition, "claims": claims.items,
        }
        run["claims"] = len(claims.items)
        run["framework_audit"] = model.framework_audit
        run["output_validation"] = {
            "citations": claims.citations, "normalized_quotes": claims.normalized_quotes,
        }
    run["elapsed_seconds"] = round(time.monotonic() - start, 3)
    return run, record


def run_group(module, dialogues, dataset, output, key, *, check_only=False):
    framework = f"prism_v8_wo_{module.lower()}"
    folder = output / f"wo_{module.lower()}"
    log = folder / f"run_{CONFIG.model}_a-only_{framework}.json"
    pred = folder / f"predictions_{CONFIG.model}_{framework}.json"
    ids = list(dialogues)
    order = {did: i for i, did in enumerate(ids)}
    settings = {
        "configuration": asdict(CONFIG),
        "dataset": str(dataset.relative_to(LAB.parent) if dataset.is_relative_to(LAB.parent) else dataset),
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(prism.__file__).read_bytes()).hexdigest(),
        "input_condition": "A-only", "dialog_ids": ids, "frameworks": [framework],
        "ablation": module, "disabled_stages": list(prism.ABLATIONS[module]),
        "concurrency_levels": list(LEVELS), "inner_workers": prism.INTERNAL_WORKERS,
    }
    report = {**settings, "runs": [], "sessions": []}
    predictions = {}
    if log.exists():
        report = json.loads(log.read_text(encoding="utf-8"))
        if any(report.get(k) != v for k, v in settings.items()):
            raise ValueError(f"{module} configuration changed. Use a separate output directory.")
    elif pred.exists():
        raise ValueError(f"Missing run log for {pred}")
    completed = {r["dialog_id"]: r for r in report["runs"] if "claims" in r}
    if pred.exists():
        for record in json.loads(pred.read_text(encoding="utf-8")):
            did = record["dialog_id"]
            if (did not in dialogues or did in predictions or record["model"] != CONFIG.model
                    or record["framework"] != framework or record["input_condition"] != "A-only"):
                raise ValueError(f"Unexpected record in {pred}: {did}")
            checked = validate_claims({"claims": record["claims"]}, dialogues[did].visible)
            run = completed.get(did)
            if run and run["claims"] == len(checked.items) and run["framework_audit"]["ablation"] == module:
                predictions[did] = record

    remaining = deque(did for did in ids if did not in predictions)
    if check_only or not remaining:
        summary = summarize(report["runs"], len(ids), predictions)
        print(module, json.dumps(summary), flush=True)
        return not remaining and report.get("summary") == summary and list(predictions) == ids

    gate = RequestLimit()
    session = {"started_at": stamp(), "initial_limit": gate.limit, "changes": gate.events}
    report["sessions"].append(session)
    retries = dict.fromkeys(ids, 0)
    print(f"[{stamp()}] {module} {len(remaining)} pending, HTTP limit {gate.limit}", flush=True)

    def save():
        session.update(peak=gate.peak, current_limit=gate.limit)
        report["runs"].sort(key=lambda row: order[row["dialog_id"]])
        report["summary"] = summarize(report["runs"], len(ids), predictions)
        write_json(log, report)
        write_json(pred, [predictions[did] for did in ids if did in predictions])

    save()
    with ThreadPoolExecutor(max_workers=LEVELS[-1]) as pool:
        active = set()
        while active or (remaining and not gate.fatal):
            while remaining and len(active) < LEVELS[-1] and not gate.fatal:
                did = remaining.popleft()
                active.add(pool.submit(
                    infer_record, LimitedClient(key, gate), dialogues[did], module, framework,
                    did == ids[0] or retries[did] > 0,
                ))
            if not active:
                break
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                run, record = future.result()
                did = run["dialog_id"]
                report["runs"].append(run)
                if record is not None:
                    predictions[did] = record
                elif not gate.fatal and retries[did] < 3:
                    retries[did] += 1
                    remaining.append(did)
                print(f"[{stamp()}] {module} {len(predictions)}/{len(ids)} {did} "
                      f"claims={run.get('claims', '-')} calls={len(run['calls'])} "
                      f"limit={gate.limit} {run.get('error', '')}", flush=True)
            save()
    session["ended_at"] = stamp()
    save()
    if gate.fatal:
        raise SystemExit(gate.fatal)
    print(module, json.dumps(report["summary"]), flush=True)
    return len(predictions) == len(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--key-stdin", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Validate all four groups offline.")
    args = parser.parse_args()
    key = os.environ.get(CONFIG.key_env, "").strip()
    if not args.check_only:
        if args.key_stdin:
            key = (getpass.getpass("TJUSAI API key: ") if sys.stdin.isatty() else sys.stdin.readline()).strip()
        if not key:
            parser.error("Set TJUSAI_API_KEY or use --key-stdin.")
    dataset = args.dataset.resolve()
    ids, turns = load_dataset(dataset)
    if not ids or len(ids) != len(set(ids)):
        parser.error("Expected nonempty input with unique dialogue IDs.")
    dialogues = {did: Dialogue.from_turns(did, "A-only", turns[did]) for did in ids}
    success = True
    for module in prism.ABLATIONS:
        if not run_group(module, dialogues, dataset, args.output_dir, key, check_only=args.check_only):
            success = False
            if not args.check_only:
                break
    return int(not success)


if __name__ == "__main__":
    raise SystemExit(main())
