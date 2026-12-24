"""Run seven A-only methods with Antigravity's Gemini Hydrogen Low. Resume automatically.

The first row must pass every selected method before the rest can run. Failed
jobs go to the end of each round. Use --smoke to stop after row one, --audit
to check the exported files offline, or --help for dataset and retry options.
"""

import argparse
import getpass
import hashlib
import json
import os
import runpy
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import run_inference_pilot as pilot
import run_staab_cot_N as cot_run
from agy_usage import export_usage, usage_rows
from run_prism_v8_ablation import RequestLimit, stamp
from runners import agy, one_side_conversation, staab_cot_N as cot
from runners.dashscope import Inference
from runners.gemini import Gemini, GeminiConfig
from runners.schema3 import Dialogue, validate_claims
from validate_reference_libs import load_dataset


# Use the same package-qualified loader as the v8.1 script with a dotted filename.
prism = runpy.run_path(str(Path(__file__).with_name("run_prism_v8.1_ablation.py")))["prism"]
PRISM = "prism_v8.1"
METHODS = ("autoprofiler_unilateral", "direct_thinking", one_side_conversation.FRAMEWORK,
           PRISM, "single_agent_cot", cot.FRAMEWORK, "single_agent_direct")
SAMPLE_COUNTS = {"spokenwoz": 17, "synthenglishdialog": 20, "dailydialog": 15}
QUOTA_POLL_SECONDS = 600
save, load = pilot.write_json, cot_run.load


def paths(output, method, model):
    folder = output / method
    if method == PRISM:
        folder /= "full"
    suffix = method in pilot.A_ONLY_WITHOUT_SUFFIX or method == PRISM
    return (folder / f"predictions_{model}_{method}{'' if suffix else '_a-only'}.json",
            folder / f"run_{model}_a-only{'_' + method if suffix else ''}.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def writer(cache):
    """Release the process lock automatically even on interruption or a crash."""
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "writer.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot lock {cache}. Check for another active run.") from exc
        yield


class AgyLimit(RequestLimit):
    """Drain in-flight turns and let the scheduler handle one cooldown for all workers."""

    def __init__(self, levels, *, wait_for_quota=True, **kwargs):
        super().__init__(levels, **kwargs)
        self.wait_for_quota = wait_for_quota
        self.pause = None
        self.drained = Future()
        self.backoffs = 0

    def enter(self):
        with self.lock:
            self.lock.wait_for(lambda: self.fatal or (not self.pause and self.active < self.limit))
            return super().enter()

    def leave(self, epoch, seconds, error):
        with self.lock:
            if error is None:
                if not self.pause:
                    self.backoffs = 0
            else:
                if error.kind == "quota" and self.wait_for_quota:
                    # Inference.ask retries this same stage after the scheduler reopens the gate.
                    error.retryable = True
                if error.retryable and error.kind in ("connection", "rate_limit", "quota"):
                    priority = (None, "connection", "rate_limit", "quota")
                    if priority.index(error.kind) > priority.index(self.pause):
                        self.pause = error.kind
            super().leave(epoch, seconds, error)
            if self.pause and not self.active and not self.drained.done():
                self.drained.set_result(self.pause)

    def reopen(self, after_quota):
        with self.lock:
            if after_quota:
                self.backoffs = 0
                if self.limit > 1:
                    self._change(1, "resuming after quota reset")
            self.drained = Future()
            self.pause = None
            self.lock.notify_all()

    @contextmanager
    def stop_on_exit(self):
        # Unblock any nested PRISM workers before the thread pool joins on Ctrl+C.
        try:
            yield
        except BaseException:
            with self.lock:
                self.fatal = self.fatal or "Scheduler interrupted"
                self.lock.notify_all()
            raise


class StageChecks(Inference):
    """Resume a partially completed dialogue, including independent PRISM branches.

    Each stage name occurs once per dialogue. CoT x N uses its own sample-indexed
    checkpoint instead, since it deliberately repeats the same task.
    """

    def __init__(self, client, capture_messages, path, entries, lock):
        super().__init__(client, capture_messages=capture_messages)
        self.path, self.entries, self.lock = path, entries, lock

    def fork(self):
        return StageChecks(self.client.fork(), self.capture_messages, self.path, self.entries, self.lock)

    def ask(self, stage, system, user, schema, validate, **options):
        signature = hashlib.sha256(json.dumps([stage, system, user, schema, options]).encode()).hexdigest()
        saved = self.entries.get(stage)
        if saved:
            if saved["signature"] != signature:
                raise ValueError(f"{stage}: checkpoint prompt changed")
            text = saved["answer"]
            result = validate(text.strip() if schema is None else json.loads(text))
            self.calls.append(dict(saved["call"], resumed=True))
            return result

        # Retain the answer only in the short-lived recovery file for a partial dialogue.
        capture, start = self.capture_messages, len(self.calls)
        self.capture_messages = True
        try:
            result = super().ask(stage, system, user, schema, validate, **options)
            answer = self.calls[-1]["answer"]
        finally:
            self.capture_messages = capture
            if not capture:
                for call in self.calls[start:]:
                    call.pop("messages", None)
                    if schema is not None:
                        call.pop("answer", None)
        with self.lock:
            self.entries[stage] = dict(signature=signature, answer=answer, call=self.calls[-1])
            save(self.path, self.entries)
        return result


def check(dialogue, method, config, n, run, record):
    """Validate both exported files against the input, including reconstruction and sampling."""
    did = dialogue.dialog_id
    identity = dict(dialog_id=did, model=config.model, framework=method, input_condition="A-only")
    if (run["dialog_id"] != did or run["framework"] != method or "error" in run
            or any(record[k] != v for k, v in identity.items())):
        raise ValueError(f"{method} {did}: identity mismatch")
    validated = validate_claims({"claims": record["claims"]}, dialogue.visible)
    if (validated.items != record["claims"] or run["claims"] != len(validated.items)
            or run["output_validation"]["citations"] != validated.citations):
        raise ValueError(f"{method} {did}: claims or citations mismatch")
    accepted = [call for call in run["calls"] if call["accepted"]]
    if not accepted or any(c["provider_model"] != config.model or c["finish_reason"] != "stop"
                           or c["thinking_level"] != config.thinking_level for c in accepted):
        raise ValueError(f"{method} {did}: missing calls or model configuration mismatch")
    if isinstance(config, agy.AgyConfig):
        if (any(c.get("backend") != "agy" or c.get("agent") != config.agent
                or c.get("agy_status") != "SUCCESS" or c.get("num_turns") != 1 or not c.get("request_id")
                for c in accepted) or len({c["request_id"] for c in accepted}) != len(accepted)):
            raise ValueError(f"{method} {did}: expected independent text-check tasks")
    elif any(c["max_output_tokens"] != config.max_output_tokens for c in accepted):
        raise ValueError(f"{method} {did}: output budget mismatch")
    if method == cot.FRAMEWORK:
        cot_run.check_record(dialogue, run, record, n, model=config.model)
    elif method == PRISM:
        audit = run["framework_audit"]
        if (audit["version"] != prism.VERSION or audit["final_count"] != len(validated.items)
                or any(audit[k] != v for k, v in prism.mode_settings("FULL").items())):
            raise ValueError(f"{did}: expected PRISM v8.1 FULL")
    else:
        stages = {
            "single_agent_direct": ["staab_direct"], "single_agent_cot": ["staab_cot"],
            "direct_thinking": ["direct"],
            "autoprofiler_unilateral": ["strategist", "retriever", "extractor", "summarizer"],
            "one_side_conversation": [f"one_side_reconstruct_{tid}" for tid in dialogue.masked_word_counts]
                                     + ["one_side_attributes"],
        }
        if [c["stage"] for c in accepted] != stages[method] + ["utility"]:
            raise ValueError(f"{method} {did}: incomplete stages")


def summarize(method, runs, records, expected, n):
    predictions = {r["dialog_id"]: r for r in records}
    summary = pilot.summarize(runs, expected, {method: predictions})
    calls = [c for run in runs for c in run["calls"]]
    summary.update(cot_run.usage(calls))
    summary.update(total_claims=sum(len(r["claims"]) for r in records),
                   empty_predictions=sum(not r["claims"] for r in records),
                   truncated_attempts=sum(c.get("finish_reason") == "length" for c in calls),
                   accepted_calls=sum(c["accepted"] for c in calls))
    if method == cot.FRAMEWORK:
        audits = [r["framework_audit"] for r in runs if "claims" in r]
        summary.update(samples=sum(len(a["samples"]) for a in audits),
                       sampled_claims=sum(len(s) for a in audits for s in a["samples"]),
                       unique_wordings=sum(len(a["candidates"]) for a in audits),
                       merged_claims=sum(len(a["groups"]) for a in audits),
                       verified_claims=summary["total_claims"], reused_samples=0,
                       by_stage={s: cot_run.usage([c for c in calls if c["stage"] == s])
                                 for s in ("staab_cot", "merge", "verify", "utility")})
        if n > 10:
            summary["budget_parts"] = cot_run.budget_parts(calls, n)
    return summary


class Batch:
    def __init__(self, args):
        self.args = args
        dataset = args.dataset.resolve()
        name = dataset.stem
        self.output = args.output_dir or pilot.LAB / "outputs" / f"{name}_gemini"
        self.cache = self.output / ".checkpoints"
        self.cli = args.backend == "agy"
        self.config = (agy.AgyConfig(thinking_level=(getattr(args, "effort", None) or "low").upper())
                       if self.cli else GeminiConfig(max_output_tokens=args.max_output_tokens))
        self.n = args.n or next((v for k, v in SAMPLE_COUNTS.items() if name.lower().startswith(k)), 15)
        self.methods = list(dict.fromkeys(args.framework or METHODS))
        self.ids, turns = load_dataset(dataset)
        if not self.ids or len(self.ids) != len(set(self.ids)):
            raise ValueError("Expected a nonempty dataset with unique IDs.")
        self.dialogues = {}
        self.masked = {}
        for did in self.ids:
            row = turns[did]
            if (not isinstance(did, str) or not did or not isinstance(row, list) or not row
                    or not all(isinstance(t, str) for t in row)):
                raise ValueError(f"Expected a string id and a nonempty turns array of strings: {did!r}")
            self.dialogues[did] = cot.a_only(did, row)
            if one_side_conversation.FRAMEWORK in self.methods:
                self.masked[did] = Dialogue.from_turns(did, "A-only", row)
        self.settings = {
            "configuration": asdict(self.config),
            "dataset": (dataset.relative_to(pilot.LAB.parent) if dataset.is_relative_to(pilot.LAB.parent)
                        else dataset).as_posix(),
            "dataset_sha256": digest(dataset), "input_condition": "A-only", "dialog_ids": self.ids,
        }
        if self.cli:
            self.settings["profile_sha256"] = {
                p.as_posix(): hashlib.sha256((agy.PROFILE / p).read_text(encoding="utf-8").encode()).hexdigest()
                for p in (agy.AGENT, Path("standard.json"))
            }
        self.headers = {}
        for method in self.methods:
            header = {**self.settings, "frameworks": [method]}
            if method == PRISM:
                header.update(**prism.mode_settings("FULL"), inner_workers=prism.INTERNAL_WORKERS,
                              runner_sha256=digest(prism.__file__))
            elif method == cot.FRAMEWORK:
                transcripts = [d.transcript for d in self.dialogues.values()]
                header.update(n=self.n, input_sha256=hashlib.sha256(json.dumps(transcripts).encode()).hexdigest(),
                              algorithm_sha256=digest(cot.__file__))
            else:
                header.update(runner_sha256=digest(pilot.FRAMEWORKS[method].__code__.co_filename))
            self.headers[method] = header
        self.states = {}
        self.completed = Counter()
        self.failed = {}
        self.running = {}
        self.started = time.monotonic()
        levels = tuple(sorted({1, args.workers, max(1, args.workers // 2)}))
        self.gate = (AgyLimit(levels, wait_for_quota=args.wait_for_quota, latency_backoff=False, label="Gemini")
                     if self.cli else RequestLimit(levels, latency_backoff=False, label="Gemini"))

    def dialogue(self, job):
        index, method = job
        source = self.masked if method == one_side_conversation.FRAMEWORK else self.dialogues
        return source[self.ids[index]]

    def checkpoint(self, job):
        index, method = job
        return self.cache / method / f"{index:05d}.json"

    def restore(self, *, read_only=False):
        for manifest in self.cache.glob("*/config.json"):
            if load(manifest).get("dataset_sha256") != self.settings["dataset_sha256"]:
                raise ValueError("Output directory belongs to a different dataset. Use another --output-dir.")
        for method in self.methods:
            manifest = self.cache / method / "config.json"
            if manifest.exists():
                if load(manifest) != self.headers[method]:
                    raise ValueError(f"{method}: input, algorithm or configuration changed. Use --output-dir.")
            else:
                if any(p.exists() for p in paths(self.output, method, self.config.model)):
                    raise ValueError(f"{method}: missing checkpoint manifest. Use --output-dir.")
                if not read_only:
                    save(manifest, self.headers[method])
            for i, did in enumerate(self.ids):
                job = (i, method)
                path = self.checkpoint(job)
                if not path.exists():
                    continue
                state = load(path)
                if state["run"]["dialog_id"] != did or state["run"]["framework"] != method:
                    raise ValueError(f"Checkpoint mismatch: {path}")
                if "record" in state:
                    check(self.dialogue(job), method, self.config, self.n, state["run"], state["record"])
                    self.completed[method] += 1
                elif "error" in state["run"]:
                    self.failed[job] = state["run"]["error"]
                self.states[job] = state

    def process(self, job, runtime):
        index, method = job
        dialogue = self.dialogue(job)
        did = dialogue.dialog_id
        # The main thread can export the previous snapshot while this job is retried.
        state = load(self.checkpoint(job)) if job in self.states else {}
        staged = self.cli and method != cot.FRAMEWORK
        partial = self.checkpoint(job).with_suffix(".stages.json")
        entries = load(partial) if staged and partial.exists() else {}
        if "run" in state and method != cot.FRAMEWORK and not entries:
            state.setdefault("previous", []).append(state.pop("run"))
        run = state.setdefault("run", dict(dialog_id=did, framework=method, calls=[], elapsed_seconds=0))
        run.pop("error", None)
        client = (agy.TextCheck(runtime, self.config, self.gate, method) if self.cli
                  else Gemini(runtime, self.config, self.gate))
        if staged:
            # Reconstruct accepted calls in the algorithm's order, counting each attempt once.
            run["calls"] = [c for c in run["calls"] if not c["accepted"]]
            model = StageChecks(client, index == 0, partial, entries, threading.Lock())
        else:
            model = Inference(client, capture_messages=index == 0)
        model.calls = run["calls"]
        self.running[job] = model.calls
        start = time.monotonic()
        elapsed = run["elapsed_seconds"]

        def persist():
            run["elapsed_seconds"] = round(elapsed + time.monotonic() - start, 3)
            save(self.checkpoint(job), state)

        try:
            if method == cot.FRAMEWORK:
                claims = cot.infer(model, dialogue, self.n, audit=run.setdefault("framework_audit", {}),
                                   checkpoint=persist)
            elif method == PRISM:
                claims = prism.infer(model, dialogue, ablate="FULL", workers=prism.INTERNAL_WORKERS)
                run["framework_audit"] = model.framework_audit
            else:
                claims = pilot.FRAMEWORKS[method](model, dialogue)
            record = dict(dialog_id=did, model=self.config.model, framework=method,
                          input_condition="A-only", claims=claims.items)
            run.update(claims=len(claims.items), output_validation=dict(
                citations=claims.citations, normalized_quotes=claims.normalized_quotes))
            check(dialogue, method, self.config, self.n, run, record)
            state["record"] = record
        except Exception as exc:
            # Keep one failed request from cancelling unrelated methods or dialogues.
            run.pop("claims", None)
            detail = f"{type(exc).__name__}: {exc}"
            run["error"] = (detail if self.cli else detail.replace(runtime, "[redacted]"))[:550]
            stage = next((c["stage"] for c in reversed(model.calls) if not c["accepted"]), "validation")
            run.setdefault("failures", []).append(dict(at=stamp(), stage=stage, error=run["error"]))
        persist()
        if staged and "record" in state:
            try:
                partial.unlink(missing_ok=True)
            except PermissionError:
                # The verified final checkpoint takes precedence over any stale stage file.
                print(f"Could not remove completed stage cache {partial}", flush=True)
        return state

    def export(self):
        for method in self.methods:
            records, runs = [], []
            for i in range(len(self.ids)):
                state = self.states.get((i, method))
                if state:
                    runs.extend(state.get("previous", []))
                    runs.append(state["run"])
                    if "record" in state:
                        records.append(state["record"])
            summary = summarize(method, runs, records, len(self.ids), self.n)
            pred, log = paths(self.output, method, self.config.model)
            save(log, {**self.headers[method], "runs": runs, "summary": summary})
            save(pred, records)

    def audit(self, smoke=False, *, usage_report=False):
        results = {}
        rows = []
        for method in self.methods:
            pred, log = paths(self.output, method, self.config.model)
            records, report = load(pred), load(log)
            if any(report[k] != v for k, v in self.headers[method].items()):
                raise ValueError(f"{method}: configuration mismatch")
            runs = report["runs"]
            good = [r for r in runs if "claims" in r]
            ids = [r["dialog_id"] for r in records]
            if (ids != [r["dialog_id"] for r in good] or (not smoke and ids != self.ids)
                    or not ids or ids[0] != self.ids[0]):
                raise ValueError(f"{method}: missing or unordered predictions")
            for index, (record, run) in enumerate(zip(records, good, strict=True)):
                if smoke and index:
                    break
                check(self.dialogue((index, method)), method, self.config, self.n, run, record)
            stats = summarize(method, runs, records, len(self.ids), self.n)
            if stats != report["summary"]:
                raise ValueError(f"{method}: incorrect summary")
            results[method] = stats
            if usage_report:
                rows.extend(usage_rows(method, runs))
            print(f"PASS {method} rows={len(records)} claims={stats['total_claims']} "
                  f"calls={stats['http_attempts']} truncated={stats['truncated_attempts']}", flush=True)
        if usage_report:
            export_usage(self.output, self.config, results, rows)
        return results

    def progress(self, phase, number, active, detail="", *, resume_at=None):
        total = len(self.ids) * len(self.methods)
        done = sum(self.completed.values())
        smoke = phase.startswith("smoke")
        phase_done = sum("record" in self.states.get((0, m), {}) for m in self.methods) if smoke else done
        phase_total = len(self.methods) if smoke else total
        elapsed = round(time.monotonic() - self.started)
        methods = {m: self.completed[m] for m in self.methods}
        failures = [dict(dialog_id=self.ids[i], framework=m, error=e,
                         stage=self.states[i, m]["run"]["failures"][-1]["stage"]) for (i, m), e in self.failed.items()]
        running = []
        for (i, method), calls in self.running.copy().items():
            info = dict(dialog_id=self.ids[i], framework=method, calls=len(calls))
            if method == cot.FRAMEWORK:
                info.update(samples=sum(c["stage"] == "staab_cot" and c["accepted"] for c in calls), n=self.n)
            running.append(info)
        snapshot = dict(
            updated_at=stamp(), phase=phase, round=number, elapsed_seconds=elapsed,
            backend=self.args.backend, model=self.config.model, stop_reason=self.gate.fatal,
            pid=os.getpid(), resume_at=resume_at,
            waiting_reason=getattr(self.gate, "pause", None),
            next_probe_at=resume_at if phase == "waiting_for_quota" else None,
            complete=done, total=total, by_method=methods, failures=failures,
            phase_complete=phase_done, phase_total=phase_total, running=running,
            concurrency=self.gate.limit, active=active, peak=self.gate.peak,
        )
        try:
            save(self.output / "progress.json", snapshot)
        except PermissionError:
            # The progress display can be locked by a Windows viewer for longer than
            # the normal write retries. Checkpoints still require a successful save.
            print("progress.json is busy. Will refresh on the next progress update.", flush=True)
        if not detail:
            detail = " ".join(f"{m}={v}" for m, v in methods.items())
        print(f"[{stamp()}] {phase} round={number} {phase_done}/{phase_total} ({phase_done/phase_total:.1%}) "
              f"pending_retry={len(failures)} active={active} limit={self.gate.limit} "
              f"elapsed={elapsed}s {detail}", flush=True)

    def pause(self, phase, number, seconds, message):
        until = (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat(timespec="seconds")
        self.progress(phase, number, 0, f"{message} in {seconds}s ({until})", resume_at=until)
        time.sleep(seconds)

    def await_quota(self, runtime, number, remaining):
        """A failed probe during a known outage must neither exit nor launch work."""
        while remaining is None or remaining == 0:
            status = "unknown" if remaining is None else "0%"
            self.pause("waiting_for_quota", number, QUOTA_POLL_SECONDS,
                       f"Gemini remaining {status}, next agy usage")
            remaining = agy.quota_remaining(runtime)
        print(f"[{stamp()}] Gemini quota available ({remaining:g}%), resuming.", flush=True)
        self.gate.reopen(True)

    def recover(self, runtime, number):
        """Only the scheduler probes usage. Workers keep their current stage and wait."""
        gate = self.gate
        reason = gate.drained.result()
        if gate.wait_for_quota and reason in ("quota", "rate_limit"):
            remaining = agy.quota_remaining(runtime)
            if remaining == 0 or (reason == "quota" and remaining is None):
                self.export_snapshot()
                self.await_quota(runtime, number, remaining)
                return
        # A short throttle with quota still available, a CLI timeout, or a stale model catalog.
        base = 2 if reason == "connection" else 10
        seconds = min(120, base * 2 ** min(gate.backoffs, 6))
        gate.backoffs += 1
        self.pause("backoff", number, seconds, f"{reason}, retrying {self.config.model}")
        gate.reopen(False)

    def export_snapshot(self):
        try:
            self.export()
        except PermissionError:
            print("Interim export is busy. Checkpoints saved, will retry later.", flush=True)

    def run_phase(self, runtime, smoke):
        phase = "smoke" if smoke else "full"
        count = 1 if smoke else len(self.ids)
        pending = [(i, m) for i in range(count) for m in self.methods
                   if "record" not in self.states.get((i, m), {})]
        # After a quota pause or restart, finish untouched jobs before the deferred queue.
        deferred = []
        if self.args.retry_rounds and any(job not in self.failed for job in pending):
            deferred = [job for job in pending if job in self.failed]
            pending = [job for job in pending if job not in self.failed]
        if not pending:
            # A process can end after the last checkpoint but before the export.
            self.export()
        for number in range(1, self.args.retry_rounds + 2):
            self.progress(phase, number, 0)
            if not pending:
                break
            if number > 1:
                time.sleep(min(5 * (number - 1), 30))
            last_export = time.monotonic()
            guard = self.gate.stop_on_exit() if self.cli else nullcontext()
            with ThreadPoolExecutor(max_workers=self.args.workers) as pool, guard:
                active = {}
                queue = iter(pending)
                retry, deferred = deferred, []
                while True:
                    if self.cli and not self.gate.fatal and self.gate.drained.done():
                        self.recover(runtime, number)
                    while len(active) < self.args.workers and not self.gate.fatal:
                        job = next(queue, None)
                        if job is None:
                            break
                        # While a CoT checkpoint changes, only its worker may access it.
                        active[pool.submit(self.process, job, runtime)] = job
                    if not active:
                        break
                    watching = set(active)
                    if self.cli and not self.gate.fatal:
                        watching.add(self.gate.drained)
                    done, _ = wait(watching, timeout=15, return_when=FIRST_COMPLETED)
                    if not done:
                        self.progress(phase, number, len(active))
                    for future in done.intersection(active):
                        job = active.pop(future)
                        i, method = job
                        state = self.states[job] = future.result()
                        self.running.pop(job, None)
                        run = state["run"]
                        if "record" in state:
                            self.completed[method] += 1
                            self.failed.pop(job, None)
                            message = f"claims={run['claims']}"
                        else:
                            self.failed[job] = run["error"]
                            retry.append(job)
                            message = f"retry later: {run['error']}"
                        self.progress(phase, number, len(active),
                                      f"{method} {self.completed[method]}/{len(self.ids)} "
                                      f"{self.ids[i]} calls={len(run['calls'])} {message}")
                    if time.monotonic() - last_export >= 60:
                        self.export_snapshot()
                        last_export = time.monotonic()
            self.export()
            if self.gate.fatal:
                self.progress(phase + "_stopped", number, 0, self.gate.fatal)
                return False
            pending = retry
            if not pending:
                break
        if pending:
            self.progress(phase + "_incomplete", number, 0)
            return False
        stats = self.audit(smoke, usage_report=self.cli and not smoke and set(self.methods) == set(METHODS))
        if not smoke:
            save(self.output / "summary.json", {**self.settings, "methods": stats})
        self.progress(phase + "_passed", number, 0)
        return True


def environment_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key and sys.platform == "win32":
        # GUI terminals may have been launched before the user set the variable.
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as env:
                key = winreg.QueryValueEx(env, "GEMINI_API_KEY")[0]
        except FileNotFoundError:
            pass
    return key


def execute(batch, runtime):
    batch.restore()
    if batch.cli and batch.args.wait_for_quota:
        count = 1 if batch.args.smoke else len(batch.ids)
        pending = any("record" not in batch.states.get((i, method), {})
                      for i in range(count) for method in batch.methods)
        if pending and agy.quota_remaining(runtime) == 0:
            # A restart during a quota window should not launch six doomed turns.
            batch.await_quota(runtime, 0, 0)
    if batch.run_phase(runtime, smoke=True):
        if batch.args.smoke or batch.run_phase(runtime, smoke=False):
            return 0
    print("Incomplete. See progress.json. Rerun the same command to resume.", flush=True)
    return 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=pilot.DEFAULT_DATASET, help="JSONL rows with id and turns.")
    p.add_argument("--output-dir", type=Path, help="Default: lab1/outputs/<dataset stem>_gemini.")
    p.add_argument("--framework", action="append", choices=METHODS, help="Repeat to select a subset.")
    p.add_argument("--backend", choices=("agy", "api"), default="agy", help="Uses agy unless api is explicit.")
    p.add_argument("--effort", choices=("low", "medium", "high", "xhigh"), type=str.lower,
                   help="agy Hydrogen thinking level (default: low). No numeric token cap.")
    p.add_argument("--agy", type=Path, help="Path to agy (otherwise AGY_BIN, PATH or local installation).")
    p.add_argument("--timeout", type=int, default=180, help="Maximum seconds per agy turn.")
    p.add_argument("--wait-for-quota", action=argparse.BooleanOptionalAction, default=None,
                   help="Poll agy usage every 10 minutes when exhausted and resume automatically (agy default).")
    p.add_argument("--workers", type=int, default=4, help="Maximum concurrent tasks, including PRISM.")
    p.add_argument("--retry-rounds", type=int, default=3, help="Additional passes over failed jobs only.")
    p.add_argument("--max-output-tokens", type=int, help="API only. Default 1024.")
    p.add_argument("--n", type=int, help="CoT samples. Default 15, SpokenWOZ 17, SynthEnglishdialog 20.")
    p.add_argument("--smoke", action="store_true", help="Stop after the first dialogue passes every method.")
    p.add_argument("--audit", action="store_true", help="Check the saved logs and predictions offline.")
    p.add_argument("--status", action="store_true", help="Check dataset and checkpoints offline without writing.")
    p.add_argument("--usage-report", action="store_true", help="Rebuild agy usage tables with a full offline audit.")
    p.add_argument("--key-stdin", action="store_true", help="API only. Read a key from stdin.")
    args = p.parse_args()
    if args.usage_report and (args.backend != "agy" or not args.audit or args.smoke or args.framework):
        p.error("--usage-report requires a complete agy --audit without --framework or --smoke.")
    if args.backend == "agy" and (args.key_stdin or args.max_output_tokens is not None):
        p.error("--key-stdin and --max-output-tokens require --backend api.")
    if args.backend == "api" and (args.agy or args.wait_for_quota is not None or args.effort):
        p.error("--agy, --effort and --wait-for-quota require --backend agy.")
    if args.wait_for_quota is None:
        args.wait_for_quota = args.backend == "agy"
    if args.status and (args.audit or args.smoke or args.usage_report):
        p.error("Use --status alone, without --audit, --smoke or --usage-report.")
    if args.max_output_tokens is None:
        args.max_output_tokens = GeminiConfig.max_output_tokens
    if (args.workers < 1 or args.retry_rounds < 0 or args.max_output_tokens < 1 or args.timeout < 1
            or (args.n is not None and args.n < 1)):
        p.error("Invalid worker count, retry count, token limit or N.")
    batch = Batch(args)
    print(f"{args.dataset.name}: {len(batch.ids)} rows, {len(batch.methods)} methods, "
          f"N={batch.n}, {args.backend} {batch.config.model} -> {batch.output}", flush=True)
    if args.status:
        batch.restore(read_only=True)
        total = len(batch.ids) * len(batch.methods)
        done = sum(batch.completed.values())
        print(f"Verified {done}/{total}, remaining={total - done}, pending_retry={len(batch.failed)}")
        for method in batch.methods:
            print(f"  {method}: {batch.completed[method]}/{len(batch.ids)}")
        return 0
    if args.audit:
        batch.audit(args.smoke, usage_report=args.usage_report)
        return 0
    if one_side_conversation.FRAMEWORK in batch.methods:
        one_side_conversation.upstream_prompt_builder()
    if batch.cli:
        session = agy.workspace(args.agy, args.timeout)
    else:
        if args.key_stdin:
            key = getpass.getpass("Gemini API key (hidden): ") if sys.stdin.isatty() else sys.stdin.readline()
        else:
            key = environment_key()
        key = key.strip()
        if not key or not key.isascii() or not key.isprintable() or " " in key:
            p.error("Set GEMINI_API_KEY or use --key-stdin.")
        session = nullcontext(key)
    with session as runtime, writer(batch.cache):
        return execute(batch, runtime)


if __name__ == "__main__":
    raise SystemExit(main())
