"""Dataset, stage checkpoints, Schema 3 checks and exports for A-only inference."""

import hashlib
import json
import os
import runpy
import threading
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import run_inference_pilot as pilot
import run_staab_cot_N as cot_run
from run_prism_v8_ablation import stamp
from runners import one_side_conversation, staab_cot_N as cot
from runners.dashscope import Inference
from runners.schema3 import Dialogue, validate_claims
from validate_reference_libs import load_dataset


# Use the same package-qualified loader as the v8.1 script with a dotted filename.
prism = runpy.run_path(str(Path(__file__).with_name("run_prism_v8.1_ablation.py")))["prism"]
PRISM = "prism_v8.1"
METHODS = ("autoprofiler_unilateral", "direct_thinking", one_side_conversation.FRAMEWORK,
           PRISM, "single_agent_cot", cot.FRAMEWORK, "single_agent_direct")
SAMPLE_COUNTS = {"spokenwoz": 17, "synthenglishdialog": 20, "dailydialog": 15}
PRISM_MODES = {PRISM: "FULL", **{f"{PRISM}_wo_{m.lower()}": m for m in prism.ABLATIONS}}
save, load = pilot.write_json, cot_run.load


def paths(output, method, model):
    folder = output / method
    if method in PRISM_MODES:
        folder = output / PRISM / ("full" if method == PRISM else method.removeprefix(PRISM + "_"))
    suffix = method in pilot.A_ONLY_WITHOUT_SUFFIX or method in PRISM_MODES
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


class StageChecks(Inference):
    """Resume a partially completed dialogue, including independent PRISM branches.

    Each stage name occurs once per dialogue. CoT x N uses its own sample-indexed
    checkpoint instead, since it deliberately repeats the same task.
    """

    recover_invalid = False

    def __init__(self, client, capture_messages, path, entries, lock):
        super().__init__(client, capture_messages=capture_messages)
        self.path, self.entries, self.lock = path, entries, lock

    def fork(self):
        return type(self)(self.client.fork(), self.capture_messages, self.path, self.entries, self.lock)

    def ask(self, stage, system, user, schema, validate, **options):
        signature = hashlib.sha256(json.dumps([stage, system, user, schema, options]).encode()).hexdigest()
        saved = self.entries.get(stage)
        if saved:
            try:
                call = saved["call"]
                if (saved["signature"] != signature or call["stage"] != stage or not call["accepted"]
                        or call["provider_model"] != self.client.config.model or call["finish_reason"] != "stop"):
                    raise ValueError(f"{stage}: checkpoint mismatch")
                text = saved["answer"]
                result = validate(text.strip() if schema is None else json.loads(text))
            except (KeyError, TypeError, AttributeError, ValueError):
                if not self.recover_invalid:
                    raise
            else:
                self.calls.append(dict(call, resumed=True))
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


def check(dialogue, method, config, n, run, record, check_calls):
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
    if not accepted or any(c["provider_model"] != config.model or c["finish_reason"] != "stop" for c in accepted):
        raise ValueError(f"{method} {did}: missing calls or model configuration mismatch")
    check_calls(accepted)
    if method == cot.FRAMEWORK:
        cot_run.check_record(dialogue, run, record, n, model=config.model)
    elif method in PRISM_MODES:
        audit = run["framework_audit"]
        if (audit["version"] != prism.VERSION or audit["final_count"] != len(validated.items)
                or any(audit[k] != v for k, v in prism.mode_settings(PRISM_MODES[method]).items())):
            raise ValueError(f"{did}: expected {method}")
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


class InferenceBatch:
    """One independently recoverable state per (dataset index, method)."""

    stage_class = StageChecks

    def __init__(self, args, config, methods, output, *, staged=True, extra_settings=None):
        self.args = args
        self.config = config
        self.staged = staged
        self.output = output
        self.cache = self.output / ".checkpoints"
        dataset = args.dataset.resolve()
        name = dataset.stem
        self.n = args.n or next((v for k, v in SAMPLE_COUNTS.items() if name.lower().startswith(k)), 15)
        self.methods = list(dict.fromkeys(args.framework or methods))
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
        self.settings.update(extra_settings or {})
        self.headers = {}
        for method in self.methods:
            header = {**self.settings, "frameworks": [method]}
            if method in PRISM_MODES:
                header.update(**prism.mode_settings(PRISM_MODES[method]), inner_workers=prism.INTERNAL_WORKERS,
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

    def client(self, runtime, method):
        raise NotImplementedError

    def check_calls(self, accepted):
        raise NotImplementedError

    def error_detail(self, exc, runtime):
        return f"{type(exc).__name__}: {exc}"

    def dialogue(self, job):
        index, method = job
        source = self.masked if method == one_side_conversation.FRAMEWORK else self.dialogues
        return source[self.ids[index]]

    def checkpoint(self, job):
        index, method = job
        return self.cache / method / f"{index:05d}.json"

    def read_checkpoint(self, job):
        path = self.checkpoint(job)
        state = load(path)
        dialogue = self.dialogue(job)
        run = state["run"]
        if (run["dialog_id"] != dialogue.dialog_id or run["framework"] != job[1]
                or not isinstance(run["calls"], list) or not isinstance(run["elapsed_seconds"], (int, float))):
            raise ValueError(f"Checkpoint mismatch: {path}")
        if "record" in state:
            check(dialogue, job[1], self.config, self.n, run, state["record"], self.check_calls)
        return state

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
                if (any(p.exists() for p in paths(self.output, method, self.config.model))
                        or any(manifest.parent.glob("*.json"))):
                    raise ValueError(f"{method}: missing checkpoint manifest. Use --output-dir.")
                if not read_only:
                    save(manifest, self.headers[method])
            for i, did in enumerate(self.ids):
                job = (i, method)
                path = self.checkpoint(job)
                if not path.exists():
                    continue
                try:
                    state = self.read_checkpoint(job)
                except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
                    if not self.stage_class.recover_invalid:
                        raise
                    print(f"{method} {did}: invalid row checkpoint ({type(exc).__name__}), will recompute.", flush=True)
                    continue
                if "record" in state:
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
        staged = self.staged and method != cot.FRAMEWORK
        partial = self.checkpoint(job).with_suffix(".stages.json")
        try:
            entries = load(partial) if staged and partial.exists() else {}
            if not isinstance(entries, dict):
                raise ValueError(f"Invalid partial checkpoint: {partial}")
        except ValueError:
            if not self.stage_class.recover_invalid:
                raise
            entries = {}
        if "run" in state and method != cot.FRAMEWORK and not entries:
            state.setdefault("previous", []).append(state.pop("run"))
        run = state.setdefault("run", dict(dialog_id=did, framework=method, calls=[], elapsed_seconds=0))
        run.pop("error", None)
        client = self.client(runtime, method)
        if staged:
            # Reconstruct accepted calls in the algorithm's order, counting each attempt once.
            run["calls"] = [c for c in run["calls"] if not c["accepted"]]
            model = self.stage_class(client, index == 0, partial, entries, threading.Lock())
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
            elif method in PRISM_MODES:
                claims = prism.infer(model, dialogue, ablate=PRISM_MODES[method], workers=prism.INTERNAL_WORKERS)
                run["framework_audit"] = model.framework_audit
            else:
                claims = pilot.FRAMEWORKS[method](model, dialogue)
            record = dict(dialog_id=did, model=self.config.model, framework=method,
                          input_condition="A-only", claims=claims.items)
            run.update(claims=len(claims.items), output_validation=dict(
                citations=claims.citations, normalized_quotes=claims.normalized_quotes))
            check(dialogue, method, self.config, self.n, run, record, self.check_calls)
            state["record"] = record
        except Exception as exc:
            # Keep one failed request from cancelling unrelated methods or dialogues.
            run.pop("claims", None)
            run["error"] = self.error_detail(exc, runtime)[:550]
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

    def export(self, methods=None):
        for method in self.methods if methods is None else methods:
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

    def audit_method(self, method, smoke=False):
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
            check(self.dialogue((index, method)), method, self.config, self.n, run, record, self.check_calls)
        stats = summarize(method, runs, records, len(self.ids), self.n)
        if stats != report["summary"]:
            raise ValueError(f"{method}: incorrect summary")
        return stats, runs
