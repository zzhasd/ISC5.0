"""Run the three fixed A-only CoT x N baselines serially, resuming by default."""

import argparse
import getpass
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from build_gpt_reference_libs import write_atomic
from runners import staab_cot_N as cot
from runners.dashscope import ApiError, DashScope, DeepSeekConfig, Inference, ModelConfig, _NoRedirect
from runners.schema3 import Dialogue, validate_claims


LAB = Path(__file__).resolve().parents[1]
DATASETS = (
    ("dailydialog100", "dailydialog100_qwen", 15),
    ("SpokenWOZ_LAB", "SpokenWOZ100_qwen", 17),
    ("SynthEnglishdialog", "SynthEnglishdialog_qwen", 20),
)
CONFIG = ModelConfig()
LEVELS = (5, 10, 20)
EXTENDED = (15, 17)


def save(path: Path, data: object) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    for attempt in range(8):
        try:
            write_atomic(path, text)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(0.1 * 2 ** attempt, 2))


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_inputs(path: Path) -> list[Dialogue]:
    dialogues = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                dialogues.append(cot.a_only(row["id"], row["turns"]))
    if not dialogues or len({d.dialog_id for d in dialogues}) != len(dialogues):
        raise ValueError(f"Empty dataset or duplicate ID in {path}")
    return dialogues


def prefix_digest(samples, calls):
    data = json.dumps([samples, calls], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def extend_ten(dialogue: Dialogue, original: dict) -> dict:
    """Import samples and sampling attempts only. Never seed the new union from predictions."""
    did = dialogue.dialog_id
    if original["dialog_id"] != did or original["framework"] != cot.FRAMEWORK:
        raise ValueError(f"{did} source identity mismatch")
    samples = original["framework_audit"]["samples"]
    calls = [c for c in original["calls"] if c["stage"] == "staab_cot"]
    if (len(samples) != 10 or any(c.get("sample") not in range(1, 11) for c in calls)
            or [c["sample"] for c in calls if c["accepted"]] != list(range(1, 11))
            or any(c.get("provider_model") != CONFIG.model for c in calls if c["accepted"])):
        raise ValueError(f"{did} requires ten valid source samples with matching request logs")
    for draft in samples:
        if validate_claims({"claims": draft}, dialogue.visible, require_utility=False).items != draft:
            raise ValueError(f"{did} invalid evidence in source samples")
    return {
        "dialog_id": did, "framework": cot.FRAMEWORK, "calls": calls,
        "framework_audit": {"samples": samples.copy()},
        "elapsed_seconds": round(sum(c["seconds"] for c in calls), 3),
        "reused_samples": 10, "reused_sha256": prefix_digest(samples, calls),
    }


def seed_from_ten(out, cache, config, dialogues):
    """Archive original N=10 files off the evaluation path. Keep supplemental progress."""
    if config["n"] not in EXTENDED:
        return
    archive = out / ".checkpoints" / "source_n10"
    report = archive / "report.json"
    if not report.is_file():
        previous = out / f"run_{CONFIG.model}_a-only.json"
        if not previous.exists() or load(previous).get("n") != 10:
            return
        for filename, dest in ((f"predictions_{CONFIG.model}_{cot.FRAMEWORK}_a-only.json", "predictions.json"),
                               ("console.log", "console.log"), ("inference_summary.md", "inference_summary.md"),
                               (previous.name, "report.json")):
            path = out / filename
            if path.is_file():
                write_atomic(archive / dest, path.read_text(encoding="utf-8"))
    source = load(report)
    if source["n"] != 10 or any(source[k] != config[k] for k in (
            "configuration", "input_condition", "frameworks", "input_sha256", "dialog_ids", "dataset")):
        raise ValueError("The N=10 source must match the model, A-only input and IDs.")
    for i, (dialogue, original) in enumerate(zip(dialogues, source["runs"], strict=True)):
        path = cache / f"{i:04d}.json"
        prefix = extend_ten(dialogue, original)
        if not path.exists():
            save(path, prefix)
        elif load(path).get("reused_sha256") != prefix["reused_sha256"]:
            raise ValueError(f"Reused sample provenance changed for {dialogue.dialog_id}")


class AdaptiveLimit:
    """Cap actual simultaneous requests, including retries. Drain in-flight work on a drop."""

    def __init__(self, log):
        self.lock = threading.Condition()
        self.active = self.streak = 0
        self.limit = LEVELS[-1]
        self.log = log
        self.stopped = False
        self.pause_until = 0.0

    def enter(self):
        with self.lock:
            while not self.stopped:
                pause = self.pause_until - time.monotonic()
                if self.active < self.limit and pause <= 0:
                    self.active += 1
                    return
                self.lock.wait(timeout=pause if pause > 0 else None)
            raise ApiError("Dataset stopped.", retryable=False)

    def leave(self, failure: ApiError | None):
        with self.lock:
            self.active -= 1
            old = self.limit
            if failure is not None:
                self.streak = 0
                if failure.retryable:
                    self.limit = max(LEVELS[0], old // 2)
                    if old == LEVELS[0]:
                        self.pause_until = time.monotonic() + 15
                elif "data_inspection_failed" not in str(failure):
                    # An individual rejected response does not invalidate other dialogues.
                    self.stopped = True
            elif self.active < self.limit:
                self.streak += 1
                if self.streak >= 2 * self.limit:
                    self.limit = min(LEVELS[-1], old * 2)
                    self.streak = 0
            if old != self.limit:
                cause = (failure.kind or "API failure") if failure else "recovered"
                self.log(f"concurrency {old} -> {self.limit} ({cause})")
            self.lock.notify_all()


class StreamRequest(urllib.request.BaseHandler):
    """Ask for SSE with usage before urllib adds Content-Length. DashScope reads the stream."""

    handler_order = 400

    def https_request(self, request):
        body = json.loads(request.data)
        body.update(stream=True, stream_options={"include_usage": True})
        request.data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        return request


class Client(DashScope):
    def __init__(self, key: str, gate: AdaptiveLimit):
        super().__init__(key, CONFIG)
        # Direct HTTPS to the selected provider for this client only.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect(), StreamRequest())
        self.gate = gate

    def complete(self, messages, stage, schema):
        self.gate.enter()
        failure = None
        try:
            return super().complete(messages, stage, schema)
        except ApiError as error:
            failure = error
            raise
        finally:
            self.gate.leave(failure)


def process(dialogue, n, path, key, gate, log):
    run = load(path) if path.exists() else {
        "dialog_id": dialogue.dialog_id, "framework": cot.FRAMEWORK, "calls": [],
        "framework_audit": {}, "elapsed_seconds": 0,
    }
    if run["dialog_id"] != dialogue.dialog_id:
        raise ValueError("Checkpoint ID mismatch")
    model = Inference(Client(key, gate))
    # Inference registers its call before entering the gate. A cancelled wait
    # never reached the provider, so do not bill it or count it as an HTTP attempt.
    cancelled = [c for c in run["calls"] if c.get("error") == "Dataset stopped."]
    if cancelled:
        run.setdefault("cancelled_before_send", []).extend(cancelled)
        run["calls"] = [c for c in run["calls"] if c.get("error") != "Dataset stopped."]
    model.calls = run["calls"]
    elapsed = run["elapsed_seconds"]
    start = time.monotonic()

    def checkpoint():
        run["elapsed_seconds"] = round(elapsed + time.monotonic() - start, 3)
        save(path, run)

    retry = 0
    while True:
        start_call = len(model.calls)
        try:
            result = cot.infer(model, dialogue, n, audit=run["framework_audit"], checkpoint=checkpoint)
        except (ApiError, ValueError) as exc:
            run["error"] = str(exc)
            checkpoint()
            if any(c["accepted"] for c in model.calls[start_call:]):
                retry = 0
            retry += 1
            if retry >= 8 or (isinstance(exc, ApiError) and not exc.retryable):
                raise
            log(f"{dialogue.dialog_id} resuming interrupted stage: {exc}")
            time.sleep(min(2 ** retry, 60))
        else:
            run.pop("error", None)
            run["claims"] = len(result.items)
            run["output_validation"] = dict(citations=result.citations, normalized_quotes=result.normalized_quotes)
            checkpoint()
            return run


def usage(calls):
    rows = [c.get("usage") or {} for c in calls]
    prompt = sum(r.get("prompt_tokens", 0) for r in rows)
    completion = sum(r.get("completion_tokens", 0) for r in rows)
    reasoning = [(r.get("completion_tokens_details") or {}).get("reasoning_tokens") for r in rows]
    return {
        "http_attempts": len(rows),
        "calls_missing_usage": sum("prompt_tokens" not in r or "completion_tokens" not in r for r in rows),
        "prompt_tokens": prompt, "completion_tokens": completion,
        "reasoning_tokens": sum(t for t in reasoning if t is not None),
        "calls_missing_reasoning": reasoning.count(None),
        "total_tokens": prompt + completion,
        "cached_tokens": sum((r.get("prompt_tokens_details") or {}).get("cached_tokens", 0) for r in rows),
    }


def budget_parts(calls, n):
    """Disjoint budget terms, including failed/retried attempts of these stages."""
    by_part = {key: [] for key in ("samples_1_10", f"samples_11_{n}", "merge", "verify", "utility")}
    for call in calls:
        key = call["stage"]
        if key == "staab_cot":
            if call.get("sample") not in range(1, n + 1):
                raise ValueError("Missing or invalid sample number")
            key = "samples_1_10" if call["sample"] <= 10 else f"samples_11_{n}"
        if key not in by_part:
            raise ValueError(f"Unexpected stage {key}")
        by_part[key].append(call)
    return {key: usage(part) for key, part in by_part.items()}


def estimated_cny(tokens):
    """Beijing list price per million tokens. Reasoning is part of completion."""
    cached = tokens["cached_tokens"]
    return (8 * (tokens["prompt_tokens"] - cached) + cached + 27 * tokens["completion_tokens"]) / 10_000_000


def check_record(dialogue, run, prediction, n, *, model=None):
    """Rebuild the two evidence unions and check the saved subset without a model call."""
    model = model or CONFIG.model
    did = dialogue.dialog_id
    audit = run["framework_audit"]
    drafts = audit["samples"]
    accepted = [c for c in run["calls"] if c["accepted"]]
    if run.get("reused_samples"):
        prefix = [c for c in run["calls"] if c["stage"] == "staab_cot" and c["sample"] <= 10]
        if (n not in EXTENDED or run["reused_samples"] != 10 or
                prefix_digest(drafts[:10], prefix) != run["reused_sha256"]):
            raise ValueError(f"{did} first ten samples or call metadata changed")
    if (len(drafts) != n or [c["sample"] for c in accepted if c["stage"] == "staab_cot"] != list(range(1, n + 1))
            or any(c.get("provider_model") != model for c in accepted)):
        raise ValueError(f"{did} invalid sample count, order or model")
    for items in drafts:
        if validate_claims({"claims": items}, dialogue.visible, require_utility=False).items != items:
            raise ValueError(f"{did} non-verbatim draft evidence")
    candidates = cot.exact_union(drafts)
    groups = cot.validate_partition({"groups": audit["groups"]}, candidates)
    merged = cot.representatives(candidates, groups)
    if candidates != audit["candidates"] or merged != audit["merged"]:
        raise ValueError(f"{did} evidence union mismatch")
    items = [dict(v, utility=u) for v, u in zip(audit["verified"], audit["utility"], strict=True)]
    expected = dict(dialog_id=did, model=model, framework=cot.FRAMEWORK,
                    input_condition="A-only", claims=items)
    if (prediction != expected or run["dialog_id"] != did or run["claims"] != len(items)
            or validate_claims({"claims": items}, dialogue.visible).items != items):
        raise ValueError(f"{did} invalid prediction")
    stages = ["staab_cot"] * n
    if len(candidates) >= 2:
        stages.append("merge")
    for stage, count in (("verify", len(merged)), ("utility", len(items))):
        offsets = list(range(0, count, audit.get(f"{stage}_batch_size", count or 1)))
        if offsets != [c.get("claim_offset", 0) for c in accepted if c["stage"] == stage]:
            raise ValueError(f"{did} missing, duplicated or reordered {stage} batch")
        stages.extend([stage] * len(offsets))
    if [c["stage"] for c in accepted] != stages:
        raise ValueError(f"{did} incomplete or duplicate processing stage")
    origins = {c["claim"]: set() for c in candidates}
    for index, draft in enumerate(drafts):
        for c in draft:
            origins[c["claim"]].add(index)
    sources = {rep["claim"]: set().union(*(origins[candidates[i-1]["claim"]] for i in group))
               for rep, group in zip(merged, groups, strict=True)}
    kept = [sources[item["claim"]] for item in items]
    if len(set(item["claim"] for item in items)) != len(items):
        raise ValueError(f"{did} duplicate final claim")
    return Counter(
        multiple_sets=len({frozenset(c["claim"] for c in draft) for draft in drafts}) > 1,
        later_only=sum(0 not in source for source in kept),
        after_ten=sum(min(source) >= 10 for source in kept),
        singleton=sum(len(source) == 1 for source in kept),
        sampled_claims=sum(map(len, drafts)), unique_wordings=len(candidates),
        merged_claims=len(merged), verified_claims=len(items),
        citations=sum(len(c["evidence"]) for c in items),
    )


def audit_dataset(dataset, folder, n):
    out = LAB / "outputs" / folder / cot.FRAMEWORK
    dialogues = load_inputs(LAB.parent / "data" / f"{dataset}.jsonl")
    report = load(out / f"run_{CONFIG.model}_a-only.json")
    predictions = load(out / f"predictions_{CONFIG.model}_{cot.FRAMEWORK}_a-only.json")
    if (report["configuration"] != asdict(CONFIG) or report["n"] != n or
            report["dialog_ids"] != [d.dialog_id for d in dialogues] or
            report["input_sha256"] != hashlib.sha256(json.dumps([d.transcript for d in dialogues]).encode()).hexdigest()):
        raise ValueError(f"{dataset} input or configuration mismatch")
    stats = Counter()
    for dialogue, run, prediction in zip(dialogues, report["runs"], predictions, strict=True):
        stats.update(check_record(dialogue, run, prediction, n))
    summary = report["summary"]
    calls = [c for run in report["runs"] for c in run["calls"]]
    totals = usage(calls)
    for key in ("sampled_claims", "unique_wordings", "merged_claims", "verified_claims"):
        if stats[key] != summary[key]:
            raise ValueError(f"{dataset} count mismatch for {key}")
    if any(summary[k] != v for k, v in totals.items()) or summary["citation_count"] != stats["citations"]:
        raise ValueError(f"{dataset} usage or citation mismatch")
    if n in EXTENDED:
        parts = budget_parts(calls, n)
        if (summary["budget_parts"] != parts or
                any(sum(row[k] for row in parts.values()) != v for k, v in totals.items())):
            raise ValueError(f"{dataset} inconsistent five-part budget")
    deepseek = isinstance(CONFIG, DeepSeekConfig)
    lines = [
        f"# {dataset} · Single-Agent-CoT × {n} + Merge + Verify", "",
        f"共 {len(dialogues)} 段对话，{len(dialogues) * n} 次有效抽取。"
        f"最终保留 {stats['verified_claims']} 条命题，含 {stats['citations']} 处 A 侧逐字引文，"
        f"{summary['empty_predictions']} 段为空预测。输入顺序、采样编号、证据并集、模型、核验子集和 Schema 3 均已校验。", "",
        "## 命题变化", "",
        "| 抽取总条数 | 原文精确去重后 | 语义归组后 | A 侧核验后 |",
        "| ---: | ---: | ---: | ---: |",
        f"| {stats['sampled_claims']} | {stats['unique_wordings']} | {stats['merged_claims']} | {stats['verified_claims']} |", "",
        f"温度为 0，{stats['multiple_sets']} 段出现了不同的断言文本集合。按语义组回溯，"
        f"最终命题中有 {stats['later_only']} 条在首次抽取中没有出现，"
        f"有 {stats['singleton']} 条仅在一次抽取中出现。这两项可重叠，均未使用 B 侧真值。", "",
        "## 调用与用量", "",
        "| 阶段 | 请求 | 缺用量 | 输入 | 缓存命中 | 输出 | 其中推理 | 总 Token |" + ("" if deepseek else " 估算费用（元） |"),
        "| --- |" + " ---: |" * (7 if deepseek else 8),
    ]
    if n in EXTENDED:
        sections = [("samples_1_10", "第 1–10 次抽取"), (f"samples_11_{n}", f"第 11–{n} 次抽取")]
    else:
        sections = [("staab_cot", "CoT 抽取")]
        parts = summary["by_stage"]
    sections.extend([("merge", "语义合并"), ("verify", "证据核验"), ("utility", "效用标注"), (None, "合计")])
    for stage, label in sections:
        u = totals if stage is None else parts[stage]
        lines.append(f"| {label} | {u['http_attempts']} | {u['calls_missing_usage']} | {u['prompt_tokens']} | "
                     f"{u['cached_tokens']} | {u['completion_tokens']} | {u['reasoning_tokens']} | "
                     f"{u['total_tokens']} |" + ("" if deepseek else f" {estimated_cny(u):.5f} |"))
    if n in EXTENDED and summary["reused_samples"]:
        lines.extend(["", f"复用并逐段核对 {summary['reused_samples']} 次原始抽取。"
                      f"仅计入前十次抽取、后 {n - 10} 次抽取和本轮合并、核验、效用标注，排除旧版后三个阶段。"
                      f"最终有 {stats['after_ten']} 个语义组只在第 11–{n} 次抽取中出现。"])
    lines.extend(["", f"{CONFIG.model} 各阶段均计入重试。仅汇总接口返回的用量，"
                  "推理已含在输出中，缓存命中已含在输入中。", ""] if deepseek else [
        "", "所有阶段均计入重试。推理已含在输出中，缓存命中已含在输入中。精确去重在本地完成。"
        "按[百炼北京公开单价](https://help.aliyun.com/zh/model-studio/qwen3-8-flash)估算，"
        "每百万 Token 的普通输入、缓存命中输入和输出分别为 0.8、0.1 和 2.7 元。"
        "仅汇总接口已返回的用量，未计入缺失用量、折扣或抵扣。实际费用以账单为准。"
        "本实验固定抽取次数，未强制与其他算法等 Token。", "",
    ])
    write_atomic(out / "inference_summary.md", "\n".join(lines))
    print(dataset, dict(stats), totals, CONFIG.model if deepseek else f"estimated CNY {estimated_cny(totals):.5f}")


def export(out, config, dialogues, completed):
    runs = []
    predictions = []
    for dialogue in dialogues:
        if dialogue.dialog_id not in completed:
            continue
        run = completed[dialogue.dialog_id]
        audit = run["framework_audit"]
        if len(audit["samples"]) != config["n"]:
            raise ValueError("Incomplete sampling")
        items = [dict(item, utility=u) for item, u in zip(audit["verified"], audit["utility"], strict=True)]
        checked = validate_claims({"claims": items}, dialogue.visible)
        predictions.append(dict(dialog_id=dialogue.dialog_id, model=CONFIG.model, framework=cot.FRAMEWORK,
                                input_condition="A-only", claims=checked.items))
        runs.append(run)
    calls = [call for run in runs for call in run["calls"]]
    audits = [run["framework_audit"] for run in runs]
    citations = sum(r["output_validation"]["citations"] for r in runs)
    normalized = sum(r["output_validation"]["normalized_quotes"] for r in runs)
    summary = {
        "expected_records": len(dialogues), "schema3_records": len(runs),
        "samples": sum(len(a["samples"]) for a in audits),
        "sampled_claims": sum(len(draft) for a in audits for draft in a["samples"]),
        "unique_wordings": sum(len(a["candidates"]) for a in audits),
        "merged_claims": sum(len(a["groups"]) for a in audits),
        "verified_claims": sum(r["claims"] for r in runs),
        "empty_predictions": sum(not r["claims"] for r in runs),
        "citation_count": citations, "citations_verbatim_before_normalization": citations - normalized,
        "citations_verbatim_in_schema3": citations,
        "generated_responses": sum("json_parsed" in c for c in calls),
        "generated_responses_json_parsed": sum(c.get("json_parsed", False) for c in calls),
        **usage(calls),
        "by_stage": {stage: usage([c for c in calls if c["stage"] == stage])
                     for stage in ("staab_cot", "merge", "verify", "utility")},
    }
    if config["n"] in EXTENDED:
        summary["reused_samples"] = sum(r.get("reused_samples", 0) for r in runs)
        summary["budget_parts"] = budget_parts(calls, config["n"])
    summary["mean_reported_tokens"] = summary["total_tokens"] / len(runs) if runs else None
    if not isinstance(CONFIG, DeepSeekConfig):
        summary["estimated_cny"] = estimated_cny(summary)
    if len(completed) < len(dialogues) and (out / ".checkpoints" / "source_n10" / "report.json").is_file():
        save(out / ".checkpoints" / f"n{config['n']}" / "progress.json", summary)
    else:
        save(out / f"predictions_{CONFIG.model}_{cot.FRAMEWORK}_a-only.json", predictions)
        save(out / f"run_{CONFIG.model}_a-only.json", {**config, "runs": runs, "summary": summary})
    return summary


def run_dataset(dataset, folder, n, key, limit=None):
    path = LAB.parent / "data" / f"{dataset}.jsonl"
    dialogues = load_inputs(path)
    out = LAB / "outputs" / folder / cot.FRAMEWORK
    cache = out / ".checkpoints" / f"n{n}"
    config = {
        "configuration": asdict(CONFIG), "dataset": path.relative_to(LAB.parent).as_posix(),
        "input_condition": "A-only", "dialog_ids": [d.dialog_id for d in dialogues],
        "frameworks": [cot.FRAMEWORK], "n": n,
        "input_sha256": hashlib.sha256(json.dumps([d.transcript for d in dialogues]).encode()).hexdigest(),
        "algorithm_sha256": hashlib.sha256(Path(cot.__file__).read_bytes()).hexdigest(),
    }
    manifest = cache / "config.json"
    if manifest.exists():
        if load(manifest) != config:
            raise ValueError(f"Checkpoint configuration mismatch in {out}")
    else:
        previous = out / f"run_{CONFIG.model}_a-only.json"
        extending = n in EXTENDED and previous.exists() and load(previous).get("n") == 10
        if out.exists() and any(out.glob("*.json")) and not extending:
            raise ValueError(f"Refusing to replace unrelated results in {out}")
        save(manifest, config)
    seed_from_ten(out, cache, config, dialogues)

    log_lock = threading.Lock()

    def log(message):
        with log_lock:
            line = f"{datetime.now().astimezone().isoformat(timespec='seconds')} {dataset} {message}"
            with (out / "console.log").open("a", encoding="utf-8") as f:
                print(line, file=f)
            print(line, flush=True)

    gate = AdaptiveLimit(log)
    completed = {}
    pending = []
    for index, dialogue in enumerate(dialogues):
        file = cache / f"{index:04d}.json"
        run = load(file) if file.exists() else {}
        if "claims" in run and run["dialog_id"] == dialogue.dialog_id:
            completed[dialogue.dialog_id] = run
        elif limit is None or index < limit:
            pending.append((dialogue, file))
    log(f"N={n}, complete={len(completed)}, pending={len(pending)}, concurrency={gate.limit}, direct HTTPS")
    last_export = time.monotonic()
    failures = []
    with ThreadPoolExecutor(max_workers=gate.limit) as pool:
        tasks = {pool.submit(process, d, n, file, key, gate, log): d.dialog_id for d, file in pending}
        for task in as_completed(tasks):
            did = tasks[task]
            try:
                run = task.result()
            except (ApiError, ValueError) as exc:
                log(f"{did} failed: {exc}")
                failures.append(did)
                if gate.stopped:
                    for future in tasks:
                        future.cancel()
                    break
                continue
            completed[did] = run
            log(f"{len(completed)}/{len(dialogues)} {did} claims={run['claims']} calls={len(run['calls'])}")
            if time.monotonic() - last_export >= 45:
                export(out, config, dialogues, completed)
                last_export = time.monotonic()
    summary = export(out, config, dialogues, completed)
    log(f"saved {len(completed)} records, {summary['verified_claims']} claims, {summary['total_tokens']} reported tokens")
    if failures:
        raise RuntimeError(f"{dataset} incomplete. Resume from checkpoints. Failed IDs: {failures}")


def main():
    global CONFIG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deepseek", action="store_true",
                        help="Use TJUSAI DeepSeek-V4.1-Flash-1214 and *_deepseek outputs.")
    parser.add_argument("--key-stdin", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Only the first DailyDialog record, reusable on resume.")
    mode.add_argument("--audit", nargs="?", const="all", choices=["all", *(s[0] for s in DATASETS)],
                      help="Validate finished results and write cost summaries offline.")
    mode.add_argument("--dataset", action="append", choices=[s[0] for s in DATASETS],
                      help="Run only the specified dataset(s), serially in argument order.")
    args = parser.parse_args()
    CONFIG = DeepSeekConfig(model="DeepSeek-V4.1-Flash-1214") if args.deepseek else ModelConfig()
    datasets = DATASETS
    if args.deepseek:
        datasets = [(name, folder.removesuffix("_qwen") + "_deepseek", n) for name, folder, n in DATASETS]
    if args.audit:
        for spec in datasets:
            if args.audit in ("all", spec[0]):
                audit_dataset(*spec)
        return
    key = os.environ.get(CONFIG.key_env, "")
    if args.key_stdin:
        key = getpass.getpass(f"{CONFIG.provider} API key: ") if sys.stdin.isatty() else sys.stdin.readline()
    if not key.strip():
        parser.error(f"Set {CONFIG.key_env} or use --key-stdin")
    specs = {spec[0]: spec for spec in datasets}
    for name in dict.fromkeys(args.dataset or specs):
        spec = specs[name]
        run_dataset(*spec, key.strip(), limit=1 if args.smoke else None)
        if args.smoke:
            break
        audit_dataset(*spec)


if __name__ == "__main__":
    main()
