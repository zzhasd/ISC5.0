"""Run PRISM v7 on DailyDialog. Supply --from-core DIR to reuse a V7 inference checkpoint."""

import argparse
import getpass
import http.client
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from build_gpt_reference_libs import write_atomic
from runners import prism_v7
from runners.dashscope import DEFAULT_BASE_URL, ApiError, DashScope, Inference, ModelConfig
from runners.schema3 import Dialogue, validate_claims
from validate_reference_libs import load_dataset


LAB = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = LAB.parent / "data" / "dailydialog100.jsonl"
DEFAULT_OUTPUT = LAB / "outputs" / "prism_v7_100"


class CoreReplay:
    FRAMEWORK = prism_v7.FRAMEWORK
    VERSION = prism_v7.VERSION
    INTERNAL_WORKERS = prism_v7.INTERNAL_WORKERS

    def __init__(self, folder):
        self.core_directory = folder.resolve()
        reports = list(folder.glob("run_*_a-only_prism_v7.json"))
        predictions = list(folder.glob("predictions_*_prism_v7.json"))
        if len(reports) != 1 or len(predictions) != 1:
            raise ValueError("Expected one A-only V7 run and prediction file in the core directory.")
        report = json.loads(reports[0].read_text(encoding="utf-8"))
        if report.get("framework_version") != prism_v7.CORE_VERSION or report["input_condition"] != "A-only":
            raise ValueError("Expected an unextended A-only V7 core.")
        self.config = report["configuration"]
        rows = json.loads(predictions[0].read_text(encoding="utf-8"))
        self.records = {r["dialog_id"]: r for r in rows}
        if len(self.records) != len(rows):
            raise ValueError("The core contains duplicate dialogue IDs.")
        self.attempts = defaultdict(list)
        for trial in report["runs"]:
            self.attempts[trial["dialog_id"]].append(trial)
        _, self.turns = load_dataset(LAB.parent / report["dataset"])

    def infer(self, model, dialogue, *, workers):
        key = dialogue.dialog_id
        if key not in self.records or dialogue.condition != "A-only" or asdict(model.client.config) != self.config:
            raise ValueError("Core replay requires the same dialogue, condition and model configuration.")
        source = self.records[key]
        original = Dialogue.from_turns(key, "A-only", self.turns[key])
        if (original.visible != dialogue.visible or source.get("framework") != self.FRAMEWORK
                or source.get("model") != self.config["model"] or source.get("input_condition") != "A-only"):
            raise ValueError("Core provenance or visible dialogue differs.")
        core = validate_claims({"claims": source["claims"]}, dialogue.visible)
        trials = self.attempts[key]
        completed = [t for t in trials if "claims" in t and "framework_audit" in t]
        if len(completed) != 1:
            raise ValueError("Expected exactly one successful audited core inference for this dialogue.")
        audit = deepcopy(completed[0]["framework_audit"])
        audit["core_attempts"] = [{k: t[k] for k in ("elapsed_seconds", "claims", "error") if k in t} for t in trials]
        result = prism_v7.finish_core(model, dialogue, core, audit, workers=workers)
        # Charge inherited calls once. A failed refinement logs only that
        # attempt, so retrying the refinement cannot double-count the core.
        model.prior_elapsed_seconds = sum(t["elapsed_seconds"] for t in trials)
        model.calls[:0] = [call for t in trials for call in t["calls"]]
        return result


def write_json(path: Path, value: object) -> None:
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    for attempt in range(8):
        try:
            write_atomic(path, content)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 7:
                raise
            time.sleep(min(0.1 * 2 ** attempt, 2))


def infer_record(
    runner, client: DashScope, dialogue: Dialogue, capture_messages: bool, inner_workers: int,
) -> tuple[dict, dict | None]:
    model = Inference(client, capture_messages=capture_messages)
    run = {"dialog_id": dialogue.dialog_id, "framework": runner.FRAMEWORK, "calls": model.calls}
    started = time.perf_counter()
    record = None
    try:
        claims = runner.infer(model, dialogue, workers=inner_workers)
    except ApiError as error:
        run.update(error=str(error), retryable=error.retryable)
    except (OSError, http.client.HTTPException) as error:
        run.update(error=f"DashScope connection failed: {type(error).__name__}.", retryable=True)
    except ValueError as error:
        run.update(error=str(error), retryable=runner is prism_v7)
    else:
        record = {
            "dialog_id": dialogue.dialog_id,
            "model": client.config.model,
            "framework": runner.FRAMEWORK,
            "input_condition": dialogue.condition,
            "claims": claims.items,
        }
        run.update(claims=len(claims.items), output_validation={
            "citations": claims.citations,
            "normalized_quotes": claims.normalized_quotes,
        })
    if hasattr(model, "framework_audit"):
        run["framework_audit"] = model.framework_audit
    run["elapsed_seconds"] = round(time.perf_counter() - started + getattr(model, "prior_elapsed_seconds", 0.0), 3)
    return run, record


def summarize(runs: list[dict], expected: int, predictions: dict[str, dict]) -> dict:
    calls = [call for run in runs for call in run["calls"]]
    generated = [call for call in calls if "json_parsed" in call]
    validated = {
        run["dialog_id"]: run["output_validation"] for run in runs
        if "claims" in run and run["dialog_id"] in predictions
    }
    quotes = sum(item["citations"] for item in validated.values())
    normalized = sum(item["normalized_quotes"] for item in validated.values())
    usage = [call["usage"] for call in calls if "usage" in call]
    return {
        "expected_records": expected,
        "schema3_records": len(validated),
        "total_claims": sum(len(record["claims"]) for record in predictions.values()),
        "generated_responses_json_parsed": sum(call["json_parsed"] for call in generated),
        "generated_responses": len(generated),
        "http_attempts": len(calls),
        "citation_count": quotes,
        "citations_verbatim_before_normalization": quotes - normalized,
        "citations_verbatim_in_schema3": quotes,
        "prompt_tokens": sum(item.get("prompt_tokens", 0) for item in usage),
        "completion_tokens": sum(item.get("completion_tokens", 0) for item in usage),
        "reasoning_tokens": sum((item.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) for item in usage),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dialog-id", action="append", help="Repeat to select specific dialogues in order.")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--workers", type=int, default=3, help="Maximum simultaneous dialogues.")
    parser.add_argument("--inner-workers", type=int, default=prism_v7.INTERNAL_WORKERS)
    parser.add_argument("--dialogue-attempts", type=int, default=1, help="Retry failed dialogues from their original input.")
    parser.add_argument("--input-condition", choices=("A-only", "Null-A"), default="A-only")
    parser.add_argument("--model", default=ModelConfig.model)
    parser.add_argument("--base-url", default=os.environ.get("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--thinking-budget", type=int, default=ModelConfig.thinking_budget)
    parser.add_argument("--max-tokens", type=int, default=ModelConfig.max_tokens)
    parser.add_argument("--key-stdin", action="store_true", help="Read the API key from standard input.")
    parser.add_argument("--resume", action="store_true", help="Resume an incomplete run in its existing output directory.")
    parser.add_argument("--from-core", type=Path, help="Run the final stage on an existing V7 core checkpoint.")
    args = parser.parse_args(argv)
    if min(args.limit, args.workers, args.inner_workers, args.dialogue_attempts, args.thinking_budget, args.max_tokens) < 1:
        parser.error("Dialogue limits, worker counts, attempts and token budgets must be positive.")

    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if args.key_stdin:
        api_key = (getpass.getpass("DashScope API key: ") if sys.stdin.isatty() else sys.stdin.readline()).strip()
    if not api_key:
        parser.error("Set DASHSCOPE_API_KEY or supply the key through --key-stdin.")

    runner = prism_v7
    if args.from_core:
        if args.from_core.resolve() == args.output_dir.resolve():
            parser.error("Choose an output directory separate from the core checkpoint.")
        runner = CoreReplay(args.from_core)
    mode = "from_core" if args.from_core else "full"
    ordered_ids, turns = load_dataset(args.dataset)
    ids = list(dict.fromkeys(args.dialog_id or ordered_ids))[:args.limit]
    if not ids or any(dialog_id not in turns for dialog_id in ids):
        parser.error("Select at least one dialogue ID from the dataset.")
    config = ModelConfig(model=args.model, base_url=args.base_url,
                         thinking_budget=args.thinking_budget, max_tokens=args.max_tokens)
    dataset = args.dataset.resolve()
    config_fields = {
        "configuration": asdict(config),
        "dataset": str(dataset.relative_to(LAB.parent) if dataset.is_relative_to(LAB.parent) else dataset),
        "input_condition": args.input_condition,
        "dialog_ids": ids,
        "frameworks": [runner.FRAMEWORK],
        "framework_version": runner.VERSION,
    }
    dialogues = {dialog_id: Dialogue.from_turns(dialog_id, args.input_condition, turns[dialog_id]) for dialog_id in ids}
    positions = {dialog_id: index for index, dialog_id in enumerate(ids)}
    slug = re.sub(r"[^\w.-]+", "_", config.model)
    condition = args.input_condition.lower()
    report_path = args.output_dir / f"run_{slug}_{condition}_{runner.FRAMEWORK}.json"
    suffix = "" if args.input_condition == "A-only" else f"_{condition}"
    prediction_path = args.output_dir / f"predictions_{slug}_{runner.FRAMEWORK}{suffix}.json"
    predictions = {}
    report = {**config_fields, "inference_mode": mode, "runs": []}

    if args.resume:
        if not report_path.is_file():
            parser.error(f"Resume requires the run log at {report_path}.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if any(report.get(key) != value for key, value in config_fields.items()) or report.get("inference_mode", mode) != mode:
            parser.error("Resume requires the original dataset, dialogue IDs, inference mode and model configuration.")
        if prediction_path.is_file():
            completed = {run["dialog_id"] for run in report["runs"] if "claims" in run}
            for record in json.loads(prediction_path.read_text(encoding="utf-8")):
                dialog_id = record["dialog_id"]
                if (dialog_id not in dialogues or record.get("model") != config.model
                        or record.get("framework") != runner.FRAMEWORK
                        or record.get("input_condition") != args.input_condition):
                    continue
                try:
                    checked = validate_claims({"claims": record.get("claims")}, dialogues[dialog_id].visible)
                except ValueError:
                    continue
                predictions[dialog_id] = record
                if dialog_id not in completed:
                    report["runs"].append({
                        "dialog_id": dialog_id, "framework": runner.FRAMEWORK, "calls": [],
                        "claims": len(checked.items), "recovered_prediction": True,
                        "output_validation": {"citations": checked.citations, "normalized_quotes": checked.normalized_quotes},
                    })
                    completed.add(dialog_id)
    else:
        write_json(prediction_path, [])

    def save_report() -> None:
        report["runs"].sort(key=lambda run: positions[run["dialog_id"]])
        report["summary"] = summarize(report["runs"], len(ids), predictions)
        write_json(report_path, report)

    save_report()
    pending = deque(dialogue for did, dialogue in dialogues.items() if did not in predictions)
    attempts = Counter()
    print(f"{runner.FRAMEWORK} {runner.VERSION} | {mode} | {len(ids)} dialogues | {args.output_dir.resolve()}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        active = {}

        def schedule(client: DashScope) -> None:
            dialogue = pending.popleft()
            did = dialogue.dialog_id
            attempts[did] += 1
            future = pool.submit(infer_record, runner, client, dialogue, did == ids[0] or args.resume, args.inner_workers)
            active[future] = (client, dialogue)

        for _ in range(min(args.workers, len(pending))):
            schedule(DashScope(api_key, config))

        while active:
            completed, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in completed:
                client, dialogue = active.pop(future)
                run, record = future.result()
                did = dialogue.dialog_id
                run["dialogue_attempt"] = attempts[did]
                if record is not None:
                    predictions[did] = record
                    write_json(prediction_path, [predictions[key] for key in ids if key in predictions])
                    status = f"{run['claims']} claims, {len(run['calls'])} calls, {run['elapsed_seconds']}s"
                else:
                    status = f"failed: {run['error']}"
                    if run["retryable"] and attempts[did] < args.dialogue_attempts:
                        pending.append(dialogue)
                        status += " (queued for a fresh attempt)"
                report["runs"].append(run)
                save_report()
                print(f"[{len(predictions)}/{len(ids)}] {did} {runner.FRAMEWORK}: {status}", flush=True)
                if pending:
                    schedule(client)

    print(json.dumps(report["summary"], ensure_ascii=False), flush=True)
    return int(len(predictions) != len(ids))


if __name__ == "__main__":
    raise SystemExit(main())
