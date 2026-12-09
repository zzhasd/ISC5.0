"""Standalone inference script for PRISM v6 against DailyDialog."""

import argparse
import json
import os
import re
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path

from build_gpt_reference_libs import write_atomic
from runners import prism_v6
from runners.dashscope import DEFAULT_BASE_URL, ApiError, DashScope, Inference, ModelConfig
from runners.schema3 import Dialogue, validate_claims
from validate_reference_libs import load_dataset


LAB = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = LAB.parent / "data" / "dailydialog100.jsonl"
DEFAULT_OUTPUT_DIR = LAB / "outputs" / "prism_v6_100"
FRAMEWORK = prism_v6.FRAMEWORK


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
    client: DashScope,
    dialogue: Dialogue,
    capture_messages: bool,
    inner_workers: int,
) -> tuple[dict, dict | None]:
    model = Inference(client, capture_messages=capture_messages)
    run: dict = {"dialog_id": dialogue.dialog_id, "framework": FRAMEWORK, "calls": model.calls}
    start = time.perf_counter()
    record = None
    try:
        claims = prism_v6.infer(model, dialogue, workers=inner_workers)
    except (ApiError, ValueError) as error:
        run["error"] = str(error)
    else:
        record = {
            "dialog_id": dialogue.dialog_id,
            "model": client.config.model,
            "framework": FRAMEWORK,
            "input_condition": dialogue.condition,
            "claims": claims.items,
        }
        run["claims"] = len(claims.items)
        run["output_validation"] = {
            "citations": claims.citations,
            "normalized_quotes": claims.normalized_quotes,
        }
    if hasattr(model, "framework_audit"):
        run["framework_audit"] = model.framework_audit
    run["elapsed_seconds"] = round(time.perf_counter() - start, 3)
    return run, record


def summarize(runs: list[dict], expected_records: int, predictions: dict[str, dict]) -> dict:
    calls = [call for run in runs for call in run["calls"]]
    generated = [call for call in calls if "json_parsed" in call]
    validated_outputs = {}
    for run in runs:
        dialog_id = run["dialog_id"]
        if "claims" in run and dialog_id in predictions:
            validated_outputs[dialog_id] = run.get("output_validation", {})
    quotes = sum(result.get("citations", 0) for result in validated_outputs.values())
    normalized = sum(result.get("normalized_quotes", 0) for result in validated_outputs.values())
    usage = [call["usage"] for call in calls if "usage" in call]
    total_claims = sum(len(record["claims"]) for record in predictions.values())
    return {
        "expected_records": expected_records,
        "schema3_records": len(validated_outputs),
        "total_claims": total_claims,
        "generated_responses_json_parsed": sum(call["json_parsed"] for call in generated),
        "generated_responses": len(generated),
        "http_attempts": len(calls),
        "citation_count": quotes,
        "citations_verbatim_before_normalization": quotes - normalized,
        "citations_verbatim_in_schema3": quotes,
        "prompt_tokens": sum(item.get("prompt_tokens", 0) for item in usage),
        "completion_tokens": sum(item.get("completion_tokens", 0) for item in usage),
        "reasoning_tokens": sum(
            (item.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) for item in usage
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dialog-id", action="append", help="Repeat to select specific dialogues in order.")
    parser.add_argument("--limit", type=int, default=100, help="Number of dialogues to run (default: first 100).")
    parser.add_argument("--workers", type=int, default=3, help="Maximum number of simultaneous dialogues.")
    parser.add_argument(
        "--inner-workers",
        type=int,
        default=prism_v6.INTERNAL_WORKERS,
        help="Maximum internal parallel stage calls per dialogue.",
    )
    parser.add_argument("--input-condition", choices=("A-only", "Null-A"), default="A-only")
    parser.add_argument("--model", default=ModelConfig.model)
    parser.add_argument("--base-url", default=os.environ.get("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--thinking-budget", type=int, default=ModelConfig.thinking_budget)
    parser.add_argument("--max-tokens", type=int, default=ModelConfig.max_tokens)
    parser.add_argument("--key-stdin", action="store_true", help="Read the API key from one line of standard input.")
    parser.add_argument("--resume", action="store_true", help="Resume missing records using the same run configuration.")
    args = parser.parse_args()

    api_key = (sys.stdin.readline() if args.key_stdin else os.environ.get("DASHSCOPE_API_KEY", "")).strip()
    if not api_key:
        parser.error("Set DASHSCOPE_API_KEY or supply the key through --key-stdin.")
    if min(args.thinking_budget, args.max_tokens) <= 0:
        parser.error("Token budgets must be positive.")
    if args.workers < 1 or args.inner_workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Workers, inner-workers, and dialogue limit must be positive.")

    ordered_ids, turns = load_dataset(args.dataset)
    selected_ids = args.dialog_id or ordered_ids
    ids = list(dict.fromkeys(selected_ids))[:args.limit]
    missing = [dialog_id for dialog_id in ids if dialog_id not in turns]
    if missing:
        parser.error(f"Unknown dialogue IDs: {', '.join(missing)}")

    config = ModelConfig(
        model=args.model,
        base_url=args.base_url,
        thinking_budget=args.thinking_budget,
        max_tokens=args.max_tokens,
    )
    clients = [DashScope(api_key, config) for _ in range(min(args.workers, len(ids)))]
    model_slug = re.sub(r"[^\w.-]+", "_", config.model)
    condition_slug = args.input_condition.lower()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    report_path = output / f"run_{model_slug}_{condition_slug}_{FRAMEWORK}.json"
    prediction_path = output / (
        f"predictions_{model_slug}_{FRAMEWORK}.json"
        if args.input_condition == "A-only"
        else f"predictions_{model_slug}_{FRAMEWORK}_{condition_slug}.json"
    )

    dataset_path = args.dataset.resolve()
    run_config = {
        "configuration": asdict(config),
        "dataset": str(dataset_path.relative_to(LAB.parent) if dataset_path.is_relative_to(LAB.parent) else dataset_path),
        "input_condition": args.input_condition,
        "dialog_ids": ids,
        "frameworks": [FRAMEWORK],
    }
    report = {**run_config, "runs": []}
    predictions: dict[str, dict] = {}
    expected = len(ids)
    order = {dialog_id: index for index, dialog_id in enumerate(ids)}

    if args.resume:
        if not report_path.is_file():
            parser.error(f"Resume requires the run log at {report_path}.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if any(report.get(key) != value for key, value in run_config.items()):
            parser.error("Resume requires the original dataset, dialogue IDs, framework, and model configuration.")
        complete = {run["dialog_id"] for run in report["runs"] if "claims" in run}
        recovered = False
        if prediction_path.is_file():
            for record in json.loads(prediction_path.read_text(encoding="utf-8")):
                dialog_id = record["dialog_id"]
                if (
                    dialog_id not in ids
                    or record.get("model") != config.model
                    or record.get("framework") != FRAMEWORK
                    or record.get("input_condition") != args.input_condition
                ):
                    continue
                visible = Dialogue.from_turns(dialog_id, args.input_condition, turns[dialog_id]).visible
                try:
                    checked = validate_claims({"claims": record.get("claims")}, visible)
                except ValueError:
                    continue
                predictions[dialog_id] = record
                if dialog_id not in complete:
                    report["runs"].append({
                        "dialog_id": dialog_id,
                        "framework": FRAMEWORK,
                        "calls": [],
                        "claims": len(checked.items),
                        "recovered_prediction": True,
                        "output_validation": {
                            "citations": checked.citations,
                            "normalized_quotes": checked.normalized_quotes,
                        },
                    })
                    complete.add(dialog_id)
                    recovered = True
        if recovered:
            report["runs"].sort(key=lambda row: order[row["dialog_id"]])
            report["summary"] = summarize(report["runs"], expected, predictions)
            write_json(report_path, report)
    else:
        write_json(prediction_path, [])
        report["summary"] = summarize([], expected, predictions)
        write_json(report_path, report)

    remaining = deque(
        Dialogue.from_turns(dialog_id, args.input_condition, turns[dialog_id])
        for dialog_id in ids
        if dialog_id not in predictions
    )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        active = {}
        dialog_retries: dict[str, int] = {}
        max_dialog_retries = 2

        def schedule(dialogue: Dialogue, client: DashScope) -> None:
            capture = dialogue.dialog_id == ids[0] or args.resume
            future = pool.submit(infer_record, client, dialogue, capture, args.inner_workers)
            active[future] = client

        for client in clients[:len(remaining)]:
            schedule(remaining.popleft(), client)

        while active:
            completed, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in completed:
                client = active.pop(future)
                run, record = future.result()
                dialog_id = run["dialog_id"]
                if record is not None:
                    predictions[dialog_id] = record
                    write_json(prediction_path, [predictions[key] for key in ids if key in predictions])
                    audit = run.get("framework_audit") or {}
                    win_n = len(audit.get("windows", []))
                    overview = (
                        f"{run['claims']} claims, {win_n}w, "
                        f"{len(run['calls'])} HTTP attempts, {run['elapsed_seconds']}s"
                    )
                    report["runs"] = [r for r in report["runs"] if r["dialog_id"] != dialog_id]
                    report["runs"].append(run)
                else:
                    err_msg = run.get("error", "")
                    retries_used = dialog_retries.get(dialog_id, 0)
                    if err_msg.startswith("DashScope ") and retries_used < max_dialog_retries:
                        dialog_retries[dialog_id] = retries_used + 1
                        remaining.append(Dialogue.from_turns(dialog_id, args.input_condition, turns[dialog_id]))
                        overview = f"transient error ({err_msg}); queued retry {retries_used + 1}/{max_dialog_retries}"
                        print(f"[{len(predictions)}/{expected}] {dialog_id} {FRAMEWORK}: {overview}", flush=True)
                        if remaining:
                            schedule(remaining.popleft(), client)
                        continue
                    overview = f"failed: {err_msg}"
                    report["runs"] = [r for r in report["runs"] if r["dialog_id"] != dialog_id]
                    report["runs"].append(run)
                report["runs"].sort(key=lambda row: order[row["dialog_id"]])
                report["summary"] = summarize(report["runs"], expected, predictions)
                write_json(report_path, report)
                print(f"[{len(predictions)}/{expected}] {dialog_id} {FRAMEWORK}: {overview}", flush=True)
                if remaining:
                    schedule(remaining.popleft(), client)

    print(json.dumps(report["summary"], ensure_ascii=False), flush=True)
    return int(len(predictions) != expected)


if __name__ == "__main__":
    raise SystemExit(main())
