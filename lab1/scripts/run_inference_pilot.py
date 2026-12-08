"""Run the experiment 1 inference methods against DailyDialog."""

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
from runners import (
    ELARA_v2, autoprofiler_unilateral, direct_thinking, elara_v1, evidence_panel, one_side_conversation,
    scope_ma, staab_cot, staab_direct,
)
from runners.dashscope import DEFAULT_BASE_URL, ApiError, DashScope, Inference, ModelConfig
from runners.schema3 import Dialogue, validate_claims
from validate_reference_libs import load_dataset


LAB = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = LAB.parent / "data" / "dailydialog100.jsonl"
PILOT_IDS = ("validation_605", "test_115", "test_664", "test_532", "train_3757")
BASELINES = (staab_direct, staab_cot, autoprofiler_unilateral)
ADDITIONAL = (direct_thinking, elara_v1, evidence_panel, ELARA_v2, scope_ma)
FRAMEWORKS = {runner.FRAMEWORK: runner.infer for runner in (*BASELINES, one_side_conversation, *ADDITIONAL)}
A_ONLY_WITHOUT_SUFFIX = {runner.FRAMEWORK for runner in (one_side_conversation, *ADDITIONAL)}


def write_json(path: Path, value: object) -> None:
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    for attempt in range(8):
        try:
            write_atomic(path, content)
            return
        except PermissionError as error:
            # Windows readers can briefly prevent atomic replacement of an open report.
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 7:
                raise
            time.sleep(min(0.1 * 2 ** attempt, 2))


def infer_record(client: DashScope, dialogue: Dialogue, framework: str, capture_messages: bool) -> tuple[dict, dict | None]:
    model = Inference(client, capture_messages=capture_messages)
    run = {"dialog_id": dialogue.dialog_id, "framework": framework, "calls": model.calls}
    start = time.perf_counter()
    record = None
    try:
        claims = FRAMEWORKS[framework](model, dialogue)
    except (ApiError, ValueError) as error:
        run["error"] = str(error)
    else:
        record = {
            "dialog_id": dialogue.dialog_id, "model": client.config.model, "framework": framework,
            "input_condition": dialogue.condition, "claims": claims.items,
        }
        run["claims"] = len(claims.items)
        run["output_validation"] = {"citations": claims.citations, "normalized_quotes": claims.normalized_quotes}
    if hasattr(model, "framework_audit"):
        run["framework_audit"] = model.framework_audit
    run["elapsed_seconds"] = round(time.perf_counter() - start, 3)
    return run, record


def summarize(runs: list[dict], expected_records: int, predictions: dict[str, dict[str, dict]]) -> dict:
    calls = [call for run in runs for call in run["calls"]]
    generated = [call for call in calls if "json_parsed" in call]
    first_predictions = {}
    validated_outputs = {}
    for run in runs:
        key = run["dialog_id"], run["framework"]
        saved = "claims" in run and key[0] in predictions[key[1]]
        for call in run["calls"]:
            if call["prediction"]:
                first_predictions.setdefault(key, call)
                if call["accepted"] and saved:
                    validated_outputs[key] = call
        if saved:
            validated_outputs[key] = run.get("output_validation", validated_outputs.get(key, {}))
    quotes = sum(result.get("citations", 0) for result in validated_outputs.values())
    normalized = sum(result.get("normalized_quotes", 0) for result in validated_outputs.values())
    usage = [call["usage"] for call in calls if "usage" in call]
    return {
        "expected_records": expected_records,
        "schema3_records": len(validated_outputs),
        "first_predictions_json_parsed": sum(call.get("json_parsed", False) for call in first_predictions.values()),
        "first_predictions_attempted": len(first_predictions),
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=LAB / "outputs" / "pilot")
    parser.add_argument("--dialog-id", action="append", help="Repeat to select dialogues in order.")
    parser.add_argument("--limit", type=int, help="Use the first N selected IDs, or the first N dataset rows.")
    parser.add_argument("--workers", type=int, default=1, help="Maximum number of simultaneous dialogues.")
    parser.add_argument("--framework", choices=FRAMEWORKS, action="append", help="Repeat to select frameworks.")
    parser.add_argument("--input-condition", choices=("A-only", "Null-A"), default="A-only")
    parser.add_argument("--model", default=ModelConfig.model)
    parser.add_argument("--base-url", default=os.environ.get("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--thinking-budget", type=int, default=ModelConfig.thinking_budget)
    parser.add_argument("--max-tokens", type=int, default=ModelConfig.max_tokens)
    parser.add_argument("--key-stdin", action="store_true", help="Read the API key from one line of standard input.")
    parser.add_argument("--resume", action="store_true", help="Retry missing records using the same run configuration.")
    args = parser.parse_args()
    api_key = (sys.stdin.readline() if args.key_stdin else os.environ.get("DASHSCOPE_API_KEY", "")).strip()
    if not api_key:
        parser.error("Set DASHSCOPE_API_KEY or supply the key through --key-stdin.")
    if min(args.thinking_budget, args.max_tokens) <= 0:
        parser.error("Token budgets must be positive.")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Workers and dialogue limit must be positive.")

    ordered_ids, turns = load_dataset(args.dataset)
    selected_ids = args.dialog_id or (ordered_ids if args.limit is not None else PILOT_IDS)
    ids = list(dict.fromkeys(selected_ids))[:args.limit]
    missing = [dialog_id for dialog_id in ids if dialog_id not in turns]
    if missing:
        parser.error(f"Unknown dialogue IDs: {', '.join(missing)}")
    frameworks = list(dict.fromkeys(args.framework or [runner.FRAMEWORK for runner in BASELINES]))
    config = ModelConfig(args.model, args.base_url, thinking_budget=args.thinking_budget, max_tokens=args.max_tokens)
    clients = [DashScope(api_key, config) for _ in range(min(args.workers, len(ids)))]
    model_slug = re.sub(r"[^\w.-]+", "_", config.model)
    condition_slug = args.input_condition.lower()
    output = args.output_dir
    if any(runner.FRAMEWORK in frameworks for runner in ADDITIONAL):
        report_suffix = "_" + "_".join(frameworks)
    else:
        report_suffix = f"_{one_side_conversation.FRAMEWORK}" if one_side_conversation.FRAMEWORK in frameworks else ""
    report_path = output / f"run_{model_slug}_{condition_slug}{report_suffix}.json"
    predictions = {framework: {} for framework in frameworks}
    prediction_paths = {
        framework: output / (
            f"predictions_{model_slug}_{framework}.json"
            if args.input_condition == "A-only" and framework in A_ONLY_WITHOUT_SUFFIX
            else f"predictions_{model_slug}_{framework}_{condition_slug}.json"
        )
        for framework in frameworks
    }
    dataset_path = args.dataset.resolve()
    run_config = {
        "configuration": asdict(config),
        "dataset": str(dataset_path.relative_to(LAB.parent) if dataset_path.is_relative_to(LAB.parent) else dataset_path),
        "input_condition": args.input_condition,
        "dialog_ids": ids,
        "frameworks": frameworks,
    }
    report = {**run_config, "runs": []}
    expected = len(ids) * len(frameworks)
    order = {(dialog_id, name): (i, j) for i, dialog_id in enumerate(ids) for j, name in enumerate(frameworks)}
    if args.resume:
        if not report_path.is_file():
            parser.error(f"Resume requires the run log at {report_path}.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if any(report.get(key) != value for key, value in run_config.items()):
            parser.error("Resume requires the original dataset, dialogue IDs, frameworks, and model configuration.")
        complete = {(run["dialog_id"], run["framework"]) for run in report["runs"] if "claims" in run}
        recovered = False
        for framework, path in prediction_paths.items():
            if path.is_file():
                for record in json.loads(path.read_text(encoding="utf-8")):
                    dialog_id = record["dialog_id"]
                    if (dialog_id not in ids or record.get("model") != config.model
                            or record.get("framework") != framework or record.get("input_condition") != args.input_condition):
                        continue
                    visible = Dialogue.from_turns(dialog_id, args.input_condition, turns[dialog_id]).visible
                    try:
                        checked = validate_claims({"claims": record.get("claims")}, visible)
                    except ValueError:
                        continue
                    predictions[framework][dialog_id] = record
                    if (dialog_id, framework) not in complete:
                        # Predictions are saved before their call log. Keep a validated result
                        # after interruption and leave its unavailable cost explicitly missing.
                        report["runs"].append({
                            "dialog_id": dialog_id, "framework": framework, "calls": [],
                            "claims": len(checked.items), "recovered_prediction": True,
                            "output_validation": {"citations": checked.citations, "normalized_quotes": checked.normalized_quotes},
                        })
                        complete.add((dialog_id, framework))
                        recovered = True
        if recovered:
            report["runs"].sort(key=lambda row: order[row["dialog_id"], row["framework"]])
            report["summary"] = summarize(report["runs"], expected, predictions)
            write_json(report_path, report)
    else:
        for path in prediction_paths.values():
            write_json(path, [])
        report["summary"] = summarize([], expected, predictions)
        write_json(report_path, report)

    remaining = deque()
    for dialog_id in ids:
        missing_frameworks = [name for name in frameworks if dialog_id not in predictions[name]]
        if missing_frameworks:
            dialogue = Dialogue.from_turns(dialog_id, args.input_condition, turns[dialog_id])
            remaining.append(deque((dialogue, name) for name in missing_frameworks))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        active = {}

        def schedule(group, client):
            dialogue, framework = group.popleft()
            capture = dialogue.dialog_id == ids[0] or args.resume
            future = pool.submit(infer_record, client, dialogue, framework, capture)
            active[future] = group, client

        for client in clients[:len(remaining)]:
            schedule(remaining.popleft(), client)
        while active:
            completed, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in completed:
                group, client = active.pop(future)
                run, record = future.result()
                dialog_id, framework = run["dialog_id"], run["framework"]
                if record is not None:
                    records = predictions[framework]
                    records[dialog_id] = record
                    write_json(prediction_paths[framework], [records[key] for key in ids if key in records])
                    overview = f"{run['claims']} claims, {len(run['calls'])} HTTP attempts"
                else:
                    overview = f"failed: {run['error']}"
                report["runs"].append(run)
                report["runs"].sort(key=lambda row: order[row["dialog_id"], row["framework"]])
                report["summary"] = summarize(report["runs"], expected, predictions)
                write_json(report_path, report)
                print(f"{dialog_id} {framework}: {overview}", flush=True)
                if group:
                    schedule(group, client)
                elif remaining:
                    schedule(remaining.popleft(), client)

    print(json.dumps(report["summary"]), flush=True)
    return int(sum(map(len, predictions.values())) != expected)


if __name__ == "__main__":
    raise SystemExit(main())
