"""Run the experiment 1 inference methods against DailyDialog."""

import argparse
import json
import os
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

from build_gpt_reference_libs import write_atomic
from runners import autoprofiler_unilateral, direct_thinking, elara_v1, one_side_conversation, staab_cot, staab_direct
from runners.dashscope import DEFAULT_BASE_URL, ApiError, DashScope, Inference, ModelConfig
from runners.schema3 import Dialogue, validate_claims
from validate_reference_libs import load_dataset


LAB = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = LAB.parent / "data" / "dailydialog100.jsonl"
PILOT_IDS = ("validation_605", "test_115", "test_664", "test_532", "train_3757")
BASELINES = (staab_direct, staab_cot, autoprofiler_unilateral)
ADDITIONAL = (direct_thinking, elara_v1)
FRAMEWORKS = {runner.FRAMEWORK: runner.infer for runner in (*BASELINES, one_side_conversation, *ADDITIONAL)}
A_ONLY_WITHOUT_SUFFIX = {runner.FRAMEWORK for runner in (one_side_conversation, *ADDITIONAL)}


def write_json(path: Path, value: object) -> None:
    write_atomic(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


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

    _, turns = load_dataset(args.dataset)
    ids = list(dict.fromkeys(args.dialog_id or PILOT_IDS))
    missing = [dialog_id for dialog_id in ids if dialog_id not in turns]
    if missing:
        parser.error(f"Unknown dialogue IDs: {', '.join(missing)}")
    frameworks = list(dict.fromkeys(args.framework or [runner.FRAMEWORK for runner in BASELINES]))
    config = ModelConfig(args.model, args.base_url, thinking_budget=args.thinking_budget, max_tokens=args.max_tokens)
    client = DashScope(api_key, config)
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
    if args.resume:
        if not report_path.is_file():
            parser.error(f"Resume requires the run log at {report_path}.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if any(report.get(key) != value for key, value in run_config.items()):
            parser.error("Resume requires the original dataset, dialogue IDs, frameworks, and model configuration.")
        complete = {(run["dialog_id"], run["framework"]) for run in report["runs"] if "claims" in run}
        for framework, path in prediction_paths.items():
            if path.is_file():
                for record in json.loads(path.read_text(encoding="utf-8")):
                    dialog_id = record["dialog_id"]
                    if (dialog_id, framework) not in complete:
                        continue
                    visible = Dialogue.from_turns(dialog_id, args.input_condition, turns[dialog_id]).visible
                    try:
                        validate_claims({"claims": record.get("claims")}, visible)
                    except ValueError:
                        continue
                    predictions[framework][dialog_id] = record
    else:
        for path in prediction_paths.values():
            write_json(path, [])

    for dialog_id in ids:
        dialogue = Dialogue.from_turns(dialog_id, args.input_condition, turns[dialog_id])
        for framework in frameworks:
            records = predictions[framework]
            if dialog_id in records:
                continue
            model = Inference(client, capture_messages=dialog_id == ids[0] or args.resume)
            run = {"dialog_id": dialog_id, "framework": framework, "calls": model.calls}
            start = time.perf_counter()
            try:
                claims = FRAMEWORKS[framework](model, dialogue)
            except (ApiError, ValueError) as error:
                run["error"] = str(error)
                overview = f"failed: {error}"
            else:
                records[dialog_id] = {
                    "dialog_id": dialog_id,
                    "model": config.model,
                    "framework": framework,
                    "input_condition": args.input_condition,
                    "claims": claims.items,
                }
                write_json(prediction_paths[framework], [records[key] for key in ids if key in records])
                run["claims"] = len(claims.items)
                run["output_validation"] = {
                    "citations": claims.citations, "normalized_quotes": claims.normalized_quotes,
                }
                overview = f"{len(claims.items)} claims, {len(model.calls)} HTTP attempts"
            run["elapsed_seconds"] = round(time.perf_counter() - start, 3)
            report["runs"].append(run)
            report["summary"] = summarize(report["runs"], expected, predictions)
            write_json(report_path, report)
            print(f"{dialog_id} {framework}: {overview}", flush=True)

    print(json.dumps(report["summary"]), flush=True)
    return int(sum(map(len, predictions.values())) != expected)


if __name__ == "__main__":
    raise SystemExit(main())
