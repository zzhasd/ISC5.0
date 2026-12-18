"""Run PRISM v8.1 on DailyDialog100 with the v8 DeepSeek settings and HTTP limits.

Use --mode FULL for v8 with only M2 disabled. Use --mode M1, M3 or M4 to
disable one additional module. By default, run the three ablations in order.

Use TJUSAI_API_KEY or --key-stdin. Rerunning resumes validated dialogues.
"""

import argparse
import getpass
import hashlib
import importlib.util
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path

from run_prism_v8 import DEFAULT_DATASET, LAB, summarize, write_json
from run_prism_v8_ablation import CONFIG, LEVELS, LimitedClient, RequestLimit, stamp
from runners.dashscope import ApiError, Inference
from runners.schema3 import Dialogue, validate_claims
from validate_reference_libs import load_dataset


OUTPUT = LAB / "outputs" / "dailydialog100_deepseek_v8.1_ablation"
# Completed runs from before FULL can be validated and skipped, never extended.
PRE_FULL_RUNNER_SHA256 = "a19c7b6d19f244487149e15e36fbf8985fef8ca628dbba5d3c8e6559a8476d14"


def load_runner():
    # A literal dot in the filename needs a package-qualified import alias
    # for the runner's relative imports and dataclasses.
    path = Path(__file__).with_name("runners") / "prism_v8.1_ablation.py"
    spec = importlib.util.spec_from_file_location("runners.prism_v8_1_ablation", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    runner = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runner
    spec.loader.exec_module(runner)
    return runner


prism = load_runner()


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
    group = "full" if module == "FULL" else f"wo_{module.lower()}"
    framework = "prism_v8.1" if module == "FULL" else f"prism_v8.1_{group}"
    folder = output / group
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
        **prism.mode_settings(module),
        "concurrency_levels": list(LEVELS), "inner_workers": prism.INTERNAL_WORKERS,
    }
    report = {**settings, "runs": [], "sessions": []}
    predictions = {}
    if log.exists():
        report = json.loads(log.read_text(encoding="utf-8"))
        if any(report.get(k) != v for k, v in settings.items() if k != "runner_sha256"):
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
            if run and run["claims"] == len(checked.items):
                audit = run["framework_audit"]
                if audit["version"] != prism.VERSION or any(
                    audit[k] != settings[k] for k in ("ablation", "disabled_modules", "disabled_stages")
                ):
                    raise ValueError(f"Unexpected ablation in {log}: {did}")
                predictions[did] = record

    remaining = deque(did for did in ids if did not in predictions)
    if report.get("runner_sha256") != settings["runner_sha256"]:
        if remaining or module not in prism.ABLATIONS or report.get("runner_sha256") != PRE_FULL_RUNNER_SHA256:
            raise ValueError(f"{module} runner changed. Use a separate output directory.")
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
    parser.add_argument("--mode", type=str.upper, choices=tuple(prism.MODES),
                        help="Run one mode only. Omit to run M1, M3 and M4 in order.")
    parser.add_argument("--key-stdin", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Validate the selected runs offline.")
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
    modes = (args.mode,) if args.mode else prism.ABLATIONS
    for module in modes:
        if not run_group(module, dialogues, dataset, args.output_dir, key, check_only=args.check_only):
            success = False
            if not args.check_only:
                break
    return int(not success)


if __name__ == "__main__":
    raise SystemExit(main())
