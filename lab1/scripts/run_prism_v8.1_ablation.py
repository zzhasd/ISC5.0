"""Run PRISM v8.1 with the v8 DeepSeek settings and adaptive HTTP concurrency.

Use --mode FULL for v8 with only M2 disabled. Use --mode M1, M3 or M4 to
disable one additional module. Use --mode ALL for full followed by the three
ablations. By default, run the three ablations in order.

Use TJUSAI_API_KEY or --key-stdin. Use --second-key-stdin and --third-key-stdin
to give each account its own request limit. Three accounts get fixed contiguous
shards. Rerunning resumes validated dialogues.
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
CONCURRENCY_OPTIONS = (*LEVELS, 20)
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


def infer_record(client, dialogue, module, framework, capture, inner_workers=prism.INTERNAL_WORKERS):
    model = Inference(client, capture_messages=capture)
    run = {"dialog_id": dialogue.dialog_id, "framework": framework, "calls": model.calls,
           "inner_workers": inner_workers}
    start = time.monotonic()
    record = None
    try:
        claims = prism.infer(model, dialogue, ablate=module, workers=inner_workers)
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


def run_group(module, dialogues, dataset, output, key, *, second_key=None, third_key=None,
              levels=LEVELS, latency_backoff=False, check_only=False, adaptive_dialogues=False,
              inner_workers=None, account_shards=None):
    group = "full" if module == "FULL" else f"wo_{module.lower()}"
    framework = "prism_v8.1" if module == "FULL" else f"prism_v8.1_{group}"
    folder = output / group
    log = folder / f"run_{CONFIG.model}_a-only_{framework}.json"
    pred = folder / f"predictions_{CONFIG.model}_{framework}.json"
    ids = list(dialogues)
    order = {did: i for i, did in enumerate(ids)}
    worker_count = prism.INTERNAL_WORKERS if inner_workers is None else inner_workers
    if worker_count < 1:
        raise ValueError("Internal workers must be positive.")
    settings = {
        "configuration": asdict(CONFIG),
        "dataset": str(dataset.relative_to(LAB.parent) if dataset.is_relative_to(LAB.parent) else dataset),
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(prism.__file__).read_bytes()).hexdigest(),
        "input_condition": "A-only", "dialog_ids": ids, "frameworks": [framework],
        **prism.mode_settings(module),
        "concurrency_levels": list(levels), "inner_workers": worker_count,
    }
    report = {**settings, "runs": [], "sessions": []}
    predictions = {}
    if log.exists():
        report = json.loads(log.read_text(encoding="utf-8"))
        adjustable = {"runner_sha256"} if inner_workers is None else {"runner_sha256", "inner_workers"}
        if any(report.get(k) != v for k, v in settings.items() if k not in adjustable):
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

    keys = tuple(account_key for account_key in (key, second_key, third_key) if account_key is not None)
    shards = [remaining] * len(keys)
    if account_shards is not None:
        assigned = [did for shard in account_shards for did in shard]
        if len(account_shards) != len(keys) or len(assigned) != len(set(assigned)) or set(assigned) != set(remaining):
            raise ValueError("Account shards must assign each pending dialogue to exactly one key.")
        shards = [deque(shard) for shard in account_shards]
    elif third_key is not None:
        bounds = [len(ids) * slot // len(keys) for slot in range(len(keys) + 1)]
        shards = [deque(did for did in ids[start:end] if did not in predictions)
                  for start, end in zip(bounds, bounds[1:])]
    started = stamp()
    gates = [RequestLimit(levels, latency_backoff=latency_backoff, label=f"{module} account {slot + 1}")
             for slot in range(len(keys))]
    sessions = [
        {"started_at": started, "initial_limit": gate.limit, "changes": gate.events,
         "latency_backoff": gate.latency_backoff, "account_index": slot + 1, "inner_workers": worker_count}
        for slot, gate in enumerate(gates)
    ]
    for row in (*report["runs"], *report["sessions"]):
        row.setdefault("inner_workers", report["inner_workers"])
    report["inner_workers"] = worker_count
    report["sessions"].extend(sessions)
    retries = dict.fromkeys(ids, 0)
    fixed_shards = account_shards is not None or third_key is not None
    allocation = f", pending per account: {[len(shard) for shard in shards]}" if fixed_shards else ""
    starting_limits = ', '.join(str(gate.limit) for gate in gates)
    print(f"[{started}] {module} {len(remaining)} pending, starting HTTP limits {starting_limits}, "
          f"{worker_count} internal worker(s) per dialogue, {len(keys)} account(s){allocation}", flush=True)

    def save():
        for session, gate in zip(sessions, gates, strict=True):
            session.update(peak=gate.peak, current_limit=gate.limit)
            if gate.fatal:
                session["fatal_error"] = gate.fatal
        report["runs"].sort(key=lambda row: order[row["dialog_id"]])
        report["summary"] = summarize(report["runs"], len(ids), predictions)
        write_json(log, report)
        write_json(pred, [predictions[did] for did in ids if did in predictions])

    save()
    with ThreadPoolExecutor(max_workers=levels[-1] * len(keys)) as pool:
        active = {}
        running = [0] * len(keys)
        while active or any(shards):
            for slot, (account_key, gate, shard) in enumerate(zip(keys, gates, shards, strict=True)):
                while (shard and not gate.fatal
                       and running[slot] < (gate.limit if adaptive_dialogues else levels[-1])):
                    did = shard.popleft()
                    future = pool.submit(
                        infer_record, LimitedClient(account_key, gate), dialogues[did], module, framework,
                        did == ids[0] or retries[did] > 0, worker_count,
                    )
                    active[future] = slot
                    running[slot] += 1
            if not active:
                break
            done, _ = wait(active, timeout=1 if adaptive_dialogues else None, return_when=FIRST_COMPLETED)
            if not done:
                continue
            for future in done:
                slot = active.pop(future)
                running[slot] -= 1
                run, record = future.result()
                did = run["dialog_id"]
                run["account_index"] = slot + 1
                report["runs"].append(run)
                if record is not None:
                    predictions[did] = record
                elif retries[did] < 3:
                    retries[did] += 1
                    shards[slot].append(did)
                print(f"[{stamp()}] {module} {len(predictions)}/{len(ids)} {did} "
                      f"claims={run.get('claims', '-')} calls={len(run['calls'])} "
                      f"account={slot + 1} limit={gates[slot].limit} {run.get('error', '')}", flush=True)
            save()
    ended = stamp()
    for session in sessions:
        session["ended_at"] = ended
    save()
    if len(predictions) != len(ids) and all(gate.fatal for gate in gates):
        raise SystemExit("; ".join(f"Account {slot + 1}: {gate.fatal}" for slot, gate in enumerate(gates)))
    print(module, json.dumps(report["summary"]), flush=True)
    return len(predictions) == len(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--mode", type=str.upper, choices=(*prism.MODES, "ALL"),
                        help="Run one mode or all four serially. Omit to run M1, M3 and M4.")
    parser.add_argument("--max-concurrency", type=int, choices=CONCURRENCY_OPTIONS, default=LEVELS[-1],
                        help="Initial and maximum number of simultaneous HTTP requests.")
    parser.add_argument("--inner-workers", type=int, help="Workers within each PRISM dialogue.")
    parser.add_argument("--key-stdin", action="store_true")
    parser.add_argument("--second-key-stdin", action="store_true",
                        help="Read a second API key, with an independent HTTP limit.")
    parser.add_argument("--third-key-stdin", action="store_true",
                        help="Read a third API key and assign one fixed dialogue shard to each key.")
    parser.add_argument("--latency-backoff", action="store_true",
                        help="Lower the HTTP limit for sustained slow responses as well as errors.")
    parser.add_argument("--check-only", action="store_true", help="Validate the selected runs offline.")
    args = parser.parse_args()
    if args.inner_workers is not None and args.inner_workers < 1:
        parser.error("--inner-workers must be positive.")
    key = os.environ.get(CONFIG.key_env, "").strip()
    second_key = None
    third_key = None
    if args.third_key_stdin and not args.second_key_stdin:
        parser.error("--third-key-stdin requires --second-key-stdin.")
    if not args.check_only:
        if args.key_stdin:
            key = (getpass.getpass("TJUSAI API key: ") if sys.stdin.isatty() else sys.stdin.readline()).strip()
        if not key:
            parser.error("Set TJUSAI_API_KEY or use --key-stdin.")
        if args.second_key_stdin:
            second_key = (getpass.getpass("Second TJUSAI API key: ")
                          if sys.stdin.isatty() else sys.stdin.readline()).strip()
            if not second_key or second_key == key:
                parser.error("Supply a distinct second TJUSAI API key.")
        if args.third_key_stdin:
            third_key = (getpass.getpass("Third TJUSAI API key: ")
                         if sys.stdin.isatty() else sys.stdin.readline()).strip()
            if not third_key or third_key in (key, second_key):
                parser.error("Supply a distinct third TJUSAI API key.")
    dataset = args.dataset.resolve()
    ids, turns = load_dataset(dataset)
    if not ids or len(ids) != len(set(ids)):
        parser.error("Expected nonempty input with unique dialogue IDs.")
    dialogues = {did: Dialogue.from_turns(did, "A-only", turns[did]) for did in ids}
    success = True
    levels = tuple(level for level in CONCURRENCY_OPTIONS if level <= args.max_concurrency)
    if args.mode == "ALL":
        modes = tuple(prism.MODES)
    else:
        modes = (args.mode,) if args.mode else prism.ABLATIONS
    for module in modes:
        if not run_group(module, dialogues, dataset, args.output_dir, key, second_key=second_key,
                         third_key=third_key, levels=levels, latency_backoff=args.latency_backoff,
                         check_only=args.check_only, inner_workers=args.inner_workers):
            success = False
            if not args.check_only:
                break
    return int(not success)


if __name__ == "__main__":
    raise SystemExit(main())
