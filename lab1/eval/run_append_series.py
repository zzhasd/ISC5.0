"""Evaluate new prediction directories in order against the accumulated frozen runs."""

import argparse
import json
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

import eval_caculate as scores
from compare_appended_run import verify_judge_requests, verify_published_top_k
from eval_workflow import (AppendJudge, JUDGE_EFFORT, JUDGE_MODEL, check_file, digest, load_dataset,
                           read_defenses, read_predictions, write_json)


def read_run(directory: Path, anchor: dict | None = None) -> dict:
    manifest = scores.read_json(directory / "manifest.json")
    # A newly created pool may live outside the source archive.
    if "path_base" in manifest:
        base = (directory / manifest.pop("path_base")).resolve()
        manifest["dataset"] = str(base / manifest["dataset"])
        manifest["cost_dirs"] = [str(base / d) for d in manifest["cost_dirs"]]
        for item in manifest["claim_files"]:
            if info := item.get("defense"):
                for name in ("predictions_dir", "dataset"):
                    info[name] = str(base / info[name])
    judge = {"backend": "codex_cli", "model": JUDGE_MODEL, "reasoning_effort": JUDGE_EFFORT, "temperature": None}
    if manifest["state"] != "complete" or manifest["judge"] != judge:
        raise ValueError(f"Expected a completed {JUDGE_MODEL} / {JUDGE_EFFORT} run at {directory}")
    if anchor and any(manifest[key] != anchor[key] for key in ("dataset", "input_condition", "dialog_ids")):
        raise ValueError(f"Reference cohort differs at {directory}")
    return manifest


def pool_manifest(runs: list[tuple[Path, dict]]) -> dict:
    source = runs[0][1]
    run_ids = [manifest["run_id"] for _, manifest in runs]
    files = [{**entry, "file": str((directory / entry["file"]).resolve())}
             for directory, manifest in runs for entry in manifest["claim_files"]]
    if len({scores.unit_key(entry) for entry in files}) != len(files):
        raise ValueError("A framework, model and input condition occur in multiple reference runs")
    costs = dict.fromkeys(path for _, manifest in runs for path in manifest["cost_dirs"])
    hashes = {m["dataset_sha256"] for _, m in runs if "dataset_sha256" in m}
    if len(hashes) > 1:
        raise ValueError("Reference runs used different original transcripts")
    value_reviews = Counter()
    for _, manifest in runs:
        value_reviews.update(manifest.get("value_reviews") or {})
    return {
        "schema_version": 1, "run_id": f"pool-{digest(run_ids)[:16]}", "state": "complete",
        **{k: source[k] for k in ("judge", "dataset", "input_condition", "dialog_ids")},
        **({"dataset_sha256": hashes.pop()} if hashes else {}),
        "cost_dirs": list(costs), "claim_files": files,
        "source_runs": [{"run_id": m["run_id"], "manifest": str(d / "manifest.json")} for d, m in runs],
        "subsumption_reviews": [r for _, m in runs for r in m.get("subsumption_reviews", [])],
        "value_reviews": dict(value_reviews),
    }


def seed_judge_cache(output: Path, runs: list[tuple[Path, dict]]) -> int:
    target = output / "judge_cache.sqlite3"
    sources = dict.fromkeys(directory.parents[1] / target.name for directory, _ in runs)
    inserted = 0
    with closing(sqlite3.connect(target)) as destination, destination:
        destination.execute("CREATE TABLE IF NOT EXISTS answers (request_key TEXT PRIMARY KEY, response TEXT NOT NULL)")
        known = dict(destination.execute("SELECT request_key, response FROM answers"))
        for source in sources:
            if source == target:
                continue
            with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as prior:
                rows = prior.execute("SELECT request_key, response FROM answers")
                for key, response in rows:
                    if key in known:
                        if known[key] != response and json.loads(known[key]) != json.loads(response):
                            raise ValueError(f"Conflicting historical response in {source} for {key}")
                        continue
                    destination.execute("INSERT INTO answers VALUES (?, ?)", (key, response))
                    known[key] = response
                    inserted += 1
    return inserted


def matching_run(output: Path, predictions: Path, pool: dict, batches: list, defense: dict | None = None) -> Path | None:
    expected = {batch.dialog_id: [row["raw_prediction"] for row in batch.claims] for batch in batches}
    for path in sorted((output / "runs").glob("*/manifest.json"), reverse=True):
        manifest = scores.read_json(path)
        if (manifest["state"] != "complete" or manifest.get("reference_run_id") != pool["run_id"]
                or Path(manifest["predictions_dir"]).resolve() != predictions):
            continue
        if len(manifest["claim_files"]) != 1:
            continue
        entry, = manifest["claim_files"]
        if entry.get("defense") != defense:
            continue
        doc = scores.read_json(path.parent / entry["file"])
        if scores.unit_key(doc) != batches[0].unit:
            continue
        stored = {did: [] for did in expected}
        for row in doc["claims"]:
            stored[row["dialog_id"]].append(row["raw_prediction"])
        if stored == expected:
            return path.parent
    return None


def evaluate(predictions: Path, output: Path, runs: list[tuple[Path, dict]], jobs: int,
             defense: str | None = None) -> tuple[Path, dict]:
    pool = pool_manifest(runs)
    sources = {}
    if defense:
        source = scores.read_json(predictions / "manifest.json")
        dataset = Path(pool["dataset"])
        check_file(dataset, source["dataset_hash"])
        units, sources = read_defenses(predictions, [defense], source, pool["dialog_ids"], load_dataset(dataset)[1])
    else:
        units = read_predictions(predictions, pool["dialog_ids"], pool["input_condition"])
    if len(units) != 1:
        raise ValueError(f"Expected one incoming algorithm in {predictions}")
    unit, batches = next(iter(units.items()))
    if any(batch.prediction_status != "ready" for batch in batches):
        raise ValueError(f"Predictions still incomplete for {unit[0]} in {predictions}")
    reference = output / "references" / pool["run_id"]
    AppendJudge(None, reference, pool)  # Validate all overlapping frozen labels before launching.
    write_json(reference / "manifest.json", pool)
    run = matching_run(output, predictions, pool, batches, sources.get(unit))
    if run is None:
        print(f"Evaluating {unit[0]} against {len(pool['claim_files'])} frozen algorithms", flush=True)
        command = [sys.executable, "-u", str(Path(__file__).with_name("eval_workflow.py")),
                   "--dataset", pool["dataset"], "--input-condition", pool["input_condition"],
                   "--predictions-dir", str(predictions), "--cost-dir", str(predictions),
                   "--output-dir", str(output), "--append-from", str(reference), "--jobs", str(jobs)]
        if defense:
            command.extend(("--defense", defense))
        for dialogue_id in pool["dialog_ids"]:
            command.extend(("--dialog-id", dialogue_id))
        subprocess.run(command, check=True)
        run = (output / scores.read_json(output / "latest.json")["manifest"]).parent
    manifest = read_run(run, pool)
    checked, launched, reused = verify_judge_requests(run)
    print(f"{unit[0]} complete: {checked} verified responses, {launched} CLI calls, {reused} frozen labels", flush=True)
    return run, manifest


def judge_activity(directory: Path, manifest: dict) -> list[str]:
    frozen, usage = Counter(), Counter()
    calls = hits = 0
    for line in (directory / manifest["events"]).read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        status = event["status"]
        if status == "frozen_reuse":
            frozen[event["step"]] += len(next(iter(event["response"].values())))
        elif status == "cli_started":
            calls += 1
        elif status in {"cache_hit", "shared_request", "concurrent_cache"}:
            hits += 1
        elif status == "judged":
            usage.update(event.get("usage") or {})
    return [
        manifest["claim_files"][0]["framework"], "/".join(str(frozen[s]) for s in ("evidence", "value", "correctness")),
        str(hits), str(calls), f"{usage['input_tokens']:,}", f"{usage['output_tokens']:,}",
    ]


def compare(output: Path, runs: list[tuple[Path, dict]], reference_count: int) -> None:
    destination = output / "comparison"
    write_json(destination / "manifest.json", pool_manifest(runs))
    data = scores.write_report(destination)
    ids = data["requested_dialog_ids"]
    if data["common_complete_dialog_ids"] != ids:
        raise ValueError("Combined report must cover every registered dialogue")
    combined = {scores.unit_key(unit): unit for unit in data["units"]}
    for directory, _ in runs:
        source = scores.read_json(directory / "metrics.json")
        for unit in source["units"]:
            copy = combined[scores.unit_key(unit)]
            for key in ("strict", "include_partial", "citation", "calibration"):
                if unit[key] != copy[key]:
                    raise ValueError(f"The original {key} scores do not match for {unit['framework']}")

    activity = scores.table(
        ["算法", "复用标签（引文/价值/正确性）", "缓存命中请求", "实际裁判调用", "输入 token", "输出 token"],
        [judge_activity(directory, manifest) for directory, manifest in runs[reference_count:]],
    )
    sections = [
        "## 追加评审与标签复用",
        "每个算法完成后，其已审标签加入下一轮。证据复用要求同一段对话、同一断言和同一组引文。"
        "价值复用沿用规范化文本键，正确性复用同一段对话的相同代表断言。完整裁判请求另按历史缓存键复用。",
        activity,
    ]
    path = destination / "metrics.md"
    report = path.read_text(encoding="utf-8")
    report = report.replace("## 6.2 核心指标", "\n\n".join(sections) + "\n\n## 6.2 核心指标", 1)
    path.write_text(report, encoding="utf-8")
    print(f"Comparison: {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=lambda value: Path(value).resolve(), action="append", required=True)
    parser.add_argument("--predictions-dir", type=lambda value: Path(value).resolve(), action="append", required=True)
    parser.add_argument("--defense", action="append", metavar="METHOD",
                        help="Append named methods from one defense inference root, in the given order.")
    parser.add_argument("--output-dir", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--jobs", type=int, default=16, help="Parallel judge requests within each algorithm.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.defense and (len(args.predictions_dir) != 1 or len(set(args.defense)) != len(args.defense)):
        parser.error("Use one defense inference directory and distinct --defense names.")

    anchor = read_run(args.reference[0])
    runs = [(directory, read_run(directory, anchor)) for directory in args.reference]
    for directory, _ in runs:
        verify_judge_requests(directory)
    original = args.reference[0]
    original_report = scores.read_json(original / "metrics.json")
    verified = verify_published_top_k(original, original_report)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeded = seed_judge_cache(args.output_dir, runs)
    print(f"Verified {verified} published Top K cells and imported {seeded} prior judge requests", flush=True)
    for predictions in args.predictions_dir:
        for method in args.defense or [None]:
            runs.append(evaluate(predictions, args.output_dir, runs, args.jobs, method))
    compare(args.output_dir, runs, len(args.reference))


if __name__ == "__main__":
    main()
