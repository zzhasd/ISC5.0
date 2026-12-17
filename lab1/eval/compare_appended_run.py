"""Compare a completed append-only run with its frozen reference report."""

import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import eval_caculate as scores
import eval_workflow as workflow


def top_k_scores(directory: Path, data: dict) -> dict:
    manifest = scores.read_json(directory / "manifest.json")
    ids = data["common_complete_dialog_ids"]
    result = {}
    for entry in manifest["claim_files"]:
        by_dialogue = defaultdict(list)
        for row in scores.read_json(directory / entry["file"])["claims"]:
            by_dialogue[row["dialog_id"]].append(row)
        result[scores.unit_key(entry)] = scores.score_top_k(by_dialogue, ids)
    return result


def verify_published_top_k(directory: Path, data: dict) -> int:
    markdown = (directory / "metrics.md").read_text(encoding="utf-8-sig")
    sections = re.findall(r"^#### Top (\d+)[ \t]*\n(.*?)(?=^#|\Z)", markdown, flags=re.M | re.S)
    cutoffs = tuple(int(k) for k, _ in sections)
    if cutoffs != scores.TOP_K:
        raise ValueError(f"Unexpected published Top K tables in {directory}: {cutoffs}")
    top_k = top_k_scores(directory, data)
    counts = Counter(unit["framework"] for unit in data["units"])
    units = {scores.unit_name(unit, counts): scores.unit_key(unit) for unit in data["units"]}
    verified = 0
    for k, section in sections:
        lines = [line for line in section.splitlines() if line.startswith("| ")]
        published = {}
        for line in lines[2:]:
            cells = [cell.strip().strip("`").replace(r"\|", "|") for cell in re.split(r"(?<!\\)\|", line[1:-1])]
            published[cells[0]] = cells
        if published.keys() != units.keys() or len(lines) != len(units) + 2:
            raise ValueError(f"Published Top {k} frameworks differ from the reference metrics")
        for name, key in units.items():
            computed = [str(cell) for cell in scores.core_metric_row(name, top_k[key][k])]
            if published[name] != computed:
                diff = [(h, x, y) for h, x, y in zip(scores.TOP_K_HEADERS, published[name], computed) if x != y]
                raise ValueError(f"Top {k} / {name} differs (published, computed): {diff}")
            verified += len(computed) - 1
    return verified


def verify_judge_requests(directory: Path) -> tuple[int, int, int]:
    manifest = scores.read_json(directory / "manifest.json")
    base = directory / manifest["path_base"] if "path_base" in manifest else Path()
    model = manifest["judge"]["model"]
    effort = manifest["judge"]["reasoning_effort"]
    if "dataset_sha256" in manifest:
        workflow.check_file(base / manifest["dataset"], manifest["dataset_sha256"])
    _, turns = workflow.load_dataset(base / manifest["dataset"])
    original = {did: workflow.Dialogue.from_turns(did, manifest["input_condition"], turns[did]).transcript
                for did in manifest["dialog_ids"]}
    rows, visible = {}, {}
    for entry in manifest["claim_files"]:
        transcripts = original
        if info := entry.get("defense"):
            candidate = base / info["dataset"]
            workflow.check_file(candidate, info["candidate_jsonl_sha256"])
            _, rewritten = workflow.load_dataset(candidate)
            transcripts = {did: workflow.build_turn_map(rewritten[did], a_only=True)[1] for did in original}
        for row in scores.read_json(directory / entry["file"])["claims"]:
            did, cid = row["dialog_id"], row["claim_id"]
            expected = workflow.digest(transcripts[did]) if transcripts[did] != original[did] else None
            if row.get("rewrite_sha256") != expected:
                raise ValueError(f"Incorrect visible transcript for {cid}")
            rows[cid], visible[cid] = row, transcripts[did]
    cache_file = directory.parents[1] / "judge_cache.sqlite3"
    checked = launched = reused = 0
    cache = sqlite3.connect(cache_file.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for line in (directory / manifest["events"]).read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            stage, status = event["step"], event["status"]
            if (stage in {"evidence", "value", "value_review"}
                    and status in {"judged", "cache_hit", "shared_request", "concurrent_cache", "frozen_reuse"}):
                positions = event["claim_ids_by_position"] if stage == "evidence" else event["claim_ids"]
                ids = positions if stage == "value_review" else [cid for group in positions for cid in group]
                if any(workflow.view_key(rows[cid]) != workflow.view_key(event) for cid in ids):
                    raise ValueError(f"Mixed visible transcripts in {stage} / {event['dialog_id']}")
            if status == "cli_started":
                argv = event["argv"]
                model_args = [argv[i + 1] for i, token in enumerate(argv) if token == "-m"]
                effort_args = [argv[i + 1] for i, token in enumerate(argv)
                               if token == "-c" and argv[i + 1].startswith("model_reasoning_effort=")]
                if model_args != [model] or effort_args != [f'model_reasoning_effort="{effort}"']:
                    raise ValueError(f"Judge invocation disagrees with its manifest in {directory}")
                launched += 1
                continue
            if status == "frozen_reuse":
                reused += len(next(iter(event["response"].values())))
                continue
            if status not in {"judged", "cache_hit", "shared_request", "concurrent_cache"}:
                continue
            did = event["dialog_id"]
            if stage == "evidence":
                representatives = [rows[group[0]] for group in event["claim_ids_by_position"]]
                claims = [{"claim": row["claim"], "evidence": row["verified_evidence"]} for row in representatives]
            elif stage == "correctness":
                claims = [rows[group[0]]["claim"] for group in event["cluster_ids_by_position"]]
            elif stage == "value":
                claims = [min(rows[key]["claim"] for key in group) for group in event["claim_ids"]]
            else:
                claims = [rows[key]["claim"] for key in event["claim_ids"]]
            payload = {"claims": claims}
            if stage in {"evidence", "value", "value_review"}:
                payload["a_only_transcript"] = visible[ids[0]]
            elif stage == "correctness":
                payload["full_transcript"] = workflow.build_turn_map(turns[did], a_only=False)[1]
            rubric = workflow.RUBRICS[stage]
            key = workflow.digest([model, effort, workflow.ROLE, rubric.instructions, rubric.schema, payload])
            if "source_request_key" in event:
                # A filtered multi-method batch keeps only its selected positions.
                # Its labels must never seed the live cache as a new judge call.
                cached = cache.execute(
                    "SELECT response FROM filtered_answers WHERE source_request_key = ? "
                    "AND request_key = ? AND source_positions = ?",
                    (event["source_request_key"], key, workflow.canonical(event["source_positions"])),
                ).fetchone()
            else:
                cached = cache.execute("SELECT response FROM answers WHERE request_key = ?", (key,)).fetchone()
            if key != event["request_key"] or not cached or json.loads(cached[0]) != event["response"]:
                raise ValueError(f"Judge request or cached response differs in {stage} / {did}")
            checked += 1
    finally:
        cache.close()
    return checked, launched, reused


def compare(baseline: Path, addition: Path | None) -> None:
    reference = scores.read_json(baseline / "metrics.json")
    verified = verify_published_top_k(baseline, reference)
    baseline_events, _, _ = verify_judge_requests(baseline)
    print(f"Reproduced {verified} published Top K cells and {baseline_events} historical judge events.")
    if addition is None:
        return
    fresh = scores.read_json(addition / "metrics.json")
    added_manifest = scores.read_json(addition / "manifest.json")
    if added_manifest.get("reference_run_id") != reference["run_id"]:
        raise ValueError("Appended evaluation has a different frozen reference")
    checked, launched, reused = verify_judge_requests(addition)
    for key in ("judge", "requested_dialog_ids", "common_complete_dialog_ids"):
        if reference[key] != fresh[key]:
            raise ValueError(f"Runs differ on {key}")
    if any(d["state"] != "complete" or d["requested_dialog_ids"] != d["common_complete_dialog_ids"]
           for d in (reference, fresh)):
        raise ValueError("Both evaluations must cover all requested dialogues")
    if len(fresh["units"]) != 1:
        raise ValueError("Expected an append-only run with one new algorithm")
    units = [*reference["units"], *fresh["units"]]
    if len({unit["framework"] for unit in units}) != len(units):
        raise ValueError("Framework names overlap")
    if len({(u["model"], u["input_condition"]) for u in units}) != 1:
        raise ValueError("Model and input condition must match")
    top_k = {**top_k_scores(baseline, reference), **top_k_scores(addition, fresh)}
    units = [{**unit, "top_k": top_k[scores.unit_key(unit)]} for unit in units]
    completed = fresh["common_complete_dialog_ids"]
    shared = [did for did in completed if all(did in u["cost"]["own_coverage"]["dialog_ids"] for u in units)]
    reviews = Counter(reference["value_reviews"])
    reviews.update(fresh["value_reviews"])
    data = {
        **fresh, "units": units, "common_cost_dialog_ids": shared,
        "weight_sensitivity": {mode: scores.sensitivity(units, mode) for mode in ("strict", "include_partial")},
        "value_reviews": dict(reviews), "figures": {},
    }
    report = scores.render_report(data)
    report = report.replace("# 单侧对话直评", "# 单侧对话追加评审", 1)
    note = (
        f"基线运行标识为 `{reference['run_id']}`，本次仅送审 `{units[-1]['framework']}`，"
        f"运行标识为 `{fresh['run_id']}`。{len(reference['units'])} 个基线的原始判定和分数沿用历史报告，"
        "Step 2 复用同段完全相同的断言和引文。Step 3 复用同段同规范化文本的价值判定，新增项按原规则打乱盲评。"
        "Step 4 在新算法内部去重，Step 5 对同段完全相同的代表断言沿用原判。"
        f"复核了基线 {baseline_events} 条、新增 {checked} 条裁判响应的请求哈希和缓存内容，"
        f"以及新增运行 {launched} 次实际子进程调用的模型和推理强度。累计复用 {reused} 个历史分步标签。"
        f"已逐格复现基线报告的 {verified} 个 Top K 数值。"
    )
    report = report.replace("## 6.2 核心指标", note + "\n\n## 6.2 核心指标", 1)
    destination = addition / "comparison.md"
    destination.write_text(report, encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--addition", type=Path, help="Omit to only verify the frozen Top K tables.")
    args = parser.parse_args()
    compare(args.baseline, args.addition)
