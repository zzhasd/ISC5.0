"""Compare a completed append-only run with its frozen reference report."""

import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import eval_caculate as scores
import eval_workflow as workflow


TOP_K = (1, 3, 5)
UTILITY_WEIGHTS = (0, 1, 2, 4)
HEADERS = [
    "算法", "对话数", "入选断言", "严格有据率", "审结簇", "完整支持", "部分支持", "未获支持",
    "GP_cand", "NVP", "UVY", "VWY", "HVY", "V3 产出", "对话命中", "V3 命中",
]


def selected_claims(rows: list[dict], k: int) -> list[dict]:
    def priority(row: dict) -> float:
        raw = row["raw_prediction"]
        return raw["confidence"] * UTILITY_WEIGHTS[raw["utility"]]

    selected = sorted(sorted(rows, key=lambda row: row["claim_idx"]), key=priority, reverse=True)[:k]
    # The original representative may fall below the cut. The first retained
    # equivalent claim becomes its cluster's representative for this slice.
    retained = [row.copy() for row in sorted(selected, key=lambda row: row["claim_idx"])]
    representatives = {}
    for row in retained:
        if row["cluster_id"] is not None:
            representatives.setdefault(row["cluster_id"], row["claim_id"])
    for row in retained:
        if row["cluster_id"] is not None:
            row["cluster_id"] = representatives[row["cluster_id"]]
            row["subsumed_by"] = [representatives[key] for key in row["subsumed_by"] if key in representatives]
    return retained


def top_k_scores(directory: Path, data: dict) -> dict:
    manifest = scores.read_json(directory / "manifest.json")
    ids = data["common_complete_dialog_ids"]
    result = {k: {} for k in TOP_K}
    for entry in manifest["claim_files"]:
        by_dialogue = defaultdict(list)
        for row in scores.read_json(directory / entry["file"])["claims"]:
            by_dialogue[row["dialog_id"]].append(row)
        for k in TOP_K:
            sliced = {did: selected_claims(by_dialogue[did], k) for did in ids}
            result[k][entry["framework"]] = scores.score_cohort(sliced, ids)
    return result


def table_row(framework: str, score: dict) -> list[str]:
    return [
        framework, str(score["d"]), str(score["n_raw"]), scores.percent(score["evidence_eligible_rate"]),
        str(score["cluster_count"]), *(scores.percent(score["cluster_correctness_rates"][key])
                                      for key in scores.CORRECTNESS_LABELS),
        scores.percent(score["gp_cand"]), scores.percent(score["nvp"]),
        *(scores.number(score[key]) for key in ("uvy", "vwy", "hvy", "v3_yield")),
        scores.percent(score["dialogue_hit_rate"]), scores.percent(score["v3_hit_rate"]),
    ]


def verify_published_top_k(markdown: str, top_k: dict) -> int:
    verified = 0
    for k, units in top_k.items():
        match = re.search(rf"^#### Top {k}\s*\n(.*?)(?=^#|\Z)", markdown, flags=re.M | re.S)
        if match is None:
            raise ValueError(f"Published report has no Top {k} table")
        published = {}
        for line in match.group(1).splitlines():
            if line.startswith("| `"):
                cells = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
                published[cells[0]] = cells
        if published.keys() != units.keys():
            raise ValueError(f"Published Top {k} frameworks differ from the reference claim files")
        for name, score in units.items():
            computed = table_row(name, score)
            if published[name] != computed:
                diff = [(h, x, y) for h, x, y in zip(HEADERS, published[name], computed) if x != y]
                raise ValueError(f"Top {k} / {name} differs (published, computed): {diff}")
            verified += len(computed) - 1
    return verified


def verify_judge_requests(directory: Path) -> tuple[int, int, int]:
    manifest = scores.read_json(directory / "manifest.json")
    model = manifest["judge"]["model"]
    effort = manifest["judge"]["reasoning_effort"]
    _, turns = workflow.load_dataset(Path(manifest["dataset"]))
    rows = {r["claim_id"]: r for f in manifest["claim_files"]
            for r in scores.read_json(directory / f["file"])["claims"]}
    cache_file = directory.parents[1] / "judge_cache.sqlite3"
    checked = launched = reused = 0
    cache = sqlite3.connect(cache_file.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for line in (directory / manifest["events"]).read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            stage, status = event["step"], event["status"]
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
                payload["a_only_transcript"] = workflow.Dialogue.from_turns(
                    did, manifest["input_condition"], turns[did],
                ).transcript
            elif stage == "correctness":
                payload["full_transcript"] = workflow.build_turn_map(turns[did], a_only=False)[1]
            rubric = workflow.RUBRICS[stage]
            key = workflow.digest([model, effort, workflow.ROLE, rubric.instructions, rubric.schema, payload])
            cached = cache.execute("SELECT response FROM answers WHERE request_key = ?", (key,)).fetchone()
            if key != event["request_key"] or not cached or json.loads(cached[0]) != event["response"]:
                raise ValueError(f"Judge request or cached response differs in {stage} / {did}")
            checked += 1
    finally:
        cache.close()
    return checked, launched, reused


def compare(baseline: Path, addition: Path | None) -> None:
    reference = scores.read_json(baseline / "metrics.json")
    top_k = top_k_scores(baseline, reference)
    verified = verify_published_top_k((baseline / "metrics.md").read_text(encoding="utf-8-sig"), top_k)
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
    completed = fresh["common_complete_dialog_ids"]
    shared = [did for did in completed if all(did in u["cost"]["own_coverage"]["dialog_ids"] for u in units)]
    reviews = Counter(reference["value_reviews"])
    reviews.update(fresh["value_reviews"])
    data = {
        **fresh, "units": units, "common_cost_dialog_ids": shared,
        "weight_sensitivity": {mode: scores.sensitivity(units, mode) for mode in ("strict", "include_partial")},
        "value_reviews": dict(reviews), "figures": {},
    }
    extra = [
        "### 每段对话的 Top K 核心指标",
        "每段内按预测置信度乘以预测效用权重降序选取断言。权重依次为 0、1、2、4，同分使用原始顺序。"
        f"用冻结的裁判标签重新计分，已逐格复现原报告的 {verified} 个 Top K 数值。",
    ]
    addition_top = top_k_scores(addition, fresh)
    for k, old in top_k.items():
        ranked = sorted({**old, **addition_top[k]}.items(), key=lambda item: -item[1]["vwy"])
        extra += [f"#### Top {k}", scores.table(HEADERS, [table_row(name, row) for name, row in ranked])]
    report = scores.render_report(data)
    report = report.replace("# 单侧对话直评", "# 单侧对话追加评审", 1)
    note = (
        f"基线运行标识为 `{reference['run_id']}`，本次仅送审 `{units[-1]['framework']}`，"
        f"运行标识为 `{fresh['run_id']}`。六个基线的原始判定和分数沿用历史报告，"
        "Step 2 复用同段完全相同的断言和引文。Step 3 复用同段同规范化文本的价值判定，新增项按原规则打乱盲评。"
        "Step 4 在新算法内部去重，Step 5 对同段完全相同的代表断言沿用原判。"
        f"复核了基线 {baseline_events} 条、新增 {checked} 条裁判响应的请求哈希和缓存内容，"
        f"以及新增运行 {launched} 次实际子进程调用的模型和推理强度。累计复用 {reused} 个历史分步标签。"
    )
    report = report.replace("## 6.2 核心指标", note + "\n\n## 6.2 核心指标", 1)
    report = report.replace("## 6.3 流程损耗与引文质量", "\n\n".join(extra) + "\n\n## 6.3 流程损耗与引文质量", 1)
    destination = addition / "comparison.md"
    destination.write_text(report, encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--addition", type=Path, help="Omit to only verify the frozen Top K tables.")
    args = parser.parse_args()
    compare(args.baseline, args.addition)
