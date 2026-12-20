"""Compare the paper's method rankings with a sensitivity analysis using reviewer exports."""

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prepare import (
    LABELS, ROOT, complete_ratings, evaluates_correctness, evaluates_value, load_frame, make_bundle, read_json,
    write_json,
)

sys.path.insert(0, str(ROOT / "lab1/eval"))
from eval_caculate import kendall_tau_b, reachability, score_cohort, strict_evidence


METRICS = ("GR", "CR", "NVP", "UVY", "VWY", "HVY")
VALUE_WEIGHTS = {"V1": 1, "V2": 2, "V3": 4}


def load_responses(paths, manifest):
    if len(paths) < 2:
        raise ValueError("请提供至少两位审核员的正式答卷。")
    responses, revisits = {}, {}
    for path in paths:
        data = read_json(path)
        reviewer = data.get("reviewer_id")
        if (data.get("schema_version"), data.get("kind"), data.get("questionnaire_id")) != (
            manifest["schema_version"], "lab1_review_response", manifest["questionnaire_id"]
        ) or not isinstance(reviewer, str) or not re.fullmatch(r"[A-Z]{5}", reviewer) or reviewer in responses:
            raise ValueError(f"{path.name} 的问卷版本或审核员编号无效，或编号重复。")
        fields_by_id = {}
        for row in data.get("responses", []):
            item_id = row.get("id")
            if item_id not in manifest["records"] or item_id in fields_by_id or not complete_ratings(row):
                raise ValueError(f"{path.name} 包含未知、重复或评级不完整的题号。")
            fields_by_id[item_id] = row
        if fields_by_id.keys() != manifest["records"].keys():
            raise ValueError(f"{path.name} 缺少正式答卷要求的命题。")
        edited = data.get("a_side_edited_after_full")
        if not isinstance(edited, list) or len(set(edited)) != len(edited) or set(edited) - fields_by_id.keys():
            raise ValueError(f"{path.name} 的复看记录无效。")
        responses[reviewer] = fields_by_id
        revisits[reviewer] = len(edited)
    return responses, revisits


def majority(manifest, responses):
    changes, ties = {}, Counter()
    for item_id, sample in manifest["records"].items():
        labels = sample["judge"].copy()
        for field in LABELS:
            value, votes = Counter(data[item_id][field] for data in responses.values()).most_common(1)[0]
            if votes <= len(responses) / 2:
                ties[field] += 1
            elif value is not None:
                labels[field] = value
        if not evaluates_value(labels):
            labels["value_tier"] = None
        if not evaluates_correctness(labels):
            labels["correctness"] = None
        changes[sample["claim_id"]] = labels
    return changes, {field: ties[field] for field in LABELS}


def paper_metrics(by_dialogue):
    score = score_cohort(by_dialogue, list(by_dialogue))
    return {
        "GR": score["evidence_eligible_rate"], "CR": score["cluster_correctness_rates"]["supported"],
        "NVP": score["nvp"], "UVY": score["uvy"], "VWY": score["vwy"], "HVY": score["hvy"],
    }


def hybrid_metrics(by_dialogue, updates):
    """Reuse original equivalence and entailment, keeping newly eligible claims as singletons."""
    n_raw = grounded = adjudicated = supported = 0
    totals = Counter()
    for original_rows in by_dialogue.values():
        n_raw += len(original_rows)
        candidates = defaultdict(list)
        graph = {}
        for original in original_rows:
            row = {**original, **updates.get(original["claim_id"], {})}
            grounded += strict_evidence(row)
            key = row["cluster_id"] or row["claim_id"]
            graph[key] = set(row["subsumed_by"])
            if (row["value_tier"] in VALUE_WEIGHTS and row["evidence_label"] != "E4"
                    and row["citation_support"] != "irrelevant" and row["correctness"] in LABELS["correctness"]):
                candidates[key].append(row)
        below = reachability(graph) if graph else {}
        selected = {}
        for key, members in candidates.items():
            adjudicated += 1
            representative = min(members, key=lambda row: row["claim_idx"])
            supported += representative["correctness"] == "supported"
            eligible = [row for row in members if strict_evidence(row) and row["correctness"] == "supported"]
            if eligible:
                selected[key] = min(eligible, key=lambda row: row["claim_idx"])["value_tier"]
        totals.update(tier for key, tier in selected.items() if not below[key].intersection(selected))
    total = sum(totals.values())
    n_dialogue = len(by_dialogue)
    return {
        "GR": grounded / n_raw, "CR": supported / adjudicated, "NVP": total / n_raw,
        "UVY": total / n_dialogue, "VWY": sum(totals[tier] * w for tier, w in VALUE_WEIGHTS.items()) / n_dialogue,
        "HVY": (totals["V2"] + totals["V3"]) / n_dialogue,
    }


def sample_estimates(manifest, responses):
    sums = defaultdict(Counter)
    sample_counts = Counter()
    for item_id, sample in manifest["records"].items():
        cell = tuple(sample["cell"])
        weight = sample["population"] / sample["sample"]
        ratings = [response[item_id] for response in responses.values()]
        sums[cell]["human_GR"] += weight * (sum(strict_evidence(row) for row in ratings) > len(ratings) / 2)
        sums[cell]["human_claim_support"] += weight * (
            sum(row["correctness"] == "supported" for row in ratings) > len(ratings) / 2
        )
        sample_counts[cell] += 1
    return {
        tuple(source["cell"]): {
            **{key: value / source["population"]
               for key, value in sums[tuple(source["cell"])].items()},
            "n": sample_counts[tuple(source["cell"])],
        } for source in manifest["sources"]
    }


def calculate(dialogues, units, manifest, responses, revisits):
    updates, ties = majority(manifest, responses)
    estimates = sample_estimates(manifest, responses)
    groups = defaultdict(list)
    by_cell = []
    for (dataset, model, method), unit in sorted(units.items()):
        by_dialogue = {did: [] for did in dialogues[dataset]}
        for row in unit["rows"]:
            by_dialogue[row["dialog_id"]].append(row)
        baseline = paper_metrics(by_dialogue)
        if hybrid_metrics(by_dialogue, {}) != baseline:
            raise ValueError(f"Baseline scoring mismatch for {dataset}, {model}, {method}.")
        row = {"dataset": dataset, "model": model, "method": method, "model_only": baseline,
               "human_model_hybrid": hybrid_metrics(by_dialogue, updates),
               "sample_estimates": estimates[(dataset, model, method)]}
        by_cell.append(row)
        groups[(model, method)].append(row)
    summary = [
        {"model": model, "method": method, **{
            key: {metric: mean(row[key][metric] for row in rows) for metric in rows[0][key]}
            for key in ("model_only", "human_model_hybrid", "sample_estimates")
        }} for (model, method), rows in sorted(groups.items())
    ]
    for row in summary:
        # Each score is a dataset macro-average; the sample count is a total.
        row["sample_estimates"]["n"] = sum(item["sample_estimates"]["n"] for item in groups[(row["model"], row["method"])])
    stability = []
    for model in sorted({row["model"] for row in summary}):
        subset = [row for row in summary if row["model"] == model]
        for metric in METRICS:
            first = [row["model_only"][metric] for row in subset]
            second = [row["human_model_hybrid"][metric] for row in subset]
            model_order = sorted(subset, key=lambda row: -row["model_only"][metric])
            hybrid_order = sorted(subset, key=lambda row: -row["human_model_hybrid"][metric])
            stability.append({
                "model": model, "metric": metric, "kendall_tau_b": kendall_tau_b(first, second),
                "model_order": [row["method"] for row in model_order],
                "hybrid_order": [row["method"] for row in hybrid_order],
                "model_leaders": [row["method"] for row in subset if row["model_only"][metric] == max(first)],
                "hybrid_leaders": [row["method"] for row in subset if row["human_model_hybrid"][metric] == max(second)],
            })
    return {
        "questionnaire_id": manifest["questionnaire_id"], "sample_size": manifest["total"],
        "no_majority_by_field": ties, "a_side_edited_after_full": revisits, "dataset_cells": by_cell,
        "dataset_macro_average": summary, "rank_stability": stability,
    }


def render(report):
    lines = [
        "# Lab1 人工复审与方法排名", "",
        "模型列复算论文主表。混合复算用抽中题目的人工多数等级替换原标签，再按证据和价值门控清空下游标签。",
        "等价关系和严格蕴涵沿用原评，原评未入簇且新获资格的命题暂按单项处理。",
        "各指标对三个数据集等权平均。混合排名衡量这次局部换标对主表的影响。",
        "", "## 六项主指标", "",
        "| 模型 | 方法 | 口径 | GR (%) | CR (%) | NVP (%) | UVY | VWY | HVY |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["dataset_macro_average"]:
        for key, name in (("model_only", "模型"), ("human_model_hybrid", "混合")):
            scores = [f"{row[key][metric] * (100 if i < 3 else 1):.2f}" for i, metric in enumerate(METRICS)]
            lines.append("| " + " | ".join([row["model"], row["method"], name, *scores]) + " |")
    lines.extend([
        "", "## 方法排名", "",
        "| 模型 | 指标 | 模型第一 | 混合复算第一 | Kendall τ-b |",
        "| --- | --- | --- | --- | ---: |",
    ])
    for row in report["rank_stability"]:
        tau = "未定义" if row["kendall_tau_b"] is None else f'{row["kendall_tau_b"]:.3f}'
        lines.append("| " + " | ".join([row["model"], row["metric"], "、".join(row["model_leaders"]),
                                       "、".join(row["hybrid_leaders"]), tau]) + " |")
    lines.extend([
        "", "## 仅用人工标签的分层估计", "",
        "按各层总体数与抽样数之比加权，再对三个数据集等权平均。两项均以原始命题为单位。"
        "多数审核员判为 Supported 的命题计入完整支持分子，跳过正确性评估的题目仍保留在原始命题分母。"
        "论文的 CR 以审结簇为分母。",
        "", "| 模型 | 方法 | 人审命题数 | GR (%) | 命题完整支持率 (%) |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for row in report["dataset_macro_average"]:
        est = row["sample_estimates"]
        lines.append(f'| {row["model"]} | {row["method"]} | {est["n"]} | '
                     f'{100 * est["human_GR"]:.2f} | {100 * est["human_claim_support"]:.2f} |')
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    manifest = read_json(HERE / "sampling-manifest.json")
    responses, revisits = load_responses(args.responses, manifest)
    dialogues, units = load_frame()
    _, recreated = make_bundle(dialogues, units, int(manifest["seed"]))
    if manifest != recreated:
        raise ValueError("抽样清单与固定的主表数据或抽样版本不一致。")
    report = calculate(dialogues, units, manifest, responses, revisits)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "rank-comparison.json", report)
    (args.output / "rank-comparison.md").write_text(render(report), encoding="utf-8", newline="\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
