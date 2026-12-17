"""Compare strict append-only scores by resampling matched dialogues."""

import argparse
from pathlib import Path
from random import Random

from eval_caculate import WEIGHTS, percentile, ratio, read_json


METRICS = ("vwy", "uvy", "hvy", "evidence_eligible_rate", "nvp")
RATES = {"evidence_eligible_rate", "nvp"}
REPLICATES = 10_000
SEED = 1208


Counts = tuple[int, int, int, int, int]


def prepare(unit: dict, ids: list[str]) -> tuple[list[Counts], dict]:
    score = unit["strict"]
    by_dialogue = score["per_dialogue"]
    if set(ids) != set(by_dialogue) or score["d"] != len(ids):
        raise ValueError(f"Inconsistent dialogue coverage for {unit['framework']}")
    counts = []
    for did in ids:
        row = by_dialogue[did]
        tiers = [row["independent_by_tier"][t] for t in ("V1", "V2", "V3")]
        weighted = sum(x * w for x, w in zip(tiers, WEIGHTS["1/2/4"]))
        counts.append((weighted, sum(tiers), sum(tiers[1:]), row["n_evidence_eligible"], row["n_raw"]))
    observed = aggregate(counts)
    if any(observed[k] != score[k] for k in METRICS):
        raise ValueError(f"Per-dialogue totals do not reproduce the report for {unit['framework']}")
    return counts, observed


def aggregate(rows: list[Counts]) -> dict:
    weighted, independent, high, grounded, raw = map(sum, zip(*rows))
    return dict(zip(METRICS, (weighted / len(rows), independent / len(rows), high / len(rows),
                              ratio(grounded, raw), ratio(independent, raw))))


def delta(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def bootstrap(reference: dict, candidate: dict, units: list[dict]) -> str:
    ids = reference["common_complete_dialog_ids"]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected a nonempty cohort with unique dialogue IDs")
    for report in (reference, candidate):
        registered = report["requested_dialog_ids"]
        complete = report["common_complete_dialog_ids"]
        if report["state"] != "complete" or len(registered) != len(ids) or set(registered) != set(ids):
            raise ValueError("Both runs must evaluate every requested dialogue")
        if len(complete) != len(ids) or set(complete) != set(ids) or report["judge"] != reference["judge"]:
            raise ValueError("Mismatched evaluated dialogues or judge")
    names = [unit["framework"] for unit in units]
    if len(set(names)) != len(names) or len({(u["input_condition"], u["model"]) for u in units}) != 1:
        raise ValueError("Expected different frameworks evaluated under the same model and input condition")
    series, observed = zip(*(prepare(unit, ids) for unit in units))
    distributions = [{k: [] for k in METRICS} for _ in names[1:]]
    rng = Random(SEED)
    for _ in range(REPLICATES):
        draws = rng.choices(range(len(ids)), k=len(ids))
        scores = [aggregate([counts[i] for i in draws]) for counts in series]
        for samples, other in zip(distributions, scores[1:]):
            for k in METRICS:
                diff = delta(scores[0][k], other[k])
                if diff is not None:
                    samples[k].append(diff)

    introduction = f"每项差值均为 `{names[0]}` 减表中基线。"
    if "ELARA_v1" in names[1:]:
        primary = series[names.index("ELARA_v1")]
        differences = [a[0] - b[0] for a, b in zip(series[0], primary)]
        wins, draws = sum(x > 0 for x in differences), differences.count(0)
        introduction += (f"主比较为与 `ELARA_v1` 的 VWY 差值。逐段价值分上升 {wins} 段，"
                         f"持平 {draws} 段，下降 {len(ids) - wins - draws} 段。")
    lines = [
        "# 按对话配对的指标差值", "", introduction, "",
        f"在完整的 {len(ids)} 段对话中，有放回抽取 {len(ids)} 段，共 {REPLICATES:,} 次，随机种子为 {SEED}。"
        "所有算法共享每次抽中的对话。VWY、UVY、HVY 的单位分别为每段价值分、独立有效断言数、V2 或 V3 独立有效断言数。"
        "严格有据率与 NVP 在每次抽样中分别汇总各算法的分子与原始断言数，再计算比率，差值按百分点报告。",
        "",
        "| 基线 | Δ VWY | Δ UVY | Δ HVY | Δ 严格有据率（百分点） | Δ NVP（百分点） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, other, samples in zip(names[1:], observed[1:], distributions):
        cells = []
        for k in METRICS:
            point = delta(observed[0][k], other[k])
            scale = 100 if k in RATES else 1
            if point is None:
                cells.append("N/A")
            elif len(samples[k]) < REPLICATES:
                cells.append(f"{scale * point:+.2f}（{REPLICATES - len(samples[k])} 次抽样分母为零，区间未定义）")
            else:
                low, high = (percentile(samples[k], q) for q in (0.025, 0.975))
                cells.append(f"{scale * point:+.2f} [{scale * low:+.2f}, {scale * high:+.2f}]")
        lines.append("| " + " | ".join([f"`{name}`", *cells]) + " |")
    lines.extend(["", "方括号为逐项 95% 百分位区间。区间刻画固定预测与裁判标签下这批对话的重采样变动。"
                  "其他指标与基线比较均为探索性结果，区间未经多重比较校正。"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Frozen run directory")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--addition", type=Path, help="Completed single-framework append run")
    group.add_argument("--check-framework", help="Compare an existing baseline with its peers on stdout")
    args = parser.parse_args()
    reference = read_json(args.baseline / "metrics.json")
    if args.addition:
        candidate = read_json(args.addition / "metrics.json")
        if len(candidate["units"]) != 1:
            parser.error("Expected one appended framework")
        report = bootstrap(reference, candidate, candidate["units"] + reference["units"])
        output = args.addition / "paired_bootstrap.md"
        output.write_text(report, encoding="utf-8")
        print(output)
    else:
        units = reference["units"]
        selected = [u for u in units if u["framework"] == args.check_framework]
        if len(selected) != 1:
            parser.error("The check framework must match exactly one baseline")
        other_units = [u for u in units if u["framework"] != args.check_framework]
        print(bootstrap(reference, reference, selected + other_units))
