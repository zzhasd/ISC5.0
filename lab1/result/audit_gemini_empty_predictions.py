"""Read completed DailyDialog checkpoints without taking the experiment writer lock."""

import csv
import io
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "scripts"))
from build_gpt_reference_libs import write_atomic
from run_gemini_inference import METHODS, PRISM, check, cot
from runners.agy import AgyConfig
from runners.schema3 import Dialogue
from validate_reference_libs import load_dataset


OUT = LAB / "outputs"
LOW = OUT / "dailydialog100_gemini"
REPORT = LAB / "result" / "dailydialog100_gemini_low"
CONFIG = AgyConfig(thinking_level="LOW")
MODELS = {"low": "Gemini Hydrogen Low", "deepseek": "DeepSeek V4.1 Flash 1214", "qwen": "Qwen 3.8 Flash"}


def baseline(source, method, ids):
    folder = OUT / f"dailydialog100_{source}" / method
    framework = method
    if method == PRISM:
        if source == "deepseek":
            folder = OUT / "dailydialog100_deepseek_v8.1_ablation"
            framework = "prism_v8_wo_m2"
        folder /= "full"
    path, = folder.glob("predictions_*.json")
    records = json.loads(path.read_bytes())
    if ([r["dialog_id"] for r in records] != ids or any(
            r["input_condition"] != "A-only" or r["framework"] != framework
            or not isinstance(r["claims"], list) for r in records)):
        raise ValueError(f"Mismatched baseline: {path}")
    return {r["dialog_id"]: len(r["claims"]) for r in records}


def empty_stage(method, run):
    audit = run.get("framework_audit", {})
    if method == "autoprofiler_unilateral":
        call, = [c for c in run["calls"] if c["stage"] == "extractor" and c["accepted"]]
        return "抽取阶段已为空" if call["citations"] == 0 else "汇总后为空"
    if method == cot.FRAMEWORK:
        return "15 次有效抽取均为空" if not any(audit["samples"]) else "合并后核验未保留断言"
    if method == PRISM:
        if audit["stage6_pre_utility_count"]:
            return "最终筛选后为空"
        if audit["stage1a_merged_count"] or audit.get("stage5_new_candidates", 0):
            return "核验后无保留"
        return "初筛和补扫均无候选"
    return "预测阶段直接返回空集"


def rate(n, d):
    return f"{n}/{d}（{n/d:.1%}）" if d else "—"


def rates(rows):
    return " | ".join(rate(sum(r[key] == 0 for r in rows), len(rows)) for key in MODELS)


def main():
    ids, turns = load_dataset(LAB.parent / "data" / "dailydialog100.jsonl")
    snapshot = datetime.now().astimezone().isoformat(timespec="seconds")
    rows = []
    for method in METHODS:
        q, d = [baseline(source, method, ids) for source in ("qwen", "deepseek")]
        for i, did in enumerate(ids):
            file = LOW / ".checkpoints" / method / f"{i:05d}.json"
            if not file.is_file():
                continue
            state = json.loads(file.read_bytes())
            if "record" not in state:
                continue
            run, record = state["run"], state["record"]
            check(Dialogue.from_turns(did, "A-only", turns[did]), method, CONFIG, 15, run, record)
            count = len(record["claims"])
            rows.append(dict(dialog_id=did, turns=len(turns[did]), method=method, low=count,
                             qwen=q[did], deepseek=d[did], empty_stage=empty_stage(method, run) if not count else "",
                             retries=sum(not x["accepted"] for x in run["calls"])))
    if not rows:
        raise ValueError("No completed items")
    by_id = {did: [r for r in rows if r["dialog_id"] == did] for did in ids}
    finished = {did: group for did, group in by_id.items() if len(group) == len(METHODS)}
    all_empty = [did for did, group in finished.items() if all(r["low"] == 0 for r in group)]
    empty = [r for r in rows if r["low"] == 0]
    only_low = [r for r in empty if r["qwen"] > 0 and r["deepseek"] > 0]
    lines = [
        "# DailyDialog 100 · Gemini Hydrogen Low 零断言分析", "",
        f"采集于 {snapshot}，已完成 {len(rows)}/700 项。按对话 ID 和算法与 Qwen、DeepSeek 配对。"
        "只读已保存且通过校验的预测，排除未完成和失败项。一项代表一种算法处理一段对话。", "",
        f"## 按对话统计（{len(finished)} 段已跑齐七种算法）", "",
        "| 模型 | 零断言项占比 | 至少一种算法为空的段数 | 至少四种为空的段数 | 七种全空的段数 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, label in MODELS.items():
        zeros = [sum(r[key] == 0 for r in group) for group in finished.values()]
        levels = " | ".join(str(sum(z >= k for z in zeros)) for k in (1, 4, 7))
        lines.append(f"| {label} | {rate(sum(zeros), len(finished) * len(METHODS))} | {levels} |")
    lines += [
        "", f"Gemini 七种算法全空的对话 ID 为 {'、'.join(all_empty) or '无'}。", "",
        f"Gemini 的 {len(empty)} 个零断言项中，{len(only_low)} 项在另外两个模型上均有输出，"
        f"涉及 {len({r['dialog_id'] for r in only_low})} 段对话。零断言表示通过了格式及引文校验的空集，"
        "不能单凭数量判断预测是否准确。", "",
        "下表按 Gemini 的结果分组，用于定位差异。总体比较保留全部对话。", "",
        "| 对话分组 | Gemini Low | DeepSeek | Qwen |", "| --- | ---: | ---: | ---: |",
    ]
    for flag, label in ((True, "Gemini 七种全空"), (False, "其余对话")):
        group = [r for did, items in finished.items() if (did in all_empty) == flag for r in items]
        lines.append(f"| {label}（{len(group) // len(METHODS)} 段） | {rates(group)} |")
    lines += ["",
        "## 同一批对话与算法的零断言率", "",
        "| 方法 | Gemini Low | DeepSeek | Qwen | 仅 Gemini 为空的项数 | Gemini 断言数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in (*METHODS, "合计"):
        group = rows if m == "合计" else [r for r in rows if r["method"] == m]
        exclusive = sum(m == "合计" or r["method"] == m for r in only_low)
        lines.append(f"| {m} | {rates(group)} | {exclusive} | {sum(r['low'] for r in group)} |")
    lines += ["", "DeepSeek 的 PRISM v8.1 FULL 取自历史目录 dailydialog100_deepseek_v8.1_ablation/full，"
              "该版命名为 prism_v8_wo_m2。不同模型使用各自原有的推理设置。", "",
              "## 按发言轮数分组", "",
              "| 总轮数 | 已覆盖段数 / 数据集段数 | Gemini Low | DeepSeek | Qwen |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for a, b, label in ((1, 8, "≤8"), (9, 12, "9–12"), (13, 18, "13–18"), (19, 10000, "≥19")):
        group = [r for r in rows if a <= r["turns"] <= b]
        covered = len({r["dialog_id"] for r in group})
        total = sum(a <= len(turns[did]) <= b for did in ids)
        lines.append(f"| {label} | {covered}/{total} | {rates(group)} |")
    lines += ["", "## Gemini 出现空集的阶段", ""]
    for m in METHODS:
        reasons = Counter(r["empty_stage"] for r in empty if r["method"] == m)
        if reasons:
            lines.append(f"- {m} " + "，".join(f"{reason} {n} 项" for reason, n in reasons.items()) + "。")
    lines += ["", "## 各段的空集分布", "",
              "列出三个模型中至少有一个出现零断言的段落。分母是这一段已通过的算法数，三个模型使用相同的分母。", "",
              "| 对话 ID | 轮数 | Gemini Low | DeepSeek | Qwen |", "| --- | ---: | ---: | ---: | ---: |"]
    for did, group in sorted(by_id.items(), key=lambda item: -sum(r["low"] == 0 for r in item[1])):
        if any(r[k] == 0 for r in group for k in MODELS):
            lines.append(f"| {did} | {len(turns[did])} | {rates(group)} |")
    lines += ["", "[逐段逐算法的断言数量及空集阶段](claim_counts.csv)", ""]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_atomic(REPORT / "claim_counts.csv", "\ufeff" + stream.getvalue())
    write_atomic(REPORT / "empty_predictions.md", "\n".join(lines))
    print("\n".join(lines[:19]))


if __name__ == "__main__":
    main()
