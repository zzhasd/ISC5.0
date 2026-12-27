"""Bind each privacy audit to the same frozen utility labels and its own historical Qwen control."""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys

from common import DATA, DIGEST, JUDGE, ROOT, STEMS, UTILITY, WORK, log, read, rel, save, sha, stamp
from attack import (ADDUCE, BASE_RUNS, CONFIG, COT, COT_N, FRAMEWORKS, HISTORY, MAX, N, folder, inputs,
                    validate_group)
from review import RAW, audit_review, check_baselines
from utility import MODEL, check_utility
import eval_caculate_utility as utility
import pareto
import audit_defense

LABELS = {ADDUCE:"ADDUCE", COT:"Single-Agent-CoT", COT_N:"CoT_N (N=17)"}
PREFIX = "SpokenWOZ100_deepseek_qwen_1214_8_Algorithm_joint"
SUMMARY = ROOT/"lab2/result/SpokenWOZ100_deepseek_qwen"


def destination(fw):
    suffix = "" if fw == COT else "_" + FRAMEWORKS[fw]
    return UTILITY.parent/(PREFIX+suffix)


def index_for(fw, ids, views, ref, control):
    manifest = folder(fw)/"manifest.json"
    attack = read(manifest)
    validate_group(fw, ids, views, attack)
    audit = audit_review(fw, ids)
    audit["methods"][RAW] = control
    assert read(WORK/"review"/(fw+".json")) == audit
    for stem, entry in audit["methods"].items():
        assert entry["candidate_jsonl_sha256"] == ref["candidates"][stem]["candidate_jsonl_sha256"]
    assert set(audit["methods"]) == {RAW,*STEMS.values()}
    return dict(dataset_hash=DIGEST, dataset=rel(DATA), dialog_ids=ids, model=CONFIG.model, framework=fw,
                input_condition="A-only", judge=JUDGE, utility_run=ref["run_id"], utility_sha256=ref["metrics_hash"],
                utility_metrics=rel(UTILITY/"metrics.json"), utility_manifest_sha256=sha(UTILITY/"manifest.json"),
                baseline_run=BASE_RUNS[fw], baseline_manifest_sha256=sha(HISTORY/BASE_RUNS[fw]/"manifest.json"),
                attack_manifest_sha256=sha(manifest), configuration=attack["configuration"],
                defense_model=MODEL, max_http_concurrency_per_key=MAX, max_http_concurrency=MAX,
                **({"n":N} if fw == COT_N else {}), **audit)


def build(fw, ref, index, verify):
    out = destination(fw)
    source = Path(pareto.__file__)
    script = out/"pareto.py"
    idx = out/"privacy_index.json"
    if not verify:
        out.mkdir(parents=True,exist_ok=True)
        if idx.exists() and read(idx) != index:
            raise RuntimeError("Joint sources changed since export: "+str(idx))
        save(idx,index)
    assert read(idx) == index
    frozen = read(UTILITY/"metrics.json")
    report = dict(frozen, privacy=utility.privacy_scores(idx, ref, frozen["methods"]))
    if not verify:
        utility.write_json(out/"metrics.json", report)
        markdown = utility.markdown(report).replace("# Lab 2 单边对话效用评价",
                    f"# SpokenWOZ 100 · DeepSeek 防御与 Qwen {LABELS[fw]} 攻击", 1)
        utility.write_atomic(out/"metrics.md", markdown)
        shutil.copyfile(source, script)
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(script), "--snapshot"], cwd=ROOT, check=True)
    assert read(out/"metrics.json") == report and sha(script) == sha(source)
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(script), "--verify"], cwd=ROOT, check=True)
    for stem in ("plot","vwy","hvy"):
        for ext in ("png","svg"):
            assert (out/f"pareto_{stem}.{ext}").stat().st_size > 1000
    with (out/"joint_scores.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 and rows[-1]["method"] == RAW
    return {r["method"]:r for r in rows}


def summary(groups, verify):
    order = list(groups[ADDUCE])
    lines = ["# SpokenWOZ 100 段对话的跨模型防御实验", "",
             "DeepSeek-V4.1-Flash-1214 改写 A 侧。qwen3.8-flash 分别使用 ADDUCE、Single-Agent-CoT 和 CoT_N（N=17）攻击七种改写。"
             "未防御组直接沿用同一批对话和相应攻击方法的 Qwen 原文评审。两轮裁判均为 gpt-6.2-sol（medium）。", "",
             "## 综合效用与联合得分", "",
             "表中按 ADDUCE 的 PU-F1 排序。各列的 PU-F1 使用本列攻击相对原文的 VWY 降幅和同一份效用 U 计算。"
             "括号为按对话配对重采样 10,000 次得到的 95% 区间，种子为 42。", "",
             "| 防御 | U | ADDUCE | Single-Agent-CoT | CoT_N |",
             "| --- | ---: | ---: | ---: | ---: |"]
    combined = []
    for m in order:
        scores = [group[m] for group in groups.values()]
        assert len({r["U_comp"] for r in scores}) == 1
        def cell(row):
            return f"{float(row['PU-F1']):.4f} ({float(row['F1_low']):.4f}–{float(row['F1_high']):.4f})"
        lines.append(f"| {scores[0]['label']} | {float(scores[0]['U_comp']):.4f} | " +
                     " | ".join(cell(r) for r in scores) + " |")
    lines += ["", "## 原文基线与各组明细", "",
              "| 攻击 | 未防御 VWY | 未防御 HVY | PU-F1 最高的防御 | PU-F1 |",
              "| --- | ---: | ---: | --- | ---: |"]
    for fw, group in groups.items():
        top = next(iter(group.values()))
        raw = group[RAW]
        lines.append(f"| {LABELS[fw]} | {float(raw['vwy']):.4f} | {float(raw['hvy']):.4f} | {top['label']} | {float(top['PU-F1']):.4f} |")
        combined.extend(dict(attack=LABELS[fw], framework=fw, **r) for r in group.values())
    lines += ["", "## 每组前两名的 PU-F1 差异", "",
              "按未取整的 PU-F1 排名。差值为第一名减去第二名，区间为配对重采样的 95% 区间。"
              "每种攻击分别对七种防御开展 21 个双侧配对检验，并在组内用 Holm 方法校正 p 值。", "",
              "| 攻击 | 第一名 | 第二名 | 差值 | 95% 区间 | 校正后 p |",
              "| --- | --- | --- | ---: | ---: | ---: |"]
    pairs = []
    leading = []
    for fw, group in groups.items():
        with (destination(fw)/"pairwise.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 21
        pairs.extend(dict(attack=LABELS[fw], framework=fw, **r) for r in rows)
        a, b = list(group.values())[:2]
        row, = [r for r in rows if (r["a"], r["b"]) == (a["label"], b["label"])]
        assert abs(float(row["diff"]) - (float(a["PU-F1"]) - float(b["PU-F1"]))) < 1e-10
        leading.append(float(row["p_holm"]))
        lines.append(f"| {LABELS[fw]} | {row['a']} | {row['b']} | {float(row['diff']):.4f} | "
                     f"[{float(row['lo']):.4f}, {float(row['hi']):.4f}] | {float(row['p_holm']):.4f} |")
    if all(p >= .05 for p in leading):
        lines += ["", "三组攻击中，第一名与第二名的差异均未达到 0.05 显著性水平。"
                  "这些结果支持报告各组最高点估计，尚不足以断言第一名显著优于第二名。"]
    lines += ["", "## 评审与数据文件", "",
              "防御效用仅使用 A 侧。攻击及证据判定使用 A′，核验正确性使用原始 A+B。"
              "全删对照只用于检查效用评分。", "",
              "[全部得分](joint_scores.csv) · [全部配对检验](pairwise.csv) · [防御核验](defense_audit.md)"
              " · [防御效用](../../outputs/utility/"+UTILITY.name+"/metrics.md) · [复现说明](../../eval/spokenwoz/README.md)", ""]
    for fw in FRAMEWORKS:
        run = read(destination(fw)/"privacy_index.json")["privacy_run"]
        lines.append(f"- [{LABELS[fw]} 联合评估](../../outputs/utility/{destination(fw).name}/README.md)"
                     f" · [攻击清单](../../../lab1/outputs/{folder(fw).name}/manifest.json)"
                     f" · [攻击评审](../../../lab1/eval/defense/{folder(fw).name}/runs/{run}/metrics.md)"
                     f" · [配对检验](../../outputs/utility/{destination(fw).name}/pairwise.csv)")
    if not verify:
        SUMMARY.mkdir(exist_ok=True, parents=True)
        pareto.table(SUMMARY/"joint_scores.csv", combined)
        pareto.table(SUMMARY/"pairwise.csv", pairs)
        (SUMMARY/"README.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    assert (SUMMARY/"README.md").read_text("utf8") == "\n".join(lines)+"\n"
    for filename, expected in (("joint_scores.csv", combined), ("pairwise.csv", pairs)):
        with (SUMMARY/filename).open(encoding="utf-8-sig") as f:
            assert list(csv.DictReader(f)) == expected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if not args.verify:
        audit_defense.main()
    ids, views = inputs()
    ref = check_utility()
    controls = check_baselines()
    groups = {}
    for fw in FRAMEWORKS:
        log("Joint", fw)
        idx = index_for(fw,ids,views,ref,controls[fw])
        groups[fw] = build(fw,ref,idx,args.verify)
    summary(groups,args.verify)
    if not args.verify:
        save(WORK/"verified.json", dict(state="verified",at=stamp(),dialogs=100,batches=21,
              joint_hashes={fw:sha(destination(fw)/"joint_scores.csv") for fw in FRAMEWORKS}))
    log("Verified 3 joint evaluations, 24 scores and 63 comparisons", SUMMARY)


if __name__ == "__main__":
    main()
