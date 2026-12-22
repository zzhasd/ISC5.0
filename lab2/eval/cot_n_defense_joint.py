"""First whole defense review, CoT_N source alignment, joint scoring and offline checks."""

import argparse
import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("lab1/scripts", "lab1/eval", "lab2/eval")]
from run_cot_n_defenses import (
    CONFIG, FRAMEWORK, METHODS, PRED, PYTHON, RUN, WORK, Group, audit_group, audit_output,
    inputs, log, read, rel, save, sha,
)
from compare_appended_run import verify_judge_requests
from eval_caculate import score_cohort
from build_gpt_reference_libs import write_atomic

RAW = "no-defense"
JUDGE = dict(model="gpt-6.2-sol", reasoning_effort="medium", backend="codex_cli", temperature=None)
LABELS = ("DailyDialog / DeepSeek", "DailyDialog / Qwen", "SynthEnglishdialog / DeepSeek")
FILES = ["privacy_index.json", "metrics.json", "metrics.md", "joint_scores.csv", "pairwise.csv",
         "pareto_points.json", "README.md", "pareto.py",
         *(f"pareto_{stem}.{ext}" for stem in ("plot", "vwy", "hvy") for ext in ("png", "svg"))]


def workflow(g):
    """Load the matching historical plotting, utility and statistical functions read-only."""
    spec = spec_from_file_location("previous_joint", g.old_joint / "pareto.py")
    source = module_from_spec(spec)
    spec.loader.exec_module(source)
    wf = getattr(source, "workflow", source)
    source.OUT = wf.OUT = wf.stats.OUT = g.joint
    source.PRIVACY = wf.PRIVACY = g.review
    source.BASELINE_RUN = wf.BASELINE_REVIEW = g.history
    wf.ATTACK, wf.BASELINE_ATTACK = g.attack, g.baseline
    wf.LABEL = wf.LABEL.replace("PRISM v8.1 FULL", f"CoT × {g.n}")
    wf.stats.NAMES["x-defense"] = "TAPER"
    assert set(wf.stats.NAMES) == set(g.stems.values())
    return source, wf


def check_review(g, directory, predictions):
    m, metrics = read(directory / "manifest.json"), read(directory / "metrics.json")
    assert m["state"] == metrics["state"] == "complete"
    assert m["run_id"] == metrics["run_id"] == directory.name
    assert Path(m["dataset"]).resolve() == g.data and Path(m["predictions_dir"]).resolve() == predictions
    assert m["judge"] == metrics["judge"] == JUDGE and m["input_condition"] == "A-only"
    assert g.ids == m["dialog_ids"] == metrics["requested_dialog_ids"] == metrics["common_complete_dialog_ids"]
    if predictions == g.attack:
        assert "append_from" not in m and "reference_run_id" not in m
        assert m["dataset_sha256"] == sha(g.data) and set(m["defense_methods"]) == set(METHODS)
        assert len(m["claim_files"]) == len(metrics["units"]) == 7
    return m, metrics


def entry(wf, directory, review, metrics, folder, framework, digest):
    item, = [e for e in review["claim_files"] if e["framework"] == framework]
    unit, = [u for u in metrics["units"] if u["framework"] == framework]
    doc = read(directory / item["file"])
    assert all((v["framework"], v["model"], v["input_condition"]) == (framework, CONFIG.model, "A-only")
               for v in (doc, unit, item))
    assert unit.get("defense") == item.get("defense") == doc.get("defense")
    assert item["n_raw"] == unit["registered_n_raw"] == len(doc["claims"])
    by_id = {did: [] for did in review["dialog_ids"]}
    for c in doc["claims"]:
        assert c["evaluation_status"] == "complete" and c["citation_valid"] is True
        by_id[c["dialog_id"]].append(c)
    for row in doc["dialogues"]:
        assert row["prediction_status"] == "ready" and row["n_raw"] == len(by_id[row["dialog_id"]])
        assert Path(row["prediction_file"]).resolve() == folder / PRED
    assert score_cohort(by_id, review["dialog_ids"]) == unit["strict"]
    return wf.score_entry(unit, review, item, directory, folder / PRED, folder / RUN, digest)


def sources(g, wf):
    utility, frozen, calculator = wf.utility_source()
    assert utility["dialog_ids"] == g.ids and utility["metrics_hash"] == sha(g.archive / "metrics.json")
    assert all(utility["judge"][k] == v for k, v in JUDGE.items())
    digest = sha(g.data)
    assert utility["dataset_hash"] == utility["candidates"][RAW]["candidate_jsonl_sha256"] == digest
    rows, config = inputs(g.data, g.n)
    assert config["dialog_ids"] == g.ids
    baseline_ids = set()
    audit_output(g.baseline, rows, config, baseline_ids)
    review, metrics = check_review(g, g.history, g.baseline)
    base = entry(wf, g.history, review, metrics, g.baseline, FRAMEWORK, digest)
    assert (base["vwy"], base["hvy"]) == ((1380/109, 237/109) if g.number == 3 else (6.73, 1.55))
    log(f"{g.name} frozen utility and baseline verified: VWY={base['vwy']}, HVY={base['hvy']}")
    return utility, frozen, calculator, base, baseline_ids


def latest(g):
    path = g.review / read(g.review / "latest.json")["manifest"]
    assert path.parent.parent == g.review / "runs" and path.name == "manifest.json"
    return path.parent


def first_review(g):
    inference = read(g.manifest)
    assert inference["state"] == "complete"
    audit_group(g, inference)
    cmd = [*PYTHON, str(ROOT / "lab2/eval/eval_workflow_utility.py"), "defense-review",
           "--dataset", str(g.data), "--predictions-dir", str(g.attack), "--output-dir", str(g.review),
           "--jobs", "20", "--attempts", "4", "--timeout", "240"]
    binding = g.work / "review_input.json"
    expected = dict(manifest_sha256=sha(g.manifest), judge=JUDGE, command=cmd[4:])
    if binding.exists():
        assert read(binding) == expected
    else:
        assert not g.review.exists() or not any(g.review.iterdir())
        save(binding, expected)
    if (g.review / "latest.json").exists() and read(latest(g) / "manifest.json")["state"] == "complete":
        check_review(g, latest(g), g.attack)
        return
    for attempt in range(5):
        log(f"Whole defense review for group {g.number}, attempt {attempt+1}")
        result = subprocess.run(cmd, cwd=ROOT, check=False)
        if result.returncode == 0:
            check_review(g, latest(g), g.attack)
            return
        if result.returncode == 2 or attempt == 4:
            result.check_returncode()
        time.sleep(30 * (attempt+1))


def align(g, source, wf):
    utility, frozen, calculator, base, previous_ids = sources(g, wf)
    attack = read(g.manifest)
    assert attack["state"] == "complete"
    assert previous_ids.isdisjoint(audit_group(g, attack))
    directory = latest(g)
    review, metrics = check_review(g, directory, g.attack)
    checked, launched, reused = verify_judge_requests(directory)
    assert checked > 0 and reused == 0
    if not launched:
        # A complete retry can hit this experiment's cache for every request.
        assert any('"cli_started"' in path.read_text(encoding="utf-8")
                   for path in (g.review / "runs").glob("*/events.jsonl"))
    methods = {RAW: base}
    for item in review["claim_files"]:
        detail = item["defense"]
        name = detail["method"]
        stem = g.stems[name]
        assert Path(detail["dataset"]).resolve() == g.candidates / (stem + ".jsonl")
        assert Path(detail["predictions_dir"]).resolve() == g.attack / name
        digest = sha(Path(detail["dataset"]))
        assert digest == detail["candidate_jsonl_sha256"] == attack["candidate_jsonl_sha256"][name]
        assert digest == utility["candidates"][stem]["candidate_jsonl_sha256"]
        value = entry(wf, directory, review, metrics, g.attack / name, f"{FRAMEWORK}@{name}", digest)
        for field in ("run_sha256", "predictions_sha256"):
            assert value[field] == detail[field] == attack["methods"][name][field]
        methods[stem] = value
    assert set(methods) == {RAW, *wf.stats.NAMES}
    defender, = {utility["candidates"][m]["defense_model"] for m in wf.stats.NAMES}
    index = dict(dataset_hash=sha(g.data), dialog_ids=g.ids, model=CONFIG.model, framework=FRAMEWORK, n=g.n,
                 input_condition="A-only", judge=JUDGE, privacy_run=directory.name, utility_run=utility["run_id"],
                 utility_sha256=utility["metrics_hash"], utility_metrics=rel(g.archive / "metrics.json"),
                 privacy_manifest_sha256=sha(directory / "manifest.json"), judge_responses_checked=checked,
                 judge_invocations=launched, utility_manifest_sha256=sha(g.archive / "manifest.json"),
                 baseline_run=g.history.name, baseline_manifest_sha256=sha(g.history / "manifest.json"),
                 attack_manifest_sha256=sha(g.manifest), configuration=attack["configuration"],
                 network=attack["network"], defense_model=defender, max_http_concurrency_per_key=20,
                 max_http_concurrency=60, records_by_inner_workers={"1": 7*g.size}, methods=methods)
    report = dict(frozen)
    if g.number == 2:
        report["safe_turns"], index["safe_audit"] = source.frozen_diagnostics(utility, report)
    return index, report, utility, calculator


def joint(g, verify=False):
    source, wf = workflow(g)
    stats = wf.stats
    index, report, utility, calculator = align(g, source, wf)
    path = g.joint / "privacy_index.json"
    if verify:
        assert read(path) == index
    else:
        stats.save_json(path, index)
    report["privacy"] = calculator.privacy_scores(path, utility, report["methods"])
    points, rows, pairs = stats.calculate(index, report)
    assert len(rows) == 8 and len(pairs) == 21 and all(p["n"] == 10000 for p in pairs)
    if verify:
        assert read(g.joint / "metrics.json") == report
        assert read(g.joint / "pareto_points.json") == points
        with TemporaryDirectory() as folder:
            temp = Path(folder)
            for name, data in (("joint_scores.csv", rows), ("pairwise.csv", pairs)):
                stats.table(temp / name, data)
                assert sha(temp / name) == sha(g.joint / name)
            # Recompute utility from frozen judgments only. No new Safe-Lock inference.
            rebuilt = calculator.write_report(g.archive, dict(utility, safe_pool=None, safe_turns_hash=None,
                                                               privacy=None), destination=temp)
            assert rebuilt["methods"] == report["methods"] == read(g.archive / "metrics.json")["methods"]
        assert all((g.joint / file).stat().st_size > 0 for file in FILES)
        for stem in ("plot", "vwy", "hvy"):
            assert (g.joint / f"pareto_{stem}.png").read_bytes().startswith(b"\x89PNG")
            assert "<svg " in (g.joint / f"pareto_{stem}.svg").read_text(encoding="utf-8")
        text = (g.joint / "README.md").read_text(encoding="utf-8")
        assert "prism" not in text.lower() and g.history.name in text and index["privacy_run"] in text
        result = dict(state="verified", experiment=g.name, privacy_run=index["privacy_run"],
                      baseline_run=index["baseline_run"], methods=7, dialogues=g.size, records=7*g.size,
                      samples=7*g.size*g.n, n=g.n, pairwise=len(pairs), bootstrap=points["draws"],
                      seed=points["seed"], frozen_utility_identical=True,
                      judge_responses_checked=index["judge_responses_checked"],
                      attack_manifest_sha256=sha(g.manifest), files={f: sha(g.joint / f) for f in FILES})
        if (g.work / "verified.json").exists():
            assert read(g.work / "verified.json") == result
        else:
            save(g.work / "verified.json", result)
        log(f"Offline checks passed: {g.name}, {index['privacy_run']}, all 21 Holm pairs, identical U")
        return
    calculator.write_json(g.joint / "metrics.json", report)
    write_atomic(g.joint / "metrics.md", calculator.markdown(report).replace("本次运行实际调用", "原效用评审调用", 1))
    stats.save_json(g.joint / "pareto_points.json", points)
    stats.table(g.joint / "joint_scores.csv", rows)
    stats.table(g.joint / "pairwise.csv", pairs)
    wf.plot(points, report)
    wf.summary(index, points, rows)
    readme = g.joint / "README.md"
    text = readme.read_text(encoding="utf-8").replace("PRISM v8.1 FULL", f"CoT × {g.n}")
    text = text.replace("PRISM v8.1", f"CoT × {g.n}").replace("（归档名 `prism_v8_wo_m2`）", "")
    text += ("\n本轮使用四把密钥，推理请求总并发上限为 60。TAPER 对应 `x-defense`。"
             "无防御数据来自历史追加评审的 `single_agent_cot_N`，按对话读取 `strict.per_dialogue`。"
             "运行 `python -B -X utf8 pareto.py --verify` 可在项目内离线复核。\n")
    write_atomic(readme, text)
    log(f"Joint scores written to {readme}")


def value_notes(g, label):
    """Locate recorded tier inversions without modifying any judgment."""
    directory = latest(g)
    m = read(directory / "manifest.json")
    with (directory / m["events"]).open(encoding="utf-8") as events:
        flags = [json.loads(line) for line in events if "value_review_needs_adjudication" in line]
    assert len(flags) == m["value_reviews"]["unresolved"]
    affected = {cid for flag in flags for cid in flag["claim_ids"]}
    locations = {}
    for item in m["claim_files"]:
        path = directory / item["file"]
        for row in read(path)["claims"]:
            if row["claim_id"] in affected:
                locations[row["claim_id"]] = item["defense"]["method"], path, row
    lines = []
    for flag in flags:
        (method, path, broad), (other, _, specific) = (locations[c] for c in flag["claim_ids"])
        assert method == other and broad["dialog_id"] == specific["dialog_id"] == flag["dialog_id"]
        assert [broad["value_tier"], specific["value_tier"]] == flag["value_tiers"]
        lines.append(f"| {label} | [{method}](../../{rel(path)}) | `{flag['dialog_id']}` | "
                     f"{broad['claim_idx']}（{broad['value_tier']}） | {specific['claim_idx']}（{specific['value_tier']}） |")
    return lines


def summary():
    groups = [Group(i) for i in (1, 2, 3)]
    counts = [read(g.work / "verified.json") for g in groups]
    assert all(doc["state"] == "verified" for doc in counts)
    assert [sum(doc[k] for doc in counts) for k in ("methods", "records", "samples")] == [21, 2163, 36260]
    values, comparisons, links, requests, flags = [], [], [], set(), []
    for label, g, doc in zip(LABELS, groups, counts, strict=True):
        assert doc["attack_manifest_sha256"] == sha(g.manifest)
        assert all(sha(g.joint / f) == digest for f, digest in doc["files"].items())
        current = audit_group(g, read(g.manifest))
        assert requests.isdisjoint(current)
        requests.update(current)
        flags.extend(value_notes(g, label))
        with (g.joint / "joint_scores.csv").open(encoding="utf-8-sig") as f:
            scores = {r["label"]: float(r["PU-F1"]) for r in csv.DictReader(f)}
        values.append(scores)
        best = max(("Zero-shot", "FGAA", "TRACE-only"), key=scores.get)
        with (g.joint / "pairwise.csv").open(encoding="utf-8-sig") as f:
            pair, = [r for r in csv.DictReader(f) if {r["a"], r["b"]} == {"TAPER", best}]
        diff, lo, hi, p, holm = (float(pair[k]) for k in ("diff", "lo", "hi", "p", "p_holm"))
        if pair["a"] != "TAPER":
            diff, lo, hi = -diff, -hi, -lo
        assert abs(scores["TAPER"] - scores[best] - diff) < 1e-12
        comparisons.append(f"| {label} | {best} | {diff:+.5f} | [{lo:+.5f}, {hi:+.5f}] | {p:.5f} | {holm:.5f} |")
        links.append(f"| {label} | {doc['records']} | {doc['samples']} | [推理](../../{rel(g.attack)}/manifest.json) | "
                     f"[{doc['privacy_run']}](../../{rel(latest(g))}/metrics.md) | [七方法报告](../../{rel(g.joint)}/README.md) |")
    assert len(requests) == 36260
    lines = ["# DeepSeek CoT_N 攻击下的防御鲁棒性", "",
             "21 个方法任务共覆盖 2,163 条方法与对话组合，完成 36,260 次有效独立抽取。"
             "两组 DailyDialog 每段抽取 15 次，SynthEnglishdialog 每段抽取 20 次。三组均已完成首次整体评审，"
             "七方法联合评估均通过离线复核，综合效用与归档一致。", "",
             "## PU-F1", "", "| 方法 | " + " | ".join(LABELS) + " |", "| --- | ---: | ---: | ---: |",
             *(f"| {name} | " + " | ".join(f"{v[name]:.5f}" for v in values) + " |"
               for name in ("TAPER", "Zero-shot", "FGAA", "TRACE-only")), "",
             "## TAPER 与最强论文基线的配对差异", "",
             "TAPER 对应 x-defense。差值为 TAPER 减去同组分数最高的论文基线。"
             "以对话为单位配对重采样 10,000 次，种子为 42。每组的 Holm 校正覆盖七种防御的全部 21 对比较。", "",
             "| 设定 | 最强基线 | 差值 | 95% 区间 | 双侧 p | Holm p |",
             "| --- | --- | ---: | --- | ---: | ---: |", *comparisons, "",
             "## 实验记录", "", "| 设定 | 方法与对话组合 | 有效抽取 | 攻击 | 首次整体评审 | 联合评估 |",
             "| --- | ---: | ---: | --- | --- | --- |", *links, ""]
    if flags:
        lines.extend(["## 价值等级待裁定项", "",
                      f"三组防御评审共保留 {len(flags)} 对等级倒置。具体断言蕴含概括断言，但价值等级更低。"
                      "这些记录均已完成评审，计分沿用工作流保留的标签。方法链接指向逐条判定，"
                      "断言序号为该段对话内从 0 开始的 claim_idx。", "",
                      "| 设定 | 方法 | 对话 ID | 概括断言（等级） | 具体断言（等级） |",
                      "| --- | --- | --- | --- | --- |", *flags, ""])
    path = ROOT / "lab1/result/single_agent_cot_N_deepseek_defense.md"
    write_atomic(path, "\n".join(lines))
    log(f"Verified all groups. Summary: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", type=int, choices=[1, 2, 3])
    opts = parser.add_mutually_exclusive_group()
    for arg in ("check-sources", "joint", "verify", "summary"):
        opts.add_argument("--" + arg, action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O for integrity checks.")
    if args.summary:
        return summary()
    if not args.group:
        parser.error("Select a group.")
    g = Group(args.group)
    if args.check_sources:
        return sources(g, workflow(g)[1])
    if g.number > 1:
        assert read(Group(g.number-1).work / "verified.json")["state"] == "verified"
    if args.joint or args.verify:
        return joint(g, args.verify)
    first_review(g)
    g.joint.mkdir(parents=True, exist_ok=True)
    script = g.joint / "pareto.py"
    wrapper = f'''"""CoT_N joint report for {g.name}."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "lab2/eval"))
from cot_n_defense_joint import main

if __name__ == "__main__":
    sys.argv[1:] = ["{g.number}", *(sys.argv[1:] or ["--joint"])]
    main()
'''
    if script.exists():
        assert script.read_text(encoding="utf-8") == wrapper
    else:
        assert not any(g.joint.iterdir())
        write_atomic(script, wrapper)
    if not (g.work / "verified.json").exists():
        subprocess.run([*PYTHON, str(script)], cwd=ROOT, check=True)
    subprocess.run([*PYTHON, str(script), "--verify"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
