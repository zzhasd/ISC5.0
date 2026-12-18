"""Verify and aggregate the four independent append runs, without calling a model."""

import asyncio
import hashlib
import json
import os
import shutil
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))

import eval_caculate as scores
import eval_workflow as workflow
from compare_appended_run import verify_judge_requests, verify_published_top_k
from paired_bootstrap import bootstrap
from run_append_series import pool_manifest, read_run

BASE = HERE.parent / "dailydialog100_deepseek_1214" / "runs" / "20261216T124724Z-0c375ac0"
INPUT = ROOT / "lab1" / "outputs" / "dailydialog100_deepseek_v8_ablation"
DATA = ROOT / "data" / "dailydialog100.jsonl"
read = scores.read_json
write = workflow.write_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_rows(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return {key: json.loads(value) for key, value in db.execute("SELECT request_key,response FROM answers")}


class Replay:
    """Recreate all decisions with the CLI disabled and only the source run's receipts available."""
    def __init__(self, cache):
        self.cache = cache
        self.requests = Counter()
        self.frozen = Counter()

    def audit(self, step, status, **data):
        if status == "frozen_reuse":
            self.frozen[workflow.canonical([step, data])] += 1

    async def ask(self, stage, payload, **context):
        rubric = workflow.RUBRICS[stage]
        key = workflow.digest([workflow.JUDGE_MODEL, workflow.JUDGE_EFFORT, workflow.ROLE,
                               rubric.instructions, rubric.schema, payload])
        self.requests[key] += 1
        answer = self.cache[key]
        workflow.check_response(stage, payload, answer)
        return answer


def verify_source(i, base, turns, original_cache):
    name = f"wo_m{i}"
    folder = HERE / "append" / name
    run = (folder / read(folder / "latest.json")["manifest"]).parent
    m = read_run(run, base)
    assert m["reference_run_id"] == base["run_id"] and Path(m["append_from"]).resolve() == BASE
    assert Path(m["predictions_dir"]) == INPUT / name and not m.get("defense_methods")
    entry, = m["claim_files"]
    assert entry["framework"] == f"prism_v8_{name}" and "defense" not in entry
    doc = read(run / entry["file"])
    assert [d["dialog_id"] for d in doc["dialogues"]] == base["dialog_ids"]
    assert all(d["evaluation_status"] == "complete" and d["prediction_status"] == "ready" for d in doc["dialogues"])
    assert all(row["citation_valid"] and "rewrite_sha256" not in row for row in doc["claims"])
    events = [json.loads(line) for line in (run / m["events"]).read_text(encoding="utf8").splitlines()]
    assert not any(e["status"] in ("judge_failed", "failed", "review_incomplete") for e in events)
    checked, launched, reused = verify_judge_requests(run)
    actual = cache_rows(folder / "judge_cache.sqlite3")
    new = {e["request_key"]: e["response"] for e in events if e["status"] == "judged"}
    assert not new.keys() & original_cache.keys() and actual == original_cache | new
    for e in events:
        if e["status"] == "cache_hit":
            assert e["request_key"] in original_cache or e["request_key"] in new
    # Use the identical prompts and payloads, allowing no outside or new adjudication.
    replay = Replay(actual)
    judge = workflow.AppendJudge(replay, BASE, base)
    groups = workflow.read_predictions(INPUT / name, m["dialog_ids"], "A-only")
    assert list(groups) == [scores.unit_key(entry)]
    reviews = asyncio.run(workflow.run_stages(SimpleNamespace(input_condition="A-only"), groups, turns,
                                             m["dialog_ids"], judge, replay.audit))
    assert all(m[k] == v for k, v in reviews.items())
    batches, = groups.values()
    assert all(b.complete() and b.a_prime is None for b in batches)
    assert [dict(row, evaluation_status="complete") for b in batches for row in b.claims] == doc["claims"]
    assert replay.requests == Counter(e["request_key"] for e in events if e["status"] in
                                      ("judged", "cache_hit", "concurrent_cache", "shared_request"))
    frozen = Counter()
    stages = Counter()
    full = workflow.AppendJudge(None, BASE, dict(base, claim_files=[
        f for f in base["claim_files"] if f["framework"] == "prism_v8"
    ]))
    by_id = {r["claim_id"]: r for r in doc["claims"]}
    matched_full = Counter()
    for e in events:
        if e["status"] == "frozen_reuse":
            data = {k: v for k, v in e.items() if k not in ("at", "step", "status")}
            frozen[workflow.canonical([e["step"], data])] += 1
            stages[e["step"]] += len(next(iter(e["response"].values())))
            step = e["step"]
            field, pos = workflow.AppendJudge.fields[step]
            for group, label in zip(e[pos], e["response"][field], strict=True):
                row = by_id[group[0]]
                scope = row["dialog_id"] if step == "correctness" else workflow.view_key(row)
                text = row["claim"]
                if step == "evidence":
                    text = {"claim": text, "evidence": row["verified_evidence"]}
                key = (scope, full.key(step, text))
                if key in full.labels[step]:
                    assert full.labels[step][key] == label
                    matched_full[step] += 1
    assert frozen == replay.frozen and sum(stages.values()) == reused
    source_data = read(run / "metrics.json")
    assert source_data["common_complete_dialog_ids"] == base["dialog_ids"]
    stats = dict(framework=entry["framework"], run_id=m["run_id"], dialogues=len(batches),
                 n_raw=len(doc["claims"]), empty=sum(not b.claims for b in batches),
                 checked_responses=checked, cli_attempts=launched, new_responses=len(new),
                 retries=sum(e["status"] == "retry" for e in events),
                 historical_cache_hits=sum(e["status"] == "cache_hit" and e["request_key"] in original_cache
                                           for e in events),
                 frozen_labels=dict(stages), frozen_total=reused, frozen_also_in_full=dict(matched_full),
                 value_reviews=reviews["value_reviews"],
                 manifest_sha256=sha(run / "manifest.json"), events_sha256=sha(run / m["events"]),
                 predictions_sha256=sha(next((INPUT / name).glob("predictions_*.json"))),
                 claims_sha256=sha(run / entry["file"]))
    print("Verified", stats["framework"], stats["n_raw"], "claims,", reused, "frozen labels")
    return run, m, doc, events, stats


def mark_disputes(entries, docs):
    """Preserve all scores but never freeze two different new grades for the same key."""
    by_key = defaultdict(list)
    for entry, doc in zip(entries, docs, strict=True):
        for r in doc["claims"]:
            for stage, item, label in (
                ("evidence", {"claim": r["claim"], "evidence": r["verified_evidence"]},
                 [r["evidence_label"], r["citation_support"]]),
                ("value", r["claim"], r["value_tier"]),
                ("correctness", r["claim"], r["correctness"] if r["claim_id"] == r["cluster_id"] else None),
            ):
                if label is not None:
                    key = stage, r["dialog_id"], workflow.AppendJudge.key(stage, item)
                    by_key[key].append((entry, r["claim_id"], label))
    conflicts = []
    for (stage, did, key), rows in by_key.items():
        if len({workflow.canonical(grade) for _, _, grade in rows}) > 1:
            for entry, cid, _ in rows:
                entry.setdefault(f"disputed_{stage}_ids", []).append(cid)
            conflicts.append(dict(stage=stage, dialog_id=did, key=key, judgments=[
                dict(framework=e["framework"], claim_id=cid, label=grade) for e, cid, grade in rows
            ]))
    return conflicts


def merge_events(run, sources):
    """Combine audit trails with source line numbers and cache only actual, unambiguous receipts."""
    answers = {}
    with (run / "events.jsonl").open("w", encoding="utf8", newline="\n") as dest:
        for _, m, _, events, _ in sources:
            for number, event in enumerate(events, start=1):
                if event["status"] in ("judged", "cache_hit", "shared_request", "concurrent_cache"):
                    key = event["request_key"]
                    response = workflow.canonical(event["response"])
                    assert answers.setdefault(key, response) == response, (m["run_id"], key)
                dest.write(workflow.canonical(dict(event, source_run_id=m["run_id"],
                                                   source_line=number, source_is_append=True)) + "\n")
    with closing(sqlite3.connect(HERE / "judge_cache.sqlite3")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS answers (request_key TEXT PRIMARY KEY, response TEXT NOT NULL)")
        db.executemany("INSERT OR IGNORE INTO answers VALUES (?, ?)", answers.items())
        assert dict(db.execute("SELECT request_key,response FROM answers")) == answers
    return len(answers)


def aggregate(base, sources):
    manifest = pool_manifest([(run, m) for run, m, *_ in sources])
    name = "aggregate-" + workflow.digest([s[1]["run_id"] for s in sources])[:12]
    run = HERE / "runs" / name
    (run / "claims").mkdir(parents=True, exist_ok=True)
    manifest.update(
        run_id=name, events="events.jsonl", path_base=Path(os.path.relpath(ROOT, run)).as_posix(),
        dataset=DATA.relative_to(ROOT).as_posix(), dataset_sha256=sha(DATA), pilot=False,
        cost_dirs=[INPUT.relative_to(ROOT).as_posix()], predictions_dir=INPUT.relative_to(ROOT).as_posix(),
        reference_run_id=base["run_id"], append_from=BASE.relative_to(ROOT).as_posix(),
        started_at=sources[0][1]["started_at"], finished_at=sources[-1][1]["finished_at"],
        evaluation_sources=[], source_runs=[],
    )
    for (directory, m, doc, _, stats), entry in zip(sources, manifest["claim_files"], strict=True):
        src = Path(entry["file"])
        entry["file"] = "claims/" + src.name
        shutil.copyfile(src, run / entry["file"])
        assert sha(run / entry["file"]) == stats["claims_sha256"]
        info = dict(source_directory=directory.parents[1].relative_to(ROOT).as_posix(),
                    source_run_id=m["run_id"], is_append=True, first_row=1, last_row=100,
                    methods=[doc["framework"]], reference_run_id=base["run_id"],
                    manifest_sha256=stats["manifest_sha256"])
        entry["evaluation_sources"] = [info]
        manifest["evaluation_sources"].append(info)
        manifest["source_runs"].append(dict(run_id=m["run_id"],
            manifest=(directory / "manifest.json").relative_to(ROOT).as_posix()))
    conflicts = mark_disputes(manifest["claim_files"], [s[2] for s in sources])
    write(run / "label_disagreements.json", conflicts)
    manifest["disputed_keys"] = dict(Counter(r["stage"] for r in conflicts))
    manifest["cached_requests"] = merge_events(run, sources)
    write(run / "manifest.json", manifest)
    workflow.AppendJudge(None, run, manifest)
    # All four methods must also be compatible with the original frozen reference.
    workflow.AppendJudge(None, run, pool_manifest([(BASE, base), (run, manifest)]))
    data = scores.write_report(run)
    assert data["common_complete_dialog_ids"] == base["dialog_ids"]
    assert len(data["units"]) == 4
    for (directory, _, _, _, _), unit in zip(sources, data["units"], strict=True):
        single, = read(directory / "metrics.json")["units"]
        for key in ("strict", "include_partial", "citation", "calibration", "top_k", "dialogue_status"):
            assert unit[key] == single[key], (unit["framework"], key)
        assert unit["cost"]["own_coverage"] == single["cost"]["own_coverage"]
    return run, manifest, data


def check_pending_reviews(sources, data):
    """Test the judge's alternative grades on copies. Do not edit the published labels."""
    pending = []
    for (_, meta, doc, events, _), unit in zip(sources, data["units"], strict=True):
        for event in events:
            if event["status"] != "value_review_needs_adjudication":
                continue
            ids = event["claim_ids"]
            review = next(x for x in reversed(events) if x["step"] == "value_review"
                          and x.get("claim_ids") == ids and "response" in x)
            grades = dict(zip(ids, review["response"]["value_tiers"], strict=True))
            by_id = {did: [] for did in data["requested_dialog_ids"]}
            for row in doc["claims"]:
                if row["claim_id"] in grades:
                    row = {**row, "value_tier": grades[row["claim_id"]]}
                by_id[row["dialog_id"]].append(row)
            alternative = {
                "strict": scores.score_cohort(by_id, list(by_id)),
                "include_partial": scores.score_cohort(by_id, list(by_id), include_partial=True),
                "top_k": scores.score_top_k(by_id, list(by_id)),
            }
            outcomes = unit["strict"]["per_dialogue"][event["dialog_id"]]["claim_outcomes"]
            pending.append(dict(framework=unit["framework"], run_id=meta["run_id"],
                                dialog_id=event["dialog_id"], claim_ids=ids, original=event["value_tiers"],
                                reviewed=list(grades.values()), request_key=review["request_key"],
                                outcomes=[outcomes[k] for k in ids],
                                changed_reports=[k for k, v in alternative.items() if unit[k] != v]))
    assert len(pending) == data["value_reviews"]["unresolved"]
    return pending


def write_summary(run, data, check, full):
    directory = run.relative_to(HERE).as_posix()
    historical = BASE.relative_to(HERE.parent).as_posix()
    ref_link = f"../{historical}/metrics.md"
    groups = [full] + data["units"]
    labels = ["完整 v8", "去 M1 · 候选发现", "去 M2 · 补全与原子化",
              "去 M3 · 核验、修复与补查", "去 M4 · 价值筛选"]
    rows = []
    for i, (label, unit) in enumerate(zip(labels, groups, strict=True)):
        s = unit["strict"]
        tiers = s["independent_by_tier"]
        file = next((run / "claims").glob("claims_" + unit["framework"] + "__*.json")) if i else None
        dest = file.relative_to(HERE).as_posix() if file else ref_link
        rows.append([f"[{label}]({dest})", s["n_raw"], scores.percent(s["evidence_eligible_rate"]),
                     s["independent_total"], " / ".join(str(tiers[t]) for t in ("V1", "V2", "V3")),
                     scores.percent(s["nvp"]), scores.number(s["uvy"]), scores.number(s["vwy"]),
                     scores.number(s["hvy"]), scores.percent(s["dialogue_hit_rate"])])
    sections = [
        "# PRISM v8 模块消融评审 · DailyDialog 100",
        f"四组消融共审结 **{check['judged_predictions']} 份预测、{check['claims']:,} 条原始命题**。"
        "每组按数据集顺序评完相同的 100 段对话，空预测计入分母。完整 v8 沿用历史原判，只作为对照。",
        " · ".join(f"[{name}]({directory}/{file})" for name, file in [
            ("四组聚合报告", "metrics.md"), ("逐段指标", "metrics.json"), ("配对差值与区间", "paired_bootstrap.md"),
            ("追加来源", "manifest.json"), ("核验记录", "verification.json"), ("审核日志", "events.jsonl")]),
        "## 严格口径",
        scores.table(["方法", "原始命题", "有据率", "独立有效", "有效 V1 / V2 / V3", "NVP", "UVY", "VWY", "HVY", "对话命中"], rows),
        "有据要求证据等级为 E1 或 E2 且引文充分。独立有效还要求完整对话支持、价值至少为 V1，并去除等价或被更具体有效命题涵盖的冗余。"
        "NVP 为独立有效数除以原始命题数。UVY 是每段独立有效命题数，VWY 是每段按 V1、V2、V3 分别赋 1、2、4 分的总产出，"
        "HVY 是每段独立有效的 V2 与 V3 命题数。对话命中表示至少产出一条独立有效命题的对话占比。",
        "去 M1 后使用单次全文提取。去 M2 后直接核验原始候选。去 M3 后置信度固定为 0.90，校准指标仅作记录，"
        "Top K 主要由预测效用和原始顺序决定。去 M4 后只为既定输出补标预测效用。所有方法的计分价值等级均取自裁判。",
        "## 追加与复用",
        f"四次调用 `eval_workflow.py --append-from` 均指向[同一历史审核]({ref_link})。"
        "其中 7 份预测逐字节匹配 `lab1/outputs/dailydialog100_deepseek`。"
        "各组以相同的历史缓存开始，按 M1、M2、M3、M4 串行追加，组间不传递新判定。"
        "推理模型为 DeepSeek-V4.1-Flash-1214。评审使用 GPT-6.2 Sol Medium，"
        "引文核验、证据、价值及价值复核使用原始 A，去重只在组内进行，正确性按原始 A+B 核实。",
    ]
    activities = []
    for idx, stats in enumerate(check["append_runs"], start=1):
        dest = f"append/wo_m{idx}/runs/{stats['run_id']}/metrics.md"
        labels_by_step = stats["frozen_labels"]
        activities.append([f"[去 M{idx}]({dest})", stats["empty"],
                           *[labels_by_step.get(k, 0) for k in ("evidence", "value", "correctness")],
                           stats["frozen_total"], sum(stats["frozen_also_in_full"].values()),
                           stats["historical_cache_hits"], stats["cli_attempts"], stats["retries"]])
    sections.extend([
        scores.table(["批次", "空预测", "证据复用", "价值复用", "正确性复用", "分步复用合计",
                      "其中匹配完整 v8", "历史请求命中", "裁判调用", "其中重试"], activities),
        "同一对话中，证据复用要求命题和引文均相同，价值复用按规范化命题匹配，正确性复用要求代表命题相同。"
        "每条命题可能复用多步。完整 v8 匹配数是合计中的子集，不另行累加。整批请求缓存命中另计。",
    ])
    disputes = check["disputed_keys"]
    sections.append(
        f"历史复用标签均已核对。对各组独立评审的新增内容，发现 {disputes.get('evidence', 0)} 组证据、"
        f"{disputes.get('value', 0)} 组价值、{disputes.get('correctness', 0)} 组正确性[判定差异]({directory}/label_disagreements.json)。"
        "分数保留各自原判，聚合清单标记有分歧的标签，避免以后追加时将其作为固定标签。"
        f"价值复核仍待裁定 {data['value_reviews']['unresolved']} 处。")
    for p in check["pending_reviews"]:
        if not p["changed_reports"] and set(p["outcomes"]) == {"subsumption_redundancy"}:
            sections.append(
                f"在 `{p['framework']}` 的 `{p['dialog_id']}`，两条命题原判为 {' / '.join(p['original'])}，"
                f"复核建议为 {' / '.join(p['reviewed'])}。两条均被更具体的有效命题涵盖。"
                "在副本上采用复核等级后，严格口径、纳入部分引文的口径和各档 Top K 均未变化。原始判定保留。")
    sections.extend([
        "## 离线复核",
        f"已重放全部追加评审，逐条核对原始预测、裁判响应和历史复用标签，重新计算指标并核对 {check['top_k_cells']} 个 Top K 数值。"
        f"四组有完整推理成本日志的共同对话为 {len(data['common_cost_dialog_ids'])} 段。缺失 token 不估算，全部 100 段均参与质量计分。",
        "在本目录执行 `python -X utf8 -B aggregate.py` 可从四份追加结果离线核验并重建聚合报告。"
        "脚本依赖本仓库的原始数据、推理目录和历史评审目录，不调用模型。"
    ])
    (HERE / "README.md").write_text("\n\n".join(sections) + "\n", encoding="utf8")


def main():
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions. Omit -O.")
    base = read_run(BASE)
    ids, turns = workflow.load_dataset(DATA)
    assert ids == base["dialog_ids"] and len(set(ids)) == 100
    assert Path(base["dataset"]) == DATA and base["input_condition"] == "A-only"
    assert sha(DATA) == "067d013292ea027bd9440298669116f56660f3127d4ce18645080704e9031107"
    original = ROOT / "lab1" / "outputs" / "dailydialog100_deepseek"
    assert base["cost_dirs"] == [str(original)]
    files = sorted(original.glob("*/predictions_*.json"))
    assert len(files) == len(base["claim_files"]) == 7
    for file in files:
        assert file.read_bytes() == (Path(base["predictions_dir"]) / file.name).read_bytes()
        entry, = [e for e in base["claim_files"] if e["framework"] == file.parent.name]
        actual = read(BASE / entry["file"])["claims"]
        assert [(q["dialog_id"], c) for q in read(file) for c in q["claims"]] == [
            (r["dialog_id"], r["raw_prediction"]) for r in actual]
    original_cache = cache_rows(BASE.parents[1] / "judge_cache.sqlite3")
    historical = [json.loads(line) for line in (BASE / base["events"]).read_text(encoding="utf8").splitlines()]
    assert original_cache == {e["request_key"]: e["response"] for e in historical if e["status"] == "judged"}
    baseline = read(BASE / "metrics.json")
    for old, new in zip(baseline["units"], scores.collect_metrics(BASE)["units"], strict=True):
        for k in ("framework", "strict", "include_partial", "citation", "calibration", "top_k", "cost"):
            assert old[k] == new[k], (old["framework"], k)
    history = dict(run_id=base["run_id"], cached_requests=len(original_cache),
                   judge_responses=verify_judge_requests(BASE)[0], top_k_cells=verify_published_top_k(BASE, baseline),
                   prediction_sha256={f.parent.name: sha(f) for f in files})
    sources = [verify_source(i, base, turns, original_cache) for i in range(1, 5)]
    assert all(a[1]["finished_at"] <= b[1]["started_at"] for a, b in zip(sources, sources[1:]))
    run, manifest, data = aggregate(base, sources)
    stats = [s[4] for s in sources]
    checked, calls, reused = verify_judge_requests(run)
    assert [checked, calls, reused] == [sum(s[k] for s in stats) for k in
                                       ("checked_responses", "cli_attempts", "frozen_total")]
    check = dict(reference=history, serial=True, original_A_only=True, dataset_sha256=sha(DATA),
                 append_runs=stats, aggregate_run=run.name, complete_dialogues_per_method=len(ids),
                 pending_reviews=check_pending_reviews(sources, data),
                 judged_predictions=sum(s["dialogues"] for s in stats), claims=sum(s["n_raw"] for s in stats),
                 cached_requests=manifest["cached_requests"], disputed_keys=manifest["disputed_keys"],
                 verified_responses=checked, cli_attempts=calls, frozen_labels=reused,
                 top_k_cells=verify_published_top_k(run, data),
                 source_sha256={f.name: sha(f) for f in [Path(__file__), workflow.LAB / "eval" / "eval_prompt.py",
                                                     Path(workflow.__file__), Path(scores.__file__)]})
    write(run / "verification.json", check)
    full, = [u for u in baseline["units"] if u["framework"] == "prism_v8"]
    paired = bootstrap(baseline, data, [full, *data["units"]])
    (run / "paired_bootstrap.md").write_text(paired, encoding="utf8")
    write_summary(run, data, check, full)
    write(HERE / "latest.json", {"manifest": (run / "manifest.json").relative_to(HERE).as_posix()})
    print("Verified aggregate:", run, "shared cohort:", len(ids))
    print(paired)


if __name__ == "__main__":
    main()
