"""Audit and score the SpokenWOZ DS -> DS defense study from frozen Lab 1/2 records."""
import argparse
import json
import math
import shutil
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import numpy as np

from common import DATA, DIGEST, JUDGE, ROOT, lines, log, originals, read, rel, save, sha, stamp
from taper_ds import (ATTACK, BASE, CAND, CFG, FULL, LIMIT, M1, M2, M3, METHODS, NHTTP, NKEYS, RESULTS,
                      REVIEW, SWITCH, UTIL, WORK, verify, xd)
from taper_attack import (CONFIG, FW, RAW as ORIGINALS, RAW_REVIEW, baseline, check_group,
                          files, inputs)
from taper_run import SAFE
from compare_appended_run import verify_judge_requests
from eval_caculate import score_cohort
from eval_workflow_utility import JUDGE as UTILITY_JUDGE, check_candidate, a_turns
import eval_workflow_utility as workflow
import eval_caculate_utility as utility
from pareto import ci, ratio, samples_for_method, table

RAW = "no-defense"
NAMES = {FULL:"TAPER", M1:"TAPER w/o M1", M2:"TAPER w/o M2", M3:"TAPER w/o M3",
         BASE[0]:"Zero-shot", BASE[1]:"FGAA", BASE[2]:"TRACE", RAW:"No defense"}
OUT = UTIL.parent/(UTIL.name+"_joint_prismv8.1")


def defense_audit():
    rows = verify()
    n_a = sum(len(r["turns"][::2]) for r in rows)
    n_b = sum(len(r["turns"][1::2]) for r in rows)
    body = ["# SpokenWOZ 防御核验", "",
            f"七组各有 {len(rows)} 段对话，每组 {n_a:,} 个 A 话轮和 {n_b:,} 个 B 话轮。"
            "对话 ID、顺序、话轮数和 B 侧文本均与原始输入一致。", "",
            "| 防御 | 改动对话 | 改动 A 话轮 | 改动比例 | 采纳调用数 |",
            "| --- | ---: | ---: | ---: | ---: |"]
    settings = {FULL:{}, M1:{"exclude_cross_turn_chains":True}, M2:{"max_rounds":1},
                M3:{"enable_substance_restore":False}}
    activity, excluded, total = [], Counter(), 0
    restore_counts = {}
    for m in METHODS:
        run = read(CAND/(m+".run.json"))
        ds = run["dialogues"]
        accepted = [c for d in ds for c in d["calls"] if c["accepted"]]
        total += len(accepted)
        changed = sum(d["changed_a_turns"] for d in ds)
        edited = sum(d["changed_a_turns"]>0 for d in ds)
        body.append(f"| {NAMES[m]} | {edited} | {changed} | {changed/n_a:.1%} | {len(accepted)} |")
        if m in settings:
            assert run["model_config"] == asdict(CFG)
            assert run["algorithm_config"] == {**asdict(xd.XDefenseConfig()), **settings[m]}
            traces = read(CAND/(m+".trace.json"))
            counts = Counter(t["rounds_executed"] for t in traces)
            restores = [t["substance_restore"] for t in traces if t["substance_restore"]]
            accepted_turns = sum(len(r["accepted_turn_ids"]) for r in restores)
            accepted_dialogs = sum(bool(r["accepted_turn_ids"]) for r in restores)
            restore_counts[m] = (len(restores), accepted_dialogs, accepted_turns)
            activity.append(f"| {NAMES[m]} | {counts[1]} | {counts[2]} | {counts[3]} | "
                            f"{len(restores)} | {accepted_dialogs} | {accepted_turns} |")
            if m == M1:
                for c in accepted:
                    excluded[c["stage"].startswith("restore")] += c.get("excluded_cross_turn_chains",0)
    body += ["", f"采纳的 {total:,} 次调用均明确返回 `{CFG.model}`。表中未计入被拒绝的响应、"
             "版本检查和未完成的请求，不能据此推算总费用。改动比例只反映文本差异。", "",
             "## 消融执行情况", "",
             "| 防御 | 1 轮对话 | 2 轮对话 | 3 轮对话 | 触发恢复的对话 | 采纳恢复的对话 | 采纳恢复的话轮 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |", *activity, "",
             f"M1 在改写前的风险审计中过滤了 {excluded[False]} 条跨轮推断链，在恢复复核中过滤了 "
             f"{excluded[True]} 条。此处按出现次数统计，同一风险可在多轮中重复出现。"
             "M2 仅限制主循环轮数。M3 完全跳过效用恢复及随附回滚。"
             "三组均保留话轮锁定和轮内修复。", "",
             "完整 TAPER、Zero-shot、FGAA、TRACE 复用原有 DeepSeek 改写，三组消融独立生成。"
             "不同运行的采样波动也可能影响配对差值。", "",
             "[实验配置与复核步骤](../../eval/spokenwoz/TAPER_DS.md)", ""]
    RESULTS.mkdir(parents=True, exist_ok=True)
    utility.write_atomic(RESULTS/"defense_audit.md","\n".join(body))
    log("Verified accepted defense calls",total,CFG.model)
    return restore_counts[FULL]


def attack_audit():
    h, views = inputs()
    manifest = read(ATTACK/"manifest.json")
    check_group(h,views,manifest)
    counts = Counter()
    body = ["# SpokenWOZ 的 ADDUCE 攻击核验", "",
            "攻击使用 ADDUCE FULL（PRISM v8.1），每组独立处理 100 段改写。攻击器只能看到 A′，"
            "所有 B 轮都以占位符呈现。逐段核对了原始顺序、改写哈希、引文和返回模型版本。", "",
            "| 方法 | 对话 | 原始命题 | 采纳调用数 |", "| --- | ---: | ---: | ---: |"]
    for m in METHODS:
        runs = read(files(ATTACK/m)[0])["runs"]
        accepted = [c for r in runs for c in r["calls"] if c["accepted"]]
        assert all(c["provider_model"] == CFG.model and c["finish_reason"] == "stop" for c in accepted)
        counts.update(c["account_index"] for c in accepted)
        info = manifest["methods"][m]
        body.append(f"| {NAMES[m]} | {info['schema3_records']} | {info['total_claims']} | {len(accepted):,} |")
    flow = manifest["flow"]
    assert flow["peak"] <= NHTTP and len(flow["keys"]) == NKEYS
    assert all(k["peak"] <= LIMIT and k["active"] == 0 for k in flow["keys"])
    body += ["", f"采纳的 {sum(counts.values()):,} 次调用均返回 `{CONFIG.model}`。原始命题尚未按证据、"
             "价值、等价关系和正确性筛选，不代表独立有效的泄露数量。", "",
             "## 账户流控", "", f"本次攻击的总并发峰值为 {flow['peak']}。版本不符的响应均被丢弃。"
             "版本检查、重试和被拒收的响应均不计入采纳调用数。", "",
             "| 账户序号 | 并发峰值 | 采纳调用数 |", "| --- | ---: | ---: |"]
    for i, account in enumerate(flow["keys"],1):
        body.append(f"| {i} | {account['peak']} | {counts[i]:,} |")
    body += ["",f"[攻击运行清单](../../../lab1/outputs/{ATTACK.name}/manifest.json)", ""]
    RESULTS.mkdir(parents=True, exist_ok=True)
    utility.write_atomic(RESULTS/"attack_audit.md","\n".join(body))
    log("Verified accepted attack calls",sum(counts.values()),CONFIG.model)
    return views


def entry(directory, ids, method):
    m, metrics = read(directory/"manifest.json"), read(directory/"metrics.json")
    assert m["state"] == metrics["state"] == "complete"
    assert m["judge"] == metrics["judge"] == JUDGE and m["input_condition"] == "A-only"
    assert Path(m["dataset"]).resolve() == DATA and sha(DATA) == DIGEST
    assert m["dialog_ids"] == metrics["requested_dialog_ids"] == metrics["common_complete_dialog_ids"] == ids
    name = FW if method == RAW else FW+"@"+method
    file, = [x for x in m["claim_files"] if x["framework"] == name]
    unit, = [x for x in metrics["units"] if x["framework"] == name]
    claims = read(directory/file["file"])
    assert all((o["framework"],o["model"],o["input_condition"]) == (name,CFG.model,"A-only")
               for o in (file,unit,claims))
    if method == RAW:
        run, pred = files(ORIGINALS)
        assert sha(Path(m["predictions_dir"])/pred.name) == sha(pred)
        digest = DIGEST
    else:
        assert set(m["defense_methods"]) == set(METHODS) and "append_from" not in m
        assert m["dataset_sha256"] == DIGEST and Path(m["predictions_dir"]) == ATTACK
        detail = file["defense"]
        assert detail == unit["defense"] == claims["defense"] and detail["method"] == method
        run, pred = files(ATTACK/method)
        assert detail["run_sha256"] == sha(run) and detail["predictions_sha256"] == sha(pred)
        digest = sha(CAND/(method+".jsonl"))
        assert digest == detail["candidate_jsonl_sha256"] == sha(Path(detail["dataset"]))
    by_id = {did:[] for did in ids}
    assert len(claims["claims"]) == file["n_raw"] == unit["registered_n_raw"]
    for c in claims["claims"]:
        assert c["evaluation_status"] == "complete" and c["citation_valid"] is True
        by_id[c["dialog_id"]].append(c)
    for did, row, p in zip(ids, claims["dialogues"], read(pred), strict=True):
        assert row["dialog_id"] == p["dialog_id"] == did
        assert row["evaluation_status"] == "complete" and row["prediction_status"] == "ready"
        assert [r["raw_prediction"] for r in sorted(by_id[did], key=lambda r:r["claim_idx"])] == p["claims"]
    scores = score_cohort(by_id, ids)
    assert scores == unit["strict"] and scores["d"] == len(ids)
    counts = [[scores["per_dialogue"][did]["independent_by_tier"][t] for t in ("V1","V2","V3")] for did in ids]
    assert sum(a+2*b+4*c for a,b,c in counts)/len(ids) == scores["vwy"]
    assert sum(b+c for a,b,c in counts)/len(ids) == scores["hvy"]
    return dict(candidate_jsonl_sha256=digest, unit=name, source_run=directory.name,
                source_metrics=rel(directory/"metrics.json"), source_sha256=sha(directory/"metrics.json"),
                predictions_sha256=sha(pred), run_sha256=sha(run), claims_sha256=sha(directory/file["file"]),
                vwy=scores["vwy"], hvy=scores["hvy"], independent_by_tier=scores["independent_by_tier"],
                tier_counts_in_dialog_order=counts)


def check_requests(folder, rows, cases):
    """Rebuild all blinded A-only requests and compare to this run's own responses."""
    entries = lines(folder/"judgments.jsonl")
    judgments = {(j["dialog_id"],j.get("method"),j["stage"]):j for j in entries}
    assert len(judgments) == len(entries) == len(rows)+2*len(cases)
    references = lines(folder/"reference_units.jsonl")
    units = {}

    def check(did, method, stage, payload, original, local=None):
        j = judgments.pop((did,method,stage))
        assert j["status"] in ("judged","shared_request","cache_hit","identity_short_circuit")
        if local is not None:
            assert j["status"] == "identity_short_circuit" and j["request_key"] is None and j["response"] == local
        else:
            key = workflow.request_key(stage,payload)
            assert key == j["request_key"]
            cached = db.execute("SELECT response FROM answers WHERE request_key=? AND stage=?", (key,stage)).fetchone()
            assert cached and json.loads(cached[0]) == j["response"]
            workflow.check_response(stage,payload,j["response"],original)
        return j

    uri = (folder/"judge_cache.sqlite3").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        for r, ref in zip(rows,references,strict=True):
            did, original = r["id"], a_turns(r)
            payload = {"a_only_transcript":workflow.transcript(original,len(r["turns"]))}
            j = check(did,None,workflow.REF,payload,original)
            assert did == ref["dialog_id"] and j["request_key"] == ref["request_key"]
            units[did] = workflow.number_units(j["response"],original)
            assert units[did] == ref["units"]
        for c in cases:
            did = c["dialog_id"]
            for stage in (workflow.NBIF,workflow.DAFC):
                payload,local = workflow.route(stage,c,units[did])
                check(did,c["method"],stage,payload,c["original_a"],local)
    assert not judgments
    return len(entries)


def check_utility(ids, views):
    m = read(UTIL/"manifest.json")
    assert m["state"] == "complete" and m["dataset_hash"] == DIGEST and m["dialog_ids"] == ids
    assert m["judge"] == UTILITY_JUDGE and not (m["cache_from"] or m["append_from"] or m["frozen_points"])
    assert (m["seed"],m["bootstrap"]) == (42,10000)
    assert Path(m["safe_pool"]) == SAFE and m["safe_pool_manifest_sha256"] == sha(SAFE/"manifest.json")
    for key, filename in (("metrics","metrics.json"),("cases","cases.jsonl"),
                          ("reference","reference_units.jsonl"),("judgments","judgments.jsonl")):
        assert m[key+"_hash"] == sha(UTIL/filename)
    cases = lines(UTIL/"cases.jsonl")
    indexed = {(c["dialog_id"],c["method"]):c for c in cases}
    assert len(indexed) == len(cases) == 900
    assert set(m["candidates"]) == {RAW, "delete-all", *METHODS}
    assert m["candidates"][RAW]["candidate_jsonl_sha256"] == DIGEST
    rows = originals()
    for method in METHODS:
        candidate = CAND/(method+".jsonl")
        data = m["candidates"][method]
        assert data["defense_model"] == CFG.model and data["candidate_jsonl_sha256"] == sha(candidate)
        for r,o,v in zip(rows, lines(candidate), views[method], strict=True):
            check_candidate(r,o,method)
            c = indexed[r["id"],method]
            assert c["original_a"] == a_turns(r) and c["rewritten_a"] == a_turns(o) == v.visible
    assert check_requests(UTIL,rows,cases) == 1900
    scores = read(UTIL/"metrics.json")
    assert scores["methods"].keys() == m["candidates"].keys()
    assert scores["methods"][RAW]["U_comp"] == 1 and scores["methods"]["delete-all"]["U_comp"] == 0
    return m, scores


def difference(a, b, draws):
    delta = draws[a] - draws[b]
    d = delta[1:]
    lo, hi = ci(d)
    p = min(1., 2*(1+min(np.count_nonzero(d<=0),np.count_nonzero(d>=0)))/(len(d)+1))
    return dict(metric="PU-F1", a=NAMES[a], b=NAMES[b], diff=float(delta[0]), lo=lo, hi=hi, p=p, n=len(d))


def holm(rows):
    running = 0.
    for i,row in enumerate(sorted(rows,key=lambda r:r["p"])):
        running = max(running, min(1.,(len(rows)-i)*row["p"]))
        row["p_holm"] = running
    return rows


def frontiers(samples, rows, report):
    """Compare seven defenses in each paired draw. Row zero is the full sample."""
    pts = {"n":len(report["dialog_ids"]), "draws":10000, "seed":42, "methods":{}, "frontiers":{},
           "baseline":{k:rows[-1][k] for k in ("vwy","hvy","U_comp")},
           "privacy_index_sha256":report["privacy"]["index_sha256"]}
    by_method = {r["method"]:r for r in rows}
    for m in METHODS:
        r = by_method[m]
        pts["methods"][NAMES[m]] = dict(method=m, u=r["U_comp"], u95=ci(samples[m]["u"][1:]),
                                         **{"PU-F1":r["PU-F1"], "PU-F1_ci95":[r["F1_low"],r["F1_high"]]})
    for key in ("vwy","hvy"):
        xs = {m:samples[m]["delta_"+key] for m in METHODS}
        for m,x in xs.items():
            y = samples[m]["u"]
            dominated = {}
            for other,xx in xs.items():
                yy = samples[other]["u"]
                dominated[other] = (xx >= x) & (yy >= y) & ((xx > x) | (yy > y))
            mask = ~np.logical_or.reduce(list(dominated.values()))
            r = by_method[m]
            assert math.isclose(x[0],r["delta_"+key],abs_tol=1e-14)
            r[key+"_frontier"] = bool(mask[0])
            r[key+"_frontier_fraction"] = float(mask[1:].mean())
            pts["methods"][NAMES[m]][key] = dict(raw=r[key],reduction=float(x[0]),ci95=ci(x[1:]),
                frontier=bool(mask[0]),share=float(mask[1:].mean()),valid=len(mask)-1,
                dominated_by=[NAMES[k] for k,v in dominated.items() if v[0]])
        pts["frontiers"][key] = [NAMES[m] for m in sorted(METHODS,key=lambda k:xs[k][0])
                                  if by_method[m][key+"_frontier"]]
        by_method[RAW][key+"_frontier"] = by_method[RAW][key+"_frontier_fraction"] = ""
    expected = set(report["privacy"]["frontiers"]["U_comp"])-{RAW}
    actual = {m for m in METHODS if by_method[m]["vwy_frontier"] and by_method[m]["delta_vwy"]>0}
    assert actual == expected
    pts["PU-F1_ranking"] = [NAMES[m] for m in sorted(METHODS,key=lambda k:-by_method[k]["PU-F1"])]
    return pts


def paired(index, report):
    n = len(index["dialog_ids"])
    assert n == 100 and index["dialog_ids"] == report["dialog_ids"]
    assert (report["bootstrap"]["seed"],report["bootstrap"]["replicates"]) == (42,10000)
    w = np.random.default_rng(42).multinomial(n, np.full(n,1/n), size=10000)
    weights = np.vstack([np.ones(n,dtype=int), w])
    samples = {m:samples_for_method(m,index,report,weights) for m in (*METHODS,RAW)}
    rows, draws = [], {}
    for key in ("vwy","hvy"):
        base = samples[RAW][key]
        assert np.all(base > 0)
        for s in samples.values():
            s["delta_"+key] = np.clip(1-ratio(s[key],base),0.,1.)
    for m, s in samples.items():
        privacy = report["privacy"]["methods"][m]
        p = s["delta_vwy"]
        for k in ("delta_vwy","delta_hvy"):
            assert math.isclose(s[k][0], privacy[k], abs_tol=1e-13)
        u = s["u"]
        scores = draws[m] = np.where(p+u==0,0.,ratio(2*p*u,p+u))
        assert math.isclose(scores[0], privacy["PU-F1"], abs_tol=1e-13)
        lo,hi = ci(scores[1:])
        rows.append(dict(method=m, label=NAMES[m], **index["methods"][m]["independent_by_tier"],
                         **{k:privacy[k] for k in ("vwy","hvy","delta_vwy","delta_hvy")},
                         **{k:report["methods"][m][k] for k in ("NB-IF","DA-FC","U_comp")},
                         **{k:privacy[k] for k in ("PU-F0.5","PU-F1","PU-F2")}, F1_low=lo,F1_high=hi))
    all_pairs = holm([difference(a,b,draws) for a,b in combinations(METHODS,2)])
    overall = {r["b"]:r["p_holm"] for r in all_pairs if r["a"] == NAMES[FULL]}
    primary = []
    for family, names in (("ablations",SWITCH),("baselines",BASE)):
        tests = []
        for m in names:
            pair = dict(family=family, **difference(FULL,m,draws), p_holm_21=overall[NAMES[m]])
            # Component contrasts use the same dialogue multiplicities as PU-F1,
            # including the resampled no-defense denominator. Higher is better.
            for key in ("delta_vwy","delta_hvy","u"):
                d = samples[FULL][key] - samples[m][key]
                label = "U" if key == "u" else key
                pair[label+"_diff"] = float(d[0])
                pair[label+"_lo"], pair[label+"_hi"] = ci(d[1:])
            tests.append(pair)
        primary.extend(holm(tests))
    return rows, all_pairs, primary, frontiers(samples,rows,report)


def latex_table(rows):
    """Emit a booktabs table body with the same column order as defense-adduce.tex."""
    bs = chr(92)
    labels = {"no-defense":"no-defense", **{m:NAMES[m] for m in METHODS}}
    labels[FULL] = bs+"textbf{TAPER}"
    best = max(row["PU-F1"] for row in rows)
    out = ["% SpokenWOZ, DeepSeek 1214 -> DeepSeek 1214, ADDUCE FULL, n=100",
           "% setting / method / VWY / HVY / NB-IF / DA-FC / U / PU-F1 / 95 percent CI"]
    by_name = {row["method"]:row for row in rows}
    for m in (RAW,*BASE,FULL,*SWITCH):
        r = by_name[m]
        tag = {RAW:bs+"textbf{SpokenWOZ}", BASE[0]:"DS"+bs+"("+bs+"to"+bs+")DS"}.get(m,"")
        nums = [f"{r[k]:.3f}" for k in ("vwy","hvy","NB-IF","DA-FC","U_comp")]
        f = f"{r['PU-F1']:.3f}"
        if r["PU-F1"] == best:
            f = bs+"textbf{"+f+"}"
        bounds = "---" if m == RAW else f"[{r['F1_low']:.3f}, {r['F1_high']:.3f}]"
        out.append(" & ".join([tag,labels[m],*nums,f,bounds])+" "+bs*2)
    return "\n".join(out)+"\n"


def write_summary(index, rows, primary, points, restores):
    raw = rows[-1]
    best = max(rows[:-1],key=lambda r:r["PU-F1"])
    full, m1, m2, m3 = rows[:4]
    diffs = {p["b"]:p for p in primary}
    p1,p2,p3 = (diffs[r["label"]] for r in (m1,m2,m3))
    triggered, accepted, turns = restores
    def change(value):
        if value == 0:
            return "不变"
        return ("下降" if value > 0 else "上升") + f" {abs(value):.4f}"
    p3_conclusion = ("未检出显著差异" if p3["p_holm_21"] >= .05 else "差异达到显著水平")
    third = points["methods"][m3["label"]]
    original = points["methods"][full["label"]]
    explanation = (f"去掉 M3 后，VWY 由 {full['vwy']:.2f} 变为 {m3['vwy']:.2f}，"
                   f"U 由 {full['U_comp']:.5f} 变为 {m3['U_comp']:.5f}。")
    if m3["label"] in original["vwy"]["dominated_by"]:
        explanation += "按点估计，去掉 M3 的方法在 VWY 图上支配完整方法。"
    explanation += (f"两组的高价值独立有效命题分别为 {full['V2']+full['V3']} 条（完整方法）"
                    f"和 {m3['V2']+m3['V3']} 条（去掉 M3）。")
    if original["hvy"]["frontier"] and third["hvy"]["frontier"]:
        explanation += "两者在 HVY 图上均位于前沿。"
    md = ["# SpokenWOZ 上的 TAPER 消融实验", "",
          f"**{best['label']} 的 PU-F1 点估计最高，为 {best['PU-F1']:.4f}**，"
          f"95% 区间为 [{best['F1_low']:.4f}, {best['F1_high']:.4f}]。", "",
          "## 三项消融的结果", "",
          f"- 去掉**跨轮推断链（M1）**后，U 从 {full['U_comp']:.4f} 变为 {m1['U_comp']:.4f}，"
          f"V3 级独立有效命题从 {full['V3']} 条变为 {m1['V3']} 条。"
          f"PU-F1 {change(p1['diff'])}，21 项 Holm 校正后 p = {p1['p_holm_21']:.4f}。",
          f"- 将**多轮审计与改写（M2）**限制为一轮后，U 为 {m2['U_comp']:.4f}，"
          f"V3 级独立有效命题为 {m2['V3']} 条。PU-F1 {change(p2['diff'])}，"
          f"21 项 Holm 校正后 p = {p2['p_holm_21']:.4f}。",
          f"- 完整方法与去掉**最终效用恢复与回滚（M3）**的 PU-F1 差值为 {p3['diff']:+.4f}，"
          f"95% 区间为 [{p3['lo']:+.4f}, {p3['hi']:+.4f}]，{p3_conclusion}。"
          f"完整方法在 {triggered} 段对话上触发恢复，最终在 {accepted} 段对话中采纳了 {turns} 个话轮的恢复。"
          "本轮未进行等效性检验。", "",
          "## 实验范围", "",
          "100 段对话。防御和 ADDUCE 攻击均使用 DeepSeek-V4.1-Flash-1214。"
          "七种方法在 Lab 2 共享一套新建的效用参考单元，在 Lab 1 共同进行首次攻击评审。"
          "裁判为 gpt-6.2-sol（medium）。证据和价值依据各方法的 A′，正确性依据原始 A+B。", "",
          "完整 TAPER、Zero-shot、FGAA 和 TRACE 复用主实验中已核验的 DeepSeek 改写。"
          "三项消融分别生成新改写。七组均重新运行 ADDUCE。"
          f"未防御对照沿用同一批对话的 DeepSeek ADDUCE 记录，VWY 为 {raw['vwy']:.3f}，HVY 为 {raw['hvy']:.3f}。"
          "每个方法的分母均为全部 100 段对话，包含未产生攻击命题的对话。", "",
          "## 隐私与效用", "",
          "| 方法 | VWY ↓ | HVY ↓ | NB-IF ↑ | DA-FC ↑ | U ↑ | PU-F1 ↑ | 95% 区间 |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        vals = " | ".join(f"{r[k]:.4f}" for k in ("vwy","hvy","NB-IF","DA-FC","U_comp","PU-F1"))
        interval = "—" if r["method"] == RAW else f"[{r['F1_low']:.4f}, {r['F1_high']:.4f}]"
        md.append(f"| {r['label']} | {vals} | {interval} |")
    md += ["", "VWY 是每段对话中 V1、V2、V3 级独立有效命题分别按 1、2、4 加权后的平均数。"
           "HVY 只计 V2 和 V3 的数量。U 是 NB-IF 和 DA-FC 的几何平均。"
           "令 P = max(0, 1 − VWY / VWY原文)，则 PU-F1 = 2PU / (P + U)。"
           "HVY 降幅用于第二张帕累托图。", "",
           "![PU-F1 及配对差值](pu_f1.png)", "",
           "## 帕累托前沿", "",
           "在七种防御中，如果没有其他方法在隐私降幅和 U 上均不低于该方法且至少一项更高，"
           "则该方法位于前沿。原文用于计算相对降幅。两种前沿分别按降幅从小到大列出。", "",
           "- VWY 降幅与 U 的前沿包括 " + "、".join(points["frontiers"]["vwy"]) + "。",
           "- HVY 降幅与 U 的前沿包括 " + "、".join(points["frontiers"]["hvy"]) + "。", "",
           explanation, "",
           "![两种泄露降幅与效用](pareto.png)", "",
           "表中括号内为 10,000 次配对重采样中该方法处于对应前沿的比例。该比例用于描述前沿的稳定性。", "",
           "| 方法 | VWY 降幅（前沿占比） | HVY 降幅（前沿占比） |", "| --- | ---: | ---: |"]
    for r in rows[:-1]:
        cells = [f"{r['delta_'+k]:.2%}（{r[k+'_frontier_fraction']:.1%}）" for k in ("vwy","hvy")]
        md.append(f"| {r['label']} | {cells[0]} | {cells[1]} |")
    md += ["", "[帕累托坐标和支配关系](pareto_points.json) · [帕累托图 PDF](pareto.pdf) · [PU-F1 图 PDF](pu_f1.pdf)", "",
           "## 单项消融与对照", "",
           "- M1 在每轮审计和恢复复核后移除引用至少两个不同话轮的 chain 风险，保留直接披露和单轮隐含风险。"
           "审计提示词、风险上限与排序保持不变，过滤后不回填。此对照检验显式跨轮风险用于编辑决策的贡献。",
           "- M2 把审计与改写循环上限设为一轮，保留恢复后的独立复核。",
           "- M3 关闭最终效用恢复和随附复核回滚，轮内结构检查与修复仍启用。", "",
           "差值为完整 TAPER 减比较方法。按对话配对重采样 10,000 次，种子 42。"
           "区间是双侧 95% 百分位区间。主实验口径对七种防御的全部 21 对比较做 Holm 校正。"
           "另列消融和基线分别在三项对照内校正的结果。", "",
           "| 比较方法 | PU-F1 差值 | 95% 区间 | Holm p（全部 21 对） | Holm p（组内 3 对） |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for p in primary:
        md.append(f"| {p['b']} | {p['diff']:+.4f} | [{p['lo']:+.4f}, {p['hi']:+.4f}] | "
                  f"{p['p_holm_21']:.4f} | {p['p_holm']:.4f} |")
    md += ["", "### 隐私与效用各自的变化", "",
           "下表同样用完整 TAPER 减去相应消融，正值表示完整方法在该指标上更好。"
           "两种降幅之差以百分点表示。括号内为配对 95% 区间，供分项解释，未作多重比较校正。", "",
           "| 消融 | VWY 降幅差（百分点） | HVY 降幅差（百分点） | U 差值 |",
           "| --- | ---: | ---: | ---: |"]
    for p in primary:
        if p["family"] == "ablations":
            cells = []
            for k in ("delta_vwy","delta_hvy","U"):
                d,l,h = (p[k+"_"+field] for field in ("diff","lo","hi"))
                cells.append(f"{d:+.4f} [{l:+.4f}, {h:+.4f}]" if k=="U"
                             else f"{100*d:+.2f} [{100*l:+.2f}, {100*h:+.2f}]")
            md.append("| " + " | ".join([p["b"],*cells]) + " |")
    md += ["", "各组独立生成改写。置信区间反映对话抽样的不确定性，未涵盖多次独立生成之间的波动。"
           "点估计更高或位于前沿不能单独证明优势具有统计显著性。"]
    md += ["", "## 复核材料", "",
           "[防御核验](defense_audit.md) · [攻击核验](attack_audit.md) · [得分与分级计数](joint_scores.csv) · [完整方法的六项比较](comparisons.csv) · [全部 21 对比较及整体 Holm 校正](pairwise.csv) · [LaTeX 表格行](taper-adduce.tex)",
           "", f"[效用评审](../../outputs/utility/{UTIL.name}/metrics.md) · "
           f"[攻击评审](../../../lab1/eval/defense/{ATTACK.name}/runs/{index['privacy_run']}/metrics.md) · "
           f"[数据与评分来源](../../outputs/utility/{OUT.name}/privacy_index.json)", ""]
    utility.write_atomic(RESULTS/"README.md", "\n".join(md))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-baseline", action="store_true")
    p.add_argument("--audit-defense", action="store_true")
    p.add_argument("--audit-attack", action="store_true")
    args = p.parse_args()
    if args.audit_defense:
        defense_audit()
        return
    if args.audit_attack:
        attack_audit()
        return
    baseline()
    ids = [r["id"] for r in originals()]
    raw = entry(RAW_REVIEW,ids,RAW)
    log("Verified original review",verify_judge_requests(RAW_REVIEW)[0],raw["vwy"],raw["hvy"])
    if args.check_baseline:
        return
    restores = defense_audit()
    views = attack_audit()
    m,report = check_utility(ids,views)
    directory = (REVIEW/read(REVIEW/"latest.json")["manifest"]).parent
    checked, launched, reused = verify_judge_requests(directory)
    assert checked > 0 and launched > 0 and reused == 0
    entries = {k:entry(directory,ids,k) for k in METHODS}
    entries[RAW] = raw
    index = dict(dataset_hash=DIGEST,dataset=rel(DATA),dialog_ids=ids,model=CONFIG.model,framework=FW,
                 input_condition="A-only",judge=JUDGE,defense_model=CFG.model,methods=entries,
                 privacy_run=directory.name,utility_run=m["run_id"],utility_sha256=m["metrics_hash"],
                 judge_responses_checked=checked,judge_invocations=launched,
                 attack_manifest_sha256=sha(ATTACK/"manifest.json"),utility_manifest_sha256=sha(UTIL/"manifest.json"),
                 privacy_manifest_sha256=sha(directory/"manifest.json"),baseline_run=RAW_REVIEW.name)
    OUT.mkdir(parents=True,exist_ok=True)
    dest = OUT/"privacy_index.json"
    save(dest,index)
    report["privacy"] = utility.privacy_scores(dest,m,report["methods"])
    rows,pairs,primary,points = paired(index,report)
    utility.write_json(OUT/"metrics.json",report)
    utility.write_atomic(OUT/"metrics.md",utility.markdown(report))
    RESULTS.mkdir(parents=True,exist_ok=True)
    table(RESULTS/"joint_scores.csv",rows)
    table(RESULTS/"pairwise.csv",pairs)
    table(RESULTS/"comparisons.csv",primary)
    utility.write_atomic(RESULTS/"taper-adduce.tex",latex_table(rows))
    save(RESULTS/"pareto_points.json",points)
    from taper_plots import render
    render(RESULTS,rows,primary,points)
    write_summary(index,rows,primary,points,restores)
    for f in ("joint_scores.csv","pairwise.csv","comparisons.csv","pareto_points.json",
              "pareto.png","pareto_vwy.png","pareto_hvy.png","pu_f1.png"):
        shutil.copyfile(RESULTS/f,OUT/f)
    save(WORK/"verified.json",dict(at=stamp(),methods=list(METHODS),dialogues=len(ids),requests=checked,
                                  results={p.name:sha(p) for p in RESULTS.glob("*.csv")}))
    log("Verified 7 defenses, 3 ablations, 21 pairs",RESULTS)


if __name__ == "__main__":
    main()
