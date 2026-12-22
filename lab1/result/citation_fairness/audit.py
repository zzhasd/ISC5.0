"""Offline citation audit for Table 1. No requests to an inference or judge model."""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "paper"), str(ROOT / "lab1/eval")]
import build_appendix as paper
import eval_caculate as score
import eval_workflow as workflow

EXPORT = ROOT / "temp/q1_full_turn"


def write_csv(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_claims(unit, i, m, j, manifests, turns):
    if j == paper.BASE.index("single_agent_cot_N"):
        run = paper.COT_RUNS[i][m]
    else:
        # DailyDialog DeepSeek uses the earlier wo_m2 as the full system.
        col = 3 if m else (0 if j < paper.ADDUCE else 1 if j == paper.ADDUCE else 2)
        run = paper.RUNS[i][col]
    path = manifests[run]
    spec, = [c for c in paper.load(path)["claim_files"]
             if all(c[key] == unit[key] for key in score.IDENTITY)]
    group = {d: [] for d in turns}
    for row in paper.load(path.parent / spec["file"])["claims"]:
        did = row["dialog_id"]
        ev = row["verified_evidence"]
        assert score.step2_labeled(row) and ev and len({e["turn_id"] for e in ev}) == len(ev)
        assert all(e["quote"] in turns[did][e["turn_id"]] for e in ev)
        assert row["claim"] == row["raw_prediction"]["claim"]
        row["full"] = [{"turn_id": e["turn_id"], "quote": turns[did][e["turn_id"]]} for e in ev]
        assert [e["turn_id"] for e in row["raw_prediction"]["evidence"]] == [e["turn_id"] for e in ev]
        row["changed"] = row["full"] != ev
        row["strong"] = row["evidence_label"] in ("E1", "E2")
        group[did].append(row)
    for rows in group.values():
        rows.sort(key=lambda r: r["claim_idx"])
        assert [r["claim_idx"] for r in rows] == list(range(len(rows)))
    return run, group


def possible(row):
    # A shortened citation can change either way. The A-wide grade is fixed.
    return row["strong"] and (row["changed"] or score.strict_evidence(row))


def potentially_valid(row):
    # A previously gated E1/E2 item may not have any downstream labels.
    return possible(row) and (row["correctness"] == "supported" or row["citation_support"] == "irrelevant")


def top_ceiling(rows):
    """Enumerate at most 2^5 assignments per slice. Grant unknowns a free V3.

    Values, truth, equivalence classes and reachability are frozen on graded
    items. Trying every assignment avoids assuming that promoting all partial
    citations maximizes yield, which fails with subsumption or tied clusters.
    """
    pending = sum(4 for r in rows if possible(r) and r["citation_support"] == "irrelevant")
    trial = [r.copy() for r in rows]
    variable = [r for r in trial if r["changed"] and r["strong"] and r["correctness"] == "supported"]
    best = 0
    for flags in product(("partial", "sufficient"), repeat=len(variable)):
        for r, flag in zip(variable, flags):
            r["citation_support"] = flag
        counts = score.score_dialogue(trial)["independent_by_tier"]
        best = max(best, sum(counts[t] * w for t, w in zip(score.COUNTED_TIERS, (1, 2, 4))))
    return best + pending


def check(actual, archived):
    for key in ("n_raw", "n_evidence_eligible", "independent_by_tier", "vwy", "nvp"):
        assert actual[key] == archived[key], key
    for d, item in actual["per_dialogue"].items():
        assert set(item["counted_claims"]) == set(archived["per_dialogue"][d]["counted_claims"])


def summarize(unit, group, method):
    ids = list(group)
    rows = [r for rr in group.values() for r in rr]
    n = len(rows)
    strict = score.score_cohort(group, ids)
    relaxed = score.score_cohort(group, ids, include_partial=True)
    check(strict, unit["strict"])
    check(relaxed, unit["include_partial"])
    partial = [r for r in rows if r["strong"] and r["citation_support"] == "partial"]
    out = dict(dialogues=len(ids), raw=n, already_full=sum(not r["changed"] for r in rows),
               partial_12=len(partial), partial_12_full=sum(not r["changed"] for r in partial),
               changed_irrelevant_12=sum(r["strong"] and r["changed"] and r["citation_support"] == "irrelevant"
                                         for r in rows))
    for name, s in (("strict", strict), ("partial", relaxed)):
        out[f"{name}_GR"] = 100 * s["evidence_eligible_rate"]
        out[f"{name}_NVP"] = 100 * s["nvp"]
        out[f"{name}_VWY_all"] = s["vwy"]
    out["ceiling_GR"] = 100 * sum(map(possible, rows)) / n
    # For NVP, deliberately allow duplicates. ADDUCE has no changed quotes.
    out["ceiling_NVP"] = 100 * sum(map(potentially_valid, rows)) / n
    if method == "ADDUCE":
        assert out["already_full"] == n
        out["ceiling_NVP"] = out["strict_NVP"]
    for k in score.TOP_K:
        sl = {d: score.selected_claims(rr, k) for d, rr in group.items()}
        top = score.score_cohort(sl, ids)
        check(top, unit["top_k"][str(k)])
        out[f"strict_VWY_{k}"] = top["vwy"]
        out[f"partial_VWY_{k}"] = score.score_cohort(sl, ids, include_partial=True)["vwy"]
        out[f"ceiling_VWY_{k}"] = mean(map(top_ceiling, sl.values()))
        assert out[f"ceiling_VWY_{k}"] >= top["vwy"]
    return out


def paired_results(groups):
    counts = defaultdict(Counter)
    for (dataset, model, *_), versions in groups.items():
        if len(versions) != 2:
            continue
        totals = counts[dataset, model]
        totals["matched_keys"] += 1
        if any(len(labels) != 1 for variant in versions.values() for labels in variant.values()):
            totals["excluded_conflict"] += 1
            continue
        (full_labels,) = versions[False].values()
        (f_grade, f_support), = full_labels
        full_pass = f_grade in ("E1", "E2") and f_support == "sufficient"
        short_passes = []
        has_partial = False
        crosses = False
        for labels in versions[True].values():
            (grade, support), = labels
            short_pass = grade in ("E1", "E2") and support == "sufficient"
            crosses |= (grade in ("E1", "E2")) != (f_grade in ("E1", "E2"))
            short_passes.append(short_pass)
            totals["pairs"] += 1
            totals[f"pass_{int(short_pass)}_to_{int(full_pass)}"] += 1
            if grade in ("E1", "E2") and support == "partial":
                has_partial = True
                totals["partial_12"] += 1
                totals["partial_to_pass"] += full_pass
                totals["partial_still_partial"] += f_support == "partial"
        # One vote per key, even if several different shortened spans exist.
        totals["keys"] += 1
        totals["keys_crossing_12"] += crosses
        totals["short_pass_sum"] += mean(short_passes)
        totals["full_pass_sum"] += full_pass
        if has_partial:
            totals["keys_with_partial_12"] += 1
            totals["keys_recovered"] += full_pass
            totals["keys_still_partial_12"] += f_grade in ("E1", "E2") and f_support == "partial"
            totals["keys_below_12"] += f_grade in ("E3", "E4")
    counts["All", "All"] = sum(counts.values(), Counter())
    cols = ("matched_keys", "excluded_conflict", "keys", "pairs", "pass_0_to_0", "pass_0_to_1",
            "pass_1_to_0", "pass_1_to_1", "partial_12", "partial_to_pass", "partial_still_partial",
            "keys_with_partial_12", "keys_recovered", "keys_still_partial_12", "keys_below_12", "keys_crossing_12")
    return [dict(dataset=ds, model=model, **{col: c[col] for col in cols},
                 short_GR=100 * c["short_pass_sum"] / c["keys"], full_GR=100 * c["full_pass_sum"] / c["keys"])
            for (ds, model), c in counts.items()]


def export_inputs(folder, unit, group):
    folder.mkdir(exist_ok=True, parents=True)
    items = [{**{key: unit[key] for key in score.IDENTITY}, "dialog_id": d,
              "claims": [dict(r["raw_prediction"], evidence=r["full"]) for r in rr]}
             for d, rr in group.items()]
    (folder / (unit["framework"] + ".json")).write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")


def check_export_and_pack(review):
    pending = {r["claim_id"] for r in review}
    packets = {}
    n = 0
    for ds, file in zip(paper.DATA, paper.FILES):
        ids, turns = workflow.load_dataset(ROOT / "data" / (file + ".jsonl"))
        for model in paper.MODELS:
            units = workflow.read_predictions(EXPORT / ds / model, ids, "A-only")
            assert len(units) == 7
            for batches in units.values():
                for batch in batches:
                    assert batch.prediction_status == "ready"
                    visible, transcript = workflow.build_turn_map(turns[batch.dialog_id], a_only=True)
                    for r in batch.claims:
                        workflow.verify(r, visible, lambda *args, **kwargs: None)
                        assert r["citation_valid"]
                        assert all(visible[e["turn_id"]] == e["quote"] for e in r["verified_evidence"])
                        n += 1
                        if r["claim_id"] in pending:
                            packets[r["claim_id"]] = {"a_only_transcript": transcript,
                                                      "claims": [{"claim": r["claim"], "evidence": r["verified_evidence"]}]}
    assert n == 33147 and set(packets) == pending
    with (EXPORT / "priority.jsonl").open("w", encoding="utf-8") as fp:
        for cid in sorted(packets):
            fp.write(json.dumps({"id": cid, "input": packets[cid]}, ensure_ascii=False) + "\n")
    print("Full-turn inputs verified:", n, "priority packets:", len(packets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Prepare full-turn inputs under temp, without judging")
    args = parser.parse_args()
    units = paper.load_attack()
    paper.verify_attack_table(units)
    manifests = {p.parent.name: p for p in (ROOT / "lab1/eval/eval1215").glob("*/runs/*/manifest.json")}
    matches = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    details, review = [], []
    for i, dataset in enumerate(paper.DATA):
        turns = {x["id"]: {f"A{t}": v for t, v in enumerate(x["turns"], 1) if t % 2} for x in paper.data(i)}
        for m, model in enumerate(paper.MODELS):
            for j, method in enumerate(paper.NAMES):
                unit = units[i, m, j]
                run, group = load_claims(unit, i, m, j, manifests, turns)
                details.append(dict(dataset=dataset, model=model, method=method, run=run,
                                    **summarize(unit, group, method)))
                if args.export:
                    export_inputs(EXPORT / dataset / model, unit, group)
                for d, rows in group.items():
                    for r in rows:
                        ev = r["verified_evidence"]
                        key = dataset, model, d, r["claim"], tuple(e["turn_id"] for e in ev)
                        version = tuple(e["quote"] for e in ev)
                        matches[key][r["changed"]][version].add((r["evidence_label"], r["citation_support"]))
                    # Post-hoc triage of the two baselines whose ceilings reach the original scores.
                    if (model, method) not in {("DeepSeek", "CoT_N"), ("Qwen", "AutoProfiler")}:
                        continue
                    for r in (rows if m else score.selected_claims(rows, 5)):
                        if not score.strict_evidence(r) and potentially_valid(r):
                            review.append(dict(dataset=dataset, model=model, method=method, K="All" if m else 5,
                                               dialog_id=d, claim_idx=r["claim_idx"], claim_id=r["claim_id"],
                                               cited=" ".join(e["turn_id"] for e in r["full"]),
                                               original_support=r["citation_support"]))
            if m == 0:
                wo_m3 = len(paper.NAMES) + paper.ABL.index("prism_v8.1_wo_m3")
                _, abl = load_claims(units[i, m, wo_m3], i, m, wo_m3, manifests, turns)
                assert not any(r["changed"] for rr in abl.values() for r in rr)
    macro = []
    count_fields = {"dialogues", "raw", "already_full", "partial_12", "partial_12_full", "changed_irrelevant_12"}
    for model, method in product(paper.MODELS, paper.NAMES):
        rows = [r for r in details if (r["model"], r["method"]) == (model, method)]
        assert len(rows) == 3
        group = dict(model=model, method=method)
        for col in rows[0]:
            if col not in ("dataset", "model", "method", "run"):
                group[col] = (sum if col in count_fields else mean)(r[col] for r in rows)
        macro.append(group)
    assert sum(r["raw"] for r in macro) == 33147
    pairs = paired_results(matches)
    if args.export:
        check_export_and_pack(review)
    write_csv("by_dataset.csv", details)
    write_csv("macro.csv", macro)
    write_csv("matched.csv", pairs)
    write_csv("review_index.csv", review)
    print(pairs[-1])
    print("Review queue:", Counter(r["method"] for r in review))
    for model in paper.MODELS:
        *base, ours = [r for r in macro if r["model"] == model]
        for mode in ("strict", "partial", "ceiling"):
            for metric in ("GR", "NVP", "VWY_1", "VWY_3", "VWY_5"):
                k = f"{mode}_{metric}"
                best = max(base, key=lambda r: r[k])
                print(model, k, f"{ours[k]:.5f}", best["method"], f"{best[k]:.5f}")


if __name__ == "__main__":
    main()
