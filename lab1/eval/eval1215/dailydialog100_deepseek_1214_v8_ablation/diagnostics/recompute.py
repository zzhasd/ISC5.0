"""Offline checks for the four PRISM v8 ablations and their historical full model.
Run with Python 3.11. Only the diagnostic files next to this script are written.
"""
import json
import sys
from collections import Counter
from pathlib import Path
from random import Random

OUT = Path(__file__).resolve().parent
EVAL = OUT.parents[2]
ROOT = EVAL.parents[1]
sys.path.insert(0, str(EVAL))
import eval_caculate as score
import eval_workflow as flow

read = score.read_json
ARCHIVE = OUT.parent
RUN = (ARCHIVE / read(ARCHIVE / "latest.json")["manifest"]).parent
REFERENCE = ROOT / read(RUN / "manifest.json")["append_from"]
WEIGHT = {"V1": 1, "V2": 2, "V3": 4}
IDS = read(RUN / "manifest.json")["dialog_ids"]
assert len(IDS) == len(set(IDS)) == 100
SAMPLES = Random(1208)
DRAWS = [SAMPLES.choices(range(len(IDS)), k=len(IDS)) for _ in range(10_000)]


def comparison(base, candidate):
    delta = [y - x for x, y in zip(base, candidate, strict=True)]
    boot = sorted(sum(delta[j] for j in draw) / len(IDS) for draw in DRAWS)
    return dict(full=sum(base) / len(IDS), ablated=sum(candidate) / len(IDS),
                change=sum(delta) / len(IDS),
                ci95=[round(score.percentile(boot, p), 4) for p in (.025, .975)],
                wins=sum(d > 0 for d in delta), ties=delta.count(0), losses=sum(d < 0 for d in delta))


def value(result):
    return sum(result["independent_by_tier"][t] * w for t, w in WEIGHT.items())


def by_dialogue(result):
    return [value(result["per_dialogue"][d]) for d in IDS]


def load(i):
    run = RUN if i else REFERENCE
    framework = f"prism_v8_wo_m{i}" if i else "prism_v8"
    report = read(run / "metrics.json")
    assert report["common_complete_dialog_ids"] == report["requested_dialog_ids"] == IDS
    unit, = [u for u in report["units"] if u["framework"] == framework]
    entry, = [e for e in read(run / "manifest.json")["claim_files"] if e["framework"] == framework]
    rows = {d: [] for d in IDS}
    for r in read(run / entry["file"])["claims"]:
        rows[r["dialog_id"]].append(r)
    strict = unit["strict"]
    assert strict == score.score_cohort(rows, IDS)
    assert unit["top_k"] == score.score_top_k(rows, IDS)
    kept = {d: [r for r in rows[d] if r["claim_id"] in strict["per_dialogue"][d]["counted_claims"]] for d in IDS}
    base = ROOT / "lab1" / "outputs"
    logdir = (base / "dailydialog100_deepseek_v8_ablation" / f"wo_m{i}" if i else
              base / "dailydialog100_deepseek" / "prism_v8")
    log, = logdir.glob("run_*.json")
    successes = {a["dialog_id"]: a for a in read(log)["runs"] if "claims" in a}
    assert all(successes[d]["claims"] == len(rows[d]) for d in IDS)
    return unit, rows, kept, {d: v["framework_audit"] for d, v in successes.items()}


def cap(rows, key):
    # Stress tests on already counted claims. A shared citation set is not an equivalence judgment.
    best = {}
    for row in rows:
        k = key(row)
        best[k] = max(best.get(k, 0), WEIGHT[row["value_tier"]])
    return sum(best.values())


def turns(row):
    return tuple(sorted(e["turn_id"] for e in row["verified_evidence"]))


def stress(kept):
    return {
        "one_per_normalized_text": [cap(kept[d], lambda r: flow.pool_key(r["claim"]).casefold()) for d in IDS],
        "one_per_identical_turn_set": [cap(kept[d], turns) for d in IDS],
        "cap_V3_only": [sum(WEIGHT[r["value_tier"]] for r in kept[d] if r["value_tier"] != "V3")
                        + 4 * int(any(r["value_tier"] == "V3" for r in kept[d])) for d in IDS],
        "one_per_tier": [cap(kept[d], lambda r: r["value_tier"]) for d in IDS],
        "best_one_any_tier": [cap(kept[d], lambda r: 0) for d in IDS],
    }


def same_count(base, variant):
    # Match before looking at any judge label. Rebuild the retained cluster graph
    # with the project's official Top K selector before computing the strict score.
    sizes = {d: min(len(base[d]), len(variant[d])) for d in IDS}
    summaries = [score.score_cohort({d: score.selected_claims(group[d], sizes[d]) for d in IDS}, IDS)
                 for group in (base, variant)]
    assert all(z["n_raw"] == sum(sizes.values()) for z in summaries)
    return dict(n_each=sum(sizes.values()), nonempty=sum(k > 0 for k in sizes.values()),
                vwy=comparison(*map(by_dialogue, summaries)),
                nvp=[s["nvp"] for s in summaries], hvy=[s["hvy"] for s in summaries])


def collect():
    groups = [load(i) for i in range(5)]
    base_unit, base_rows, base_kept, base_audits = groups[0]
    base_stress = stress(base_kept)
    pairs = {}
    units = {}
    for i, (unit, rows, kept, audits) in enumerate(groups):
        name = unit["framework"]
        s = unit["strict"]
        stage = Counter()
        for a in audits.values():
            for key in ("stage1a_merged_count", "stage1_hv_gap_count", "stage2_compiled_count", "stage3_direct_accept",
                        "stage3_flagged_for_repair", "stage4_repaired_accepted", "stage5_residual_accepted",
                        "stage6_pre_utility_count", "final_count"):
                if key in a:
                    stage[key] += a[key]
            for key in ("stage3_dropped", "tiered_conf_dropped"):
                if key in a:
                    stage[key] += len(a[key])
        units[name] = dict(tiers=s["independent_by_tier"], counted=s["independent_total"],
                           raw=s["n_raw"], vwy=s["vwy"], hvy=s["hvy"], nvp=s["nvp"],
                           strict_evidence_rate=s["evidence_eligible_rate"], diagnostics=s["diagnostic_counts"],
                           points_per_raw=s["weighted_total"]/s["n_raw"], stage_counts=dict(stage),
                           v3_by_dialogue={d: [r["claim_idx"] for r in kept[d] if r["value_tier"]=="V3"]
                                           for d in IDS if any(r["value_tier"]=="V3" for r in kept[d])})
        if not i:
            continue
        top = {}
        for k in ("1", "3", "5"):
            x, y = (u["top_k"][k] for u in (base_unit, unit))
            top[k] = dict(n=[x["n_raw"], y["n_raw"]], vwy=comparison(by_dialogue(x), by_dialogue(y)))
        sensitivity = {k: comparison(base_stress[k], other) for k, other in stress(kept).items()}
        traced = []
        for did in IDS:
            for dropped in base_audits[did]["stage3_dropped"]:
                for row in kept[did]:
                    if (flow.pool_key(dropped["claim"]).casefold() == flow.pool_key(row["claim"]).casefold()
                            and tuple(sorted(dropped["turns"])) == turns(row)):
                        traced.append(dict(dialog_id=did, claim_idx=row["claim_idx"], claim=row["claim"],
                                           turn_ids=turns(row), evidence=row["evidence_label"],
                                           verdict=row["correctness"], tier=row["value_tier"],
                                           full_drop=dropped["defect"]))
        pairs[name] = dict(all=comparison(by_dialogue(base_unit["strict"]), by_dialogue(s)),
                           top_k=top, matched=same_count(base_rows, rows), stress_tests=sensitivity,
                           full_stage3_drop_matches=traced,
                           upstream_1a_different_count=sum(audits[d]["stage1a_merged_count"] !=
                                                           base_audits[d]["stage1a_merged_count"] for d in IDS),
                           weighted_delta_by_tier={t: w*(s["independent_by_tier"][t] -
                               base_unit["strict"]["independent_by_tier"][t]) for t,w in WEIGHT.items()})
    examples = {}
    for d in ("test_339", "test_369", "test_651", "validation_204", "validation_861", "test_114"):
        examples[d] = {u["framework"]: [dict(idx=r["claim_idx"], text=r["claim"], tier=r["value_tier"],
                                             cited=turns(r)) for r in kept[d]]
                       for u, _, kept, _ in (groups[0], groups[3])}
    return dict(historical=REFERENCE.name, aggregate=RUN.name, n=len(IDS), delta="ablated minus full",
                resampling=dict(seed=1208, paired_dialogues=100, draws=10000), models=units,
                comparisons=pairs, counted_examples=examples)


if __name__ == "__main__":
    result = collect()
    (OUT / "checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    for name, p in result["comparisons"].items():
        print(name, "all", p["all"], "matched", p["matched"])
