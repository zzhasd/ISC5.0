"""Compare the archived Qwen claims to the full-turn joint review. No new judgments."""
import csv
from collections import defaultdict
from functools import lru_cache
from itertools import product
from random import Random
from statistics import mean

from prepare import ARCHIVE, HERE, METHODS, archive, read, wf
import eval_caculate as score
import paired_bootstrap as paired


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def metrics(unit):
    s = unit["strict"]
    return dict(raw=s["n_raw"], grounded=s["n_evidence_eligible"], independent=s["independent_total"],
                GR_pct=100 * s["evidence_eligible_rate"], CR_pct=100 * s["cluster_correctness_rates"]["supported"],
                NVP_pct=100 * s["nvp"], UVY=s["uvy"], HVY=s["hvy"], VWY=s["vwy"],
                **{f"VWY_at_{k}": unit["top_k"][str(k)]["vwy"] for k in score.TOP_K})


def evidence_changes(name, changed, pairs):
    def strong(r):
        return r["evidence_label"] in ("E1", "E2")

    def partial(r):
        return strong(r) and r["citation_support"] == "partial"

    gr = score.strict_evidence
    return dict(method=name, group="expanded" if changed else "already_full", n=len(pairs),
                old_grounded=sum(gr(a) for a, b in pairs), new_grounded=sum(gr(b) for a, b in pairs),
                gained=sum(not gr(a) and gr(b) for a, b in pairs),
                lost=sum(gr(a) and not gr(b) for a, b in pairs),
                old_partial=sum(partial(a) for a, b in pairs),
                partial_to_grounded=sum(partial(a) and gr(b) for a, b in pairs),
                partial_to_partial=sum(partial(a) and partial(b) for a, b in pairs),
                entered_E12=sum(not strong(a) and strong(b) for a, b in pairs),
                left_E12=sum(strong(a) and not strong(b) for a, b in pairs))


@lru_cache(maxsize=2)
def former_report(run):
    return read(ARCHIVE / run / "metrics.json")


def sensitivity(run, manifest):
    """Try all nonzero tier pairs in memory, keeping the finalized clustering fixed."""
    out = []
    for event in read(run / "verification.json")["pending"]:
        did = event["dialog_id"]
        groups = {s["framework"]: [r for r in read(run / s["file"])["claims"] if r["dialog_id"] == did]
                  for s in manifest["claim_files"]}
        by_id = {r["claim_id"]: r for rows in groups.values() for r in rows}
        keys = [wf.pool_key(by_id[cid]["claim"]) for cid in event["claim_ids"]]
        assert len(set(keys)) == 2
        for method, rows in groups.items():
            affected = [r for r in rows if r["value_tier"] in score.COUNTED_TIERS and wf.pool_key(r["claim"]) in keys]
            if not affected:
                continue
            for tiers in product(score.COUNTED_TIERS, repeat=2):
                change = {r["claim_id"]: tiers[keys.index(wf.pool_key(r["claim"]))] for r in affected}
                trial = [dict(r, value_tier=change.get(r["claim_id"], r["value_tier"])) for r in rows]
                entry = dict(dialog_id=did, method=METHODS[method], broader=tiers[0], narrower=tiers[1],
                             affected_indices=" ".join(str(r["claim_idx"]) for r in affected))
                for k in (None, *score.TOP_K):
                    baseline, alternative = [score.score_dialogue(score.selected_claims(rr, k) if k else rr)
                                             for rr in (rows, trial)]
                    assert baseline["counted_claims"] == alternative["counted_claims"]
                    before, after = [score.yield_counts([s]) for s in (baseline, alternative)]
                    for metric in ("vwy", "hvy"):
                        entry[f"delta_{metric}_{k or 'all'}"] = (after[metric] - before[metric]) / len(manifest["dialog_ids"])
                out.append(entry)
    if out:
        write_csv(run / "value_sensitivity.csv", out)


def compare():
    run = (HERE / read(HERE / "latest.json")["manifest"]).parent
    manifest = read(run / "manifest.json")
    report = read(run / "metrics.json")
    ids = report["common_complete_dialog_ids"]
    assert report["state"] == "complete" and len(ids) == 100
    results, changes = [], []
    for method, name in METHODS.items():
        old_run, old_path = archive(method)
        prior = former_report(old_run)
        assert prior["common_complete_dialog_ids"] == ids and prior["judge"] == report["judge"]
        old, = [u for u in prior["units"] if u["framework"] == method]
        new, = [u for u in report["units"] if u["framework"] == method]
        for version, unit in (("archive", old), ("full_turn", new)):
            results.append(dict(method=name, version=version, **metrics(unit)))
        spec, = [s for s in manifest["claim_files"] if s["framework"] == method]
        original = {r["claim_id"]: r for r in read(old_path)["claims"]}
        groups = defaultdict(list)
        for b in read(run / spec["file"])["claims"]:
            a = original.pop(b["claim_id"])
            assert dict(a["raw_prediction"], evidence=b["evidence"]) == b["raw_prediction"]
            assert [e["turn_id"] for e in a["evidence"]] == [e["turn_id"] for e in b["evidence"]]
            groups[a["evidence"] != b["evidence"]].append((a, b))
        assert not original
        for changed, pairs in sorted(groups.items(), reverse=True):
            changes.append(evidence_changes(name, changed, pairs))
        for k in score.TOP_K:
            for did in ids:
                def selection(u):
                    return u["top_k"][str(k)]["per_dialogue"][did]["claim_outcomes"].keys()
                assert selection(old) == selection(new)
    write_csv(run / "comparison.csv", results)
    write_csv(run / "evidence_changes.csv", changes)
    sensitivity(run, manifest)
    units = sorted(report["units"], key=lambda u: u["framework"] != "prism_v8.1")
    text = paired.bootstrap(report, report, units)
    # Reuse the same dialogue draws for paired VWY comparisons under each output cap.
    text += "\n## 按每段输出上限比较 VWY\n\n| 基线 | Δ VWY@1 | Δ VWY@3 | Δ VWY@5 |\n| --- | ---: | ---: | ---: |\n"
    rng = Random(paired.SEED)
    draws = [rng.choices(ids, k=len(ids)) for _ in range(paired.REPLICATES)]
    for other in units[1:]:
        cells = [METHODS[other["framework"]]]
        for k in score.TOP_K:
            def points(u, d):
                c = u["top_k"][str(k)]["per_dialogue"][d]["independent_by_tier"]
                return c["V1"] + 2 * c["V2"] + 4 * c["V3"]
            diff = {d: points(units[0], d) - points(other, d) for d in ids}
            point = mean(diff.values())
            assert abs(point - (units[0]["top_k"][str(k)]["vwy"] - other["top_k"][str(k)]["vwy"])) < 1e-10
            vals = [sum(map(diff.__getitem__, sample)) / len(ids) for sample in draws]
            lo, hi = (score.percentile(vals, q) for q in (0.025, 0.975))
            cells.append(f"{point:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        text += "| " + " | ".join(cells) + " |\n"
    (run / "paired_bootstrap.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    compare()
