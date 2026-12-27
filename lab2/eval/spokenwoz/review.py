"""Use Lab 1's defense mode and audit submitted evidence and correctness contexts."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from common import DATA, DIGEST, JUDGE, ROOT, STEMS, WORK, log, originals, read, rel, save, sha
from attack import (BASE_RUNS, CONFIG, FRAMEWORKS, HISTORY, baseline, files, folder, inputs, many,
                    name, validate_group, validate_output)
from compare_appended_run import verify_judge_requests
from eval_caculate import score_cohort
from eval_workflow import JUDGE_EFFORT, JUDGE_MODEL

RAW = "no-defense"


def review_folder(fw):
    return ROOT / "lab1/eval/defense" / name(fw)


def latest(fw):
    folder_ = review_folder(fw)
    ref = folder_/"latest.json"
    if not ref.exists():
        return None
    manifest = (folder_/read(ref)["manifest"]).resolve()
    assert manifest.parent.parent == folder_/"runs" and manifest.name == "manifest.json"
    return manifest.parent


def audit_entry(directory, fw, ids, method=None):
    m = read(directory/"manifest.json")
    metrics_path = directory/"metrics.json"
    metrics = read(metrics_path)
    assert m["state"] == metrics["state"] == "complete" and directory.name == m["run_id"] == metrics["run_id"]
    assert m["judge"] == metrics["judge"] == JUDGE and m["input_condition"] == "A-only"
    assert Path(m["dataset"]).resolve() == DATA and sha(DATA) == m.get("dataset_sha256", DIGEST) == DIGEST
    assert ids == m["dialog_ids"] == metrics["requested_dialog_ids"] == metrics["common_complete_dialog_ids"]
    unit_name = fw if method is None else f"{fw}@{method}"
    item, = [r for r in m["claim_files"] if r["framework"] == unit_name]
    unit, = [u for u in metrics["units"] if u["framework"] == unit_name]
    claim_path = directory/item["file"]
    doc = read(claim_path)
    assert all((r["framework"], r["model"], r["input_condition"]) == (unit_name, CONFIG.model, "A-only")
               for r in (item, unit, doc))
    assert doc.get("defense") == unit.get("defense") == item.get("defense")
    directory_in = baseline(fw) if method is None else folder(fw)/method
    run, prediction = files(directory_in, fw)
    if method is None:
        assert "defense" not in item and directory == HISTORY / BASE_RUNS[fw]
        digest = DIGEST
    else:
        assert set(m["defense_methods"]) == set(STEMS) and len(m["claim_files"]) == len(metrics["units"]) == 7
        assert Path(m["predictions_dir"]) == folder(fw) and m["dataset_sha256"] == DIGEST
        assert "append_from" not in m
        detail = item["defense"]
        assert detail["method"] == method and detail["framework"] == fw
        assert Path(detail["predictions_dir"]) == directory_in
        digest = detail["candidate_jsonl_sha256"]
        assert sha(Path(detail["dataset"])) == digest
        assert sha(run) == detail["run_sha256"] and sha(prediction) == detail["predictions_sha256"]
    by_id = {did:[] for did in ids}
    assert len(doc["claims"]) == item["n_raw"] == unit["registered_n_raw"]
    for c in doc["claims"]:
        assert c["evaluation_status"] == "complete" and c["citation_valid"] is True
        by_id[c["dialog_id"]].append(c)
    for did, row, pred in zip(ids, doc["dialogues"], read(prediction), strict=True):
        assert row["dialog_id"] == pred["dialog_id"] == did
        assert row["prediction_status"] == "ready" and row["evaluation_status"] == "complete"
        assert row["n_raw"] == len(by_id[did])
        assert [r["raw_prediction"] for r in sorted(by_id[did],key=lambda r:r["claim_idx"])] == pred["claims"]
    scores = score_cohort(by_id, ids)
    assert scores == unit["strict"] and scores["d"] == len(ids)
    counts = [[scores["per_dialogue"][did]["independent_by_tier"][tier] for tier in ("V1","V2","V3")] for did in ids]
    assert sum(a+2*b+4*c for a,b,c in counts)/len(ids) == scores["vwy"]
    assert sum(b+c for a,b,c in counts)/len(ids) == scores["hvy"]
    return dict(candidate_jsonl_sha256=digest, unit=unit_name, source_run=directory.name,
                source_metrics=rel(metrics_path), source_sha256=sha(metrics_path), claims_sha256=sha(claim_path),
                predictions_sha256=sha(prediction), run_sha256=sha(run), vwy=scores["vwy"], hvy=scores["hvy"],
                independent_by_tier=scores["independent_by_tier"], tier_counts_in_dialog_order=counts)


def check_baselines():
    ids = [r["id"] for r in originals()]
    result = {}
    for fw in FRAMEWORKS:
        validate_output(baseline(fw), fw, many.load_inputs(DATA))
        result[fw] = entry = audit_entry(HISTORY/BASE_RUNS[fw],fw,ids)
        log("Frozen",fw,"VWY",entry["vwy"],"HVY",entry["hvy"])
    return result


def run_review(fw):
    for i, jobs in enumerate([20, 15, 10, 10, 5, 3]):
        run_dir = latest(fw)
        if run_dir and read(run_dir/"manifest.json")["state"] == "complete":
            return
        log("Defense review", fw, "attempt", i+1)
        cmd = [sys.executable, "-B", "-X", "utf8", "-u", str(ROOT/"lab1/eval/eval_workflow.py"),
               "--dataset", str(DATA), "--predictions-dir", str(folder(fw)), "--input-condition", "A-only",
               "--defense", "all", "--output-dir", str(review_folder(fw)),
               "--jobs", str(jobs), "--attempts", "4", "--timeout", "240"]
        result = subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL)
        if not result.returncode:
            return
        if result.returncode == 2 or i == 5:
            result.check_returncode()
        time.sleep(30*(i+1))


def audit_review(fw, ids):
    directory = latest(fw)
    checked, launched, reused = verify_judge_requests(directory)
    assert checked > 0 and reused == 0
    entries = {stem:audit_entry(directory, fw, ids, m) for m, stem in STEMS.items()}
    return dict(privacy_run=directory.name, privacy_manifest_sha256=sha(directory/"manifest.json"),
                judge_responses_checked=checked, judge_invocations=launched, methods=entries)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-baseline", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    assert (JUDGE_MODEL, JUDGE_EFFORT) == (JUDGE["model"], JUDGE["reasoning_effort"])
    controls = check_baselines()
    if args.check_baseline:
        return
    ids, views = inputs()
    for fw in FRAMEWORKS:
        validate_group(fw,ids,views,read(folder(fw)/"manifest.json"))
    for fw in FRAMEWORKS:
        if not args.verify:
            run_review(fw)
        audit = audit_review(fw,ids)
        audit["methods"][RAW] = controls[fw]
        if not args.verify:
            save(WORK/"review"/(fw+".json"), audit)
        log("Verified",fw,"requests",audit["judge_responses_checked"])


if __name__ == "__main__":
    main()
