"""Run the original GPT-6.2-sol medium utility protocol on the whole cohort."""
import os
import subprocess
import sys
import time
from pathlib import Path
from common import CANDIDATES, DATA, DIGEST, JUDGE, LAB, ROOT, STEMS, UTILITY, WORK, lines, log, originals, read, sha
from eval_workflow_utility import JUDGE as UTILITY_JUDGE

SAFE = ROOT / "lab1/eval/eval1215/SpokenWOZ100_qwen/runs/20261211T171408Z-909339f4"
MODEL = "DeepSeek-V4.1-Flash-1214"


def check_inputs():
    rows = originals()
    safe = read(SAFE / "manifest.json")
    assert safe["state"] == "complete" and safe["judge"] == JUDGE and safe["dataset_sha256"] == DIGEST
    assert safe["dialog_ids"] == [row["id"] for row in rows] and len(safe["claim_files"]) == 7
    assert all(UTILITY_JUDGE[k] == v for k, v in JUDGE.items())
    verified = read(WORK / "defense/verified.json")
    assert verified["dataset_sha256"] == DIGEST
    assert verified["methods"] == STEMS
    assert len(verified["sha256"]) == 19
    for file, digest in verified["sha256"].items():
        assert sha(CANDIDATES/file) == digest
    return rows


def check_utility():
    rows = check_inputs()
    ids = [r["id"] for r in rows]
    m = read(UTILITY / "manifest.json")
    assert m["state"] == "complete" and m["dataset_hash"] == DIGEST and m["dialog_ids"] == ids
    assert m["judge"] == UTILITY_JUDGE and m["seed"] == 42 and m["bootstrap"] == 10000
    assert Path(m["safe_pool"]) == SAFE and m["safe_pool_manifest_sha256"] == sha(SAFE/"manifest.json")
    for k, file in (("metrics", "metrics.json"), ("cases", "cases.jsonl"),
                    ("reference", "reference_units.jsonl"), ("judgments", "judgments.jsonl")):
        assert sha(UTILITY/file) == m[k+"_hash"]
    assert set(m["candidates"]) == {*STEMS.values(), "no-defense", "delete-all"}
    for stem in (*STEMS.values(), "no-defense"):
        c = m["candidates"][stem]
        assert c["candidate_jsonl_sha256"] == sha(CANDIDATES/(stem+".jsonl"))
        if stem == "no-defense":
            assert c["candidate_jsonl_sha256"] == DIGEST
        else:
            assert c["defense_model"] == MODEL
    cases = lines(UTILITY/"cases.jsonl")
    assert len(cases) == len({(row["method"],row["dialog_id"]) for row in cases}) == 900
    assert len(lines(UTILITY/"judgments.jsonl")) == 1900
    report = read(UTILITY/"metrics.json")
    assert report["methods"].keys() == m["candidates"].keys()
    assert report["methods"]["no-defense"]["U_comp"] == 1
    assert report["methods"]["delete-all"]["U_comp"] == 0
    return m


def main():
    check_inputs()
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    cmd = [sys.executable, "-B", "-X", "utf8", "-u", str(LAB / "eval/eval_workflow_utility.py"),
           "--dataset", str(DATA), "--candidates-dir", str(CANDIDATES), "--output-dir", str(UTILITY),
           "--safe-pool", str(SAFE), "--roberta-dir", str(LAB/".cache/roberta-base"),
           "--review-size", "20", "--seed", "42", "--bootstrap", "10000", "--timeout", "240", "--attempts", "3"]
    for i, jobs in enumerate([10, 10, 5, 5, 3, 3]):
        manifest = UTILITY / "manifest.json"
        if manifest.exists() and read(manifest)["state"] == "complete":
            break
        log("Utility pass", i+1, "jobs", jobs)
        r = subprocess.run([*cmd, "--jobs", str(jobs)], cwd=ROOT, stdin=subprocess.DEVNULL)
        if r.returncode == 0:
            break
        if i == 5:
            r.check_returncode()
        time.sleep(30*(i+1))
    log("Utility verified", check_utility()["run_id"])


if __name__ == "__main__":
    main()
