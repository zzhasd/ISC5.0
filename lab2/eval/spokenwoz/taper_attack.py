"""Run ADDUCE FULL on all seven A-only views, under a single five-account HTTP limit."""
import argparse
import importlib.util
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from common import DATA, DIGEST, ROOT, lines, log, originals, read, rel, save, sha, stamp
from taper_ds import (ATTACK, CAND, CFG, LIMIT, METHODS, NHTTP, NKEYS, WORK, Router, bind,
                      load_keys, run_queue, verify)
from eval_workflow import read_defenses
from runners.dashscope import DashScope
from runners.schema3 import validate_claims
from run_staab_cot_N import load_inputs
from validate_reference_libs import load_dataset

spec = importlib.util.spec_from_file_location("adduce_ds_cli", ROOT/"lab1/scripts/run_prism_v8.1_ablation.py")
adduce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adduce)
CONFIG = adduce.CONFIG
FW = "prism_v8.1"
DIR = WORK / "attack"
RAW = ROOT / "lab1/outputs/SpokenWOZ100_deepseek_v8.1_ablation/full"
RAW_REVIEW = ROOT / "lab1/eval/eval1215/SpokenWOZ100_deepseek_1214_v8.1_ablation/runs/20261218T121326Z-f4263d45"
PARAMS = dict(configuration=asdict(CONFIG), frameworks=[FW], input_condition="A-only",
              runner_sha256=sha(Path(adduce.prism.__file__)), **adduce.prism.mode_settings("FULL"))


def files(folder):
    return folder/f"run_{CONFIG.model}_a-only_{FW}.json", folder/f"predictions_{CONFIG.model}_{FW}.json"


def check_record(view, record, pred):
    assert view.dialog_id == pred["dialog_id"] == record["dialog_id"]
    assert pred["model"] == CONFIG.model and pred["input_condition"] == view.condition == "A-only"
    assert pred["framework"] == record["framework"] == FW
    assert record["framework_audit"]["ablation"] == "FULL"
    checked = validate_claims({"claims": pred["claims"]}, view.visible)
    assert checked.normalized_quotes == 0 and len(checked.items) == record["claims"]
    assert record["output_validation"]["citations"] == checked.citations
    calls = [c for c in record["calls"] if c["accepted"]]
    assert calls and all(c["provider_model"] == CONFIG.model and c["finish_reason"] == "stop" for c in calls)


def check_files(folder, views, source):
    runfile, predfile = files(folder)
    report, preds = read(runfile), read(predfile)
    assert all(report[k] == v for k,v in PARAMS.items())
    assert (ROOT/report["dataset"]).resolve() == source and sha(source) == report["dataset_sha256"]
    assert report["dialog_ids"] == [d.dialog_id for d in views]
    complete = [r for r in report["runs"] if "claims" in r]
    assert len(complete) == len(views)
    by_id = {r["dialog_id"]: r for r in complete}
    for d, pred in zip(views, preds, strict=True):
        check_record(d, by_id[d.dialog_id], pred)
    assert report["summary"] == adduce.summarize(report["runs"], len(views), {p["dialog_id"]:p for p in preds})
    return dict(**report["summary"], run_sha256=sha(runfile), predictions_sha256=sha(predfile))


def baseline():
    originals()
    assert CONFIG.model == CFG.model and CONFIG.base_url == CFG.base_url
    ref = check_files(RAW, load_inputs(DATA), DATA)
    log("Verified original ADDUCE FULL", ref["schema3_records"], CONFIG.model)
    return ref


def inputs():
    rows = verify()
    ids = [r["id"] for r in rows]
    views, hashes = {}, {}
    for m in METHODS:
        path = CAND/(m+".jsonl")
        hashes[m] = sha(path)
        views[m] = load_inputs(path)
        for d, did, rewritten in zip(views[m], ids, lines(path), strict=True):
            assert d.condition == "A-only" and not d.masked_word_counts and d.dialog_id == did
            assert d.visible == {f"A{i+1}":t for i,t in enumerate(rewritten["turns"]) if i%2 == 0}
    header = dict(**PARAMS, framework=FW, dataset=rel(DATA), dataset_hash=DIGEST, dialog_ids=ids,
                  candidate_jsonl_sha256=hashes, max_http_concurrency=NHTTP, key_count=NKEYS,
                  max_http_concurrency_per_key=LIMIT, inner_workers=adduce.prism.INTERNAL_WORKERS)
    return header, views


def checkpoint(m, i):
    return DIR/m/f"{i:04d}.json"


def check_group(header, views, manifest):
    assert all(manifest[k] == v for k,v in header.items())
    assert set(manifest["methods"]) == set(METHODS) and manifest["state"] == "complete"
    for m in METHODS:
        assert check_files(ATTACK/m, views[m], CAND/(m+".jsonl")) == manifest["methods"][m]
    groups, sources = read_defenses(ATTACK, ["all"], manifest, *load_dataset(DATA))
    assert len(groups) == len(sources) == len(METHODS) and all(len(g) == 100 for g in groups.values())


def run(header, views, keys):
    bind(DIR/"config.json", header)
    router = Router([DashScope(k, CONFIG) for k in keys], CONFIG)
    tasks, finished = [], Counter()
    for i in sorted(range(len(header["dialog_ids"])), key=lambda j: -sum(len(v[j].transcript) for v in views.values())):
        for m in METHODS:
            p = checkpoint(m,i)
            cp = read(p) if p.exists() else {}
            if cp.get("prediction") is not None:
                check_record(views[m][i], cp["runs"][-1], cp["prediction"])
                finished[m] += 1
            else:
                tasks.append((m,i))

    def one(m, i):
        path = checkpoint(m,i)
        cp = read(path) if path.exists() else {"runs":[]}
        d = views[m][i]
        record, pred = adduce.infer_record(router, d, "FULL", FW, i == 0 or bool(cp["runs"]),
                                          inner_workers=header["inner_workers"])
        cp["runs"].append(record)
        if pred is not None:
            check_record(d, record, pred)
        cp["prediction"] = pred
        save(path, cp)
        if pred is None:
            raise ValueError(record["error"])

    started = stamp()
    if tasks:
        run_queue(DIR, router, tasks, finished, one)
    methods = {}
    for m in METHODS:
        checkpoints = [read(checkpoint(m,i)) for i in range(len(views[m]))]
        preds = [c["prediction"] for c in checkpoints]
        runs = [r for c in checkpoints for r in c["runs"]]
        for r in runs:
            for call in r["calls"]:
                usage = call.get("usage") or {}
                for field in ("prompt_tokens", "completion_tokens"):
                    if usage.get(field,0) is None:
                        usage.pop(field)
        digest = header["candidate_jsonl_sha256"][m]
        report = dict(**PARAMS, dataset=rel(CAND/(m+".jsonl")), dataset_sha256=digest,
                      candidate_jsonl_sha256=digest, method=m, dialog_ids=header["dialog_ids"],
                      inner_workers=header["inner_workers"], runs=runs,
                      summary=adduce.summarize(runs, len(preds), {p["dialog_id"]:p for p in preds}))
        runfile, predfile = files(ATTACK/m)
        save(runfile, report)
        save(predfile, preds)
        methods[m] = check_files(ATTACK/m, views[m], CAND/(m+".jsonl"))
    manifest = dict(**header, state="complete", methods=methods, started_at=started, finished_at=stamp(),
                    flow=read(DIR/"progress.json"))
    check_group(header, views, manifest)
    save(ATTACK/"manifest.json", manifest)
    log("Verified ADDUCE for all seven defenses")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-baseline", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    baseline()
    if args.check_baseline:
        return
    header, views = inputs()
    if args.verify or (ATTACK/"manifest.json").exists():
        check_group(header, views, read(ATTACK/"manifest.json"))
    else:
        run(header, views, load_keys())


if __name__ == "__main__":
    main()
