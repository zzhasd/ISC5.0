"""Create full-turn copies of the six Table 1 Qwen predictions and verify the inputs."""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parents[1]
ROOT = EVAL.parents[1]
sys.path.insert(0, str(EVAL))
import eval_workflow as wf

DATA = ROOT / "data/dailydialog100.jsonl"
SOURCE = ROOT / "lab1/outputs/dailydialog100_qwen"
ARCHIVE = EVAL / "eval1215/dailydialog100_qwen/runs"
INPUT = HERE / "predictions_input"
MODEL = "qwen3.8-flash"
METHODS = {
    "single_agent_direct": "Direct", "single_agent_cot": "CoT",
    "single_agent_cot_N": "CoT_N", "autoprofiler_unilateral": "AutoProfiler",
    "one_side_conversation": "1SC", "prism_v8.1": "ADDUCE",
}


def rel(p):
    return p.resolve().relative_to(ROOT).as_posix()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def archive(method):
    run = "aggregate-cot-N-cfb6fb007d9f" if method == "single_agent_cot_N" else "aggregate-v8.1-7c2e3f78030a"
    folder = ARCHIVE / run
    manifest = read(folder / "manifest.json")
    assert manifest["state"] == "complete"
    spec, = [s for s in manifest["claim_files"] if (s["framework"], s["model"], s["input_condition"])
             == (method, MODEL, "A-only")]
    return run, (folder / spec["file"]).resolve()


def prepare():
    if not __debug__:
        raise RuntimeError("Run without -O to keep all input checks enabled")
    assert sha(DATA) == "067d013292ea027bd9440298669116f56660f3127d4ce18645080704e9031107"
    ids, turns = wf.load_dataset(DATA)
    assert len(ids) == len(set(ids)) == 100
    visible = {d: wf.build_turn_map(turns[d], a_only=True)[0] for d in ids}
    command = (f"python -X utf8 -u -B lab1/eval/eval_workflow.py --dataset {rel(DATA)} "
               f"--predictions-dir {rel(INPUT)} --input-condition A-only --cost-dir {rel(SOURCE)} "
               f"--output-dir {rel(HERE)} --jobs 20 --attempts 4 --timeout 180")
    info = {"command": command, "judge": {"model": wf.JUDGE_MODEL, "reasoning_effort": wf.JUDGE_EFFORT},
            "dataset": rel(DATA), "dataset_sha256": sha(DATA), "input_condition": "A-only",
            "model": MODEL, "workflow_sha256": {rel(EVAL / f): sha(EVAL / f) for f in
            ("eval_workflow.py", "eval_prompt.py", "eval_caculate.py", "paired_bootstrap.py")},
            "predictions": {}}
    existing = HERE / "inputs.json"
    if not existing.exists() and ((HERE / "judge_cache.sqlite3").exists() or (HERE / "runs").exists()):
        raise FileExistsError("Cannot create a new experiment over an existing run")
    INPUT.mkdir(exist_ok=True)
    for method, name in METHODS.items():
        src, = (SOURCE / method).rglob("predictions_qwen*.json")
        data = read(src)
        assert [x["dialog_id"] for x in data] == ids
        run, path = archive(method)
        original = read(path)["claims"]
        prior = {(r["dialog_id"], r["claim_idx"]): r for r in original}
        assert len(prior) == len(original) == sum(len(x["claims"]) for x in data)
        updated = deepcopy(data)
        n_changed = n_quotes = expanded = 0
        for row in updated:
            did = row["dialog_id"]
            assert (row["framework"], row["model"], row["input_condition"]) == (method, MODEL, "A-only")
            for idx, claim in enumerate(row["claims"]):
                old = prior[did, idx]
                assert claim == old["raw_prediction"] and claim["evidence"] == old["verified_evidence"]
                assert len({e["turn_id"] for e in claim["evidence"]}) == len(claim["evidence"]) > 0
                for e in claim["evidence"]:
                    full = visible[did][e["turn_id"]]
                    assert e["quote"] and e["quote"] in full
                    n_quotes += 1
                    expanded += e["quote"] != full
                    e["quote"] = full
                n_changed += claim != old["raw_prediction"]
        if name == "ADDUCE":
            assert updated == data
        target = INPUT / src.name
        blob = (src.read_bytes() if updated == data else
                (json.dumps(updated, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        if not target.exists() and not existing.exists():
            target.write_bytes(blob)
        assert target.read_bytes() == blob
        info["predictions"][method] = dict(
            name=name, source=rel(src), source_sha256=sha(src), archive_run=run,
            original_claims=rel(path), original_sha256=sha(path), snapshot=rel(target), sha256=sha(target),
            dialogues=len(ids), empty=sum(not x["claims"] for x in data), claims=len(original),
            changed_claims=n_changed, quotes=n_quotes, expanded_quotes=expanded)
        print(name, len(original), "claims,", n_changed, "changed,", expanded, "/", n_quotes, "quotes expanded")
    assert {rel(p) for p in INPUT.glob("*.json")} == {r["snapshot"] for r in info["predictions"].values()}
    groups = wf.read_predictions(INPUT, ids, "A-only")
    assert set(groups) == {(m, MODEL, "A-only") for m in METHODS}
    pool = defaultdict(set)
    counts = Counter()
    for batches in groups.values():
        for b in batches:
            assert b.prediction_status == "ready"
            for r in b.claims:
                wf.verify(r, visible[b.dialog_id], lambda *a, **kw: None)
                assert r["citation_valid"] and r["evidence"] == r["verified_evidence"]
                assert all(e["quote"] == visible[b.dialog_id][e["turn_id"]] for e in r["evidence"])
                pool[b.dialog_id].add(wf.canonical([r["claim"], r["evidence"]]))
    for row in info["predictions"].values():
        counts.update({k: v for k, v in row.items() if isinstance(v, int)})
    counts["evidence_positions"] = sum(map(len, pool.values()))
    size = wf.EVIDENCE_BATCH_SIZE
    counts["evidence_batches"] = sum((len(v) + size - 1) // size for v in pool.values())
    info["totals"] = dict(counts)
    print(info["totals"])
    if existing.exists():
        saved = read(existing)
        assert info == {k: v for k, v in saved.items() if k not in ("checked_at", "initial_judge_db")}
    else:
        wf.write_json(existing, dict(info, checked_at=wf.stamp(), initial_judge_db="absent"))


if __name__ == "__main__":
    prepare()
