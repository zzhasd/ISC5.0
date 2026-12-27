"""Run 21 independent Qwen batches in sequence, resuming each from dialogue checkpoints."""
import argparse
import hashlib
import importlib.util
import json
import threading
import time
import urllib.request
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path

from common import (CANDIDATES, DATA, DIGEST, ROOT, STEMS, UTILITY, WORK, Gate, key_from, lines,
                    log, originals, read, rel, save, sha, stamp)
from utility import check_utility
import run_inference_pilot as single
import run_staab_cot_N as many
from runners import staab_cot
from runners.dashscope import ApiError, DashScope, ModelConfig, _NoRedirect
from runners.schema3 import validate_claims
from eval_workflow import read_defenses
from validate_reference_libs import load_dataset

spec = importlib.util.spec_from_file_location("adduce_cli", ROOT/"lab1/scripts/run_prism_v8.1_ablation.py")
adduce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adduce)
CONFIG = adduce.CONFIG = many.CONFIG = ModelConfig()
ADDUCE, COT, COT_N = "prism_v8.1", "single_agent_cot", "single_agent_cot_N"
FRAMEWORKS = {ADDUCE: "prismv8.1", COT: "singleagentcot", COT_N: "singleagentcot_N"}
MODULES = {ADDUCE: adduce.prism, COT: staab_cot, COT_N: many.cot}
MAX = 15
N = 17
BASE = ROOT / "lab1/outputs/SpokenWOZ100_qwen"
HISTORY = ROOT / "lab1/eval/eval1215/SpokenWOZ100_qwen/runs"
BASE_RUNS = {ADDUCE: "20261218T195723Z-821c706c", COT: "20261211T171408Z-909339f4",
             COT_N: "20261220T100134Z-b6b406cf"}


def name(fw):
    return f"SpokenWOZ100_{FRAMEWORKS[fw]}_8_Algorithm_deepseek_qwen"


def folder(fw):
    return ROOT / "lab1/outputs" / name(fw)


def baseline(fw):
    return BASE / fw / "full" if fw == ADDUCE else BASE / fw


def files(path, fw):
    tag = CONFIG.model
    if fw == ADDUCE:
        return path/f"run_{tag}_a-only_{fw}.json", path/f"predictions_{tag}_{fw}.json"
    return path/f"run_{tag}_a-only.json", path/f"predictions_{tag}_{fw}_a-only.json"


class Limit(Gate):
    """All three clients, including forked ADDUCE calls, share this account gate."""
    def __init__(self):
        super().__init__("Qwen", MAX)
        self.local = threading.local()

    def enter(self):
        try:
            self.local.epoch = super().enter()
        except RuntimeError as e:
            raise ApiError(str(e), retryable=False, kind="not_sent") from None

    def leave(self, error):
        super().leave(self.local.epoch, error)


class Qwen(DashScope):
    def __init__(self, key, gate):
        super().__init__(key, CONFIG)
        self.gate = gate
        self._opener = urllib.request.build_opener(_NoRedirect(), many.StreamRequest())

    def fork(self):
        return Qwen(self._api_key, self.gate)

    def complete(self, messages, stage, schema):
        self.gate.enter()
        failure = None
        try:
            answer, meta = super().complete(messages, stage, schema)
            if meta["provider_model"] != CONFIG.model:
                raise ApiError(f"Qwen returned model {meta['provider_model']!r}", retryable=False)
            return answer, meta
        except ApiError as exc:
            failure = exc
            raise
        finally:
            self.gate.leave(failure)


def validate_output(path, fw, views, config=None):
    run_path, pred_path = files(path, fw)
    run, predictions = read(run_path), read(pred_path)
    assert run["configuration"] == asdict(CONFIG) and run["input_condition"] == "A-only"
    assert run["dialog_ids"] == [d.dialog_id for d in views] == [r["dialog_id"] for r in predictions]
    assert run["frameworks"] == [fw]
    if config is not None:
        assert all(run[k] == v for k,v in config.items())
    else:
        assert (ROOT / run["dataset"]).resolve() == DATA and run.get("dataset_sha256", DIGEST) == DIGEST
    if fw == ADDUCE:
        assert run["runner_sha256"] == sha(Path(adduce.prism.__file__))
        assert all(run[k] == v for k, v in adduce.prism.mode_settings("FULL").items())
    if fw == COT_N:
        assert run["n"] == N and run["algorithm_sha256"] == sha(Path(many.cot.__file__))
        assert run["summary"]["samples"] == len(views)*N
    assert run["summary"]["schema3_records"] == run["summary"]["expected_records"] == len(views)
    completed = [r for r in run["runs"] if "claims" in r]
    assert len(completed) == len(views)
    by_id = {r["dialog_id"]:r for r in completed}
    counts = Counter()
    for d, pred in zip(views, predictions, strict=True):
        record = by_id[d.dialog_id]
        assert pred["framework"] == record["framework"] == fw
        assert pred["input_condition"] == "A-only" and pred["model"] == CONFIG.model
        checked = validate_claims({"claims":pred["claims"]}, d.visible)
        assert checked.normalized_quotes == 0 and record["claims"] == len(checked.items)
        assert record["output_validation"]["citations"] == checked.citations
        if fw == ADDUCE:
            assert record["framework_audit"]["ablation"] == "FULL"
        if fw == COT_N:
            if config is not None:
                assert not record.get("reused_samples")
            counts.update(many.check_record(d, record, pred, N))
        assert all(c["provider_model"] == CONFIG.model and c["finish_reason"] == "stop"
                   for c in record["calls"] if c["accepted"])
    if fw == COT_N:
        assert counts["verified_claims"] == run["summary"]["verified_claims"]
        ids = [c["request_id"] for r in completed for c in r["calls"] if c["stage"] == "staab_cot" and c["accepted"]]
        assert len(set(ids)) == len(ids) == len(views)*N and all(ids)
    return dict(**run["summary"], run_sha256=sha(run_path), predictions_sha256=sha(pred_path))


def inputs():
    m = check_utility()
    ids = m["dialog_ids"]
    cases = {(x["method"], x["dialog_id"]):x for x in lines(UTILITY/"cases.jsonl")}
    views = {}
    for method, stem in STEMS.items():
        source = CANDIDATES / (stem+".jsonl")
        views[method] = many.load_inputs(source)
        assert [d.dialog_id for d in views[method]] == ids
        for orig, row, d in zip(originals(), lines(source), views[method], strict=True):
            before, after = orig["turns"], row["turns"]
            assert {**orig, "turns": after} == row and len(before) == len(after) and before[1::2] == after[1::2]
            assert d.visible == cases[stem,d.dialog_id]["rewritten_a"]
            assert d.condition == "A-only" and not d.masked_word_counts
    return ids, views


def header(fw, ids):
    result = dict(dataset=rel(DATA), dataset_hash=DIGEST, dialog_ids=ids, framework=fw,
                  configuration=asdict(CONFIG), input_condition="A-only", candidate_stems=STEMS,
                  candidate_jsonl_sha256={k:sha(CANDIDATES/(s+".jsonl")) for k,s in STEMS.items()},
                  utility_manifest=rel(UTILITY/"manifest.json"), utility_manifest_sha256=sha(UTILITY/"manifest.json"),
                  max_http_concurrency=MAX, max_http_concurrency_per_key=MAX, key_count=1,
                  concurrency_levels=[3,5,10,15], algorithm_sha256=sha(Path(MODULES[fw].__file__)))
    if fw == COT_N:
        result["n"] = N
    if fw == ADDUCE:
        result.update(adduce.prism.mode_settings("FULL"), inner_workers=1)
    return result


def settings(h, method, rows):
    fw = h["framework"]
    digest = h["candidate_jsonl_sha256"][method]
    config = dict(configuration=asdict(CONFIG), dataset=rel(CANDIDATES/(STEMS[method]+".jsonl")),
                  dataset_sha256=digest, candidate_jsonl_sha256=digest, method=method,
                  dialog_ids=h["dialog_ids"], frameworks=[fw], input_condition="A-only",
                  concurrency_levels=h["concurrency_levels"], algorithm_sha256=h["algorithm_sha256"],
                  input_sha256=hashlib.sha256(json.dumps([d.transcript for d in rows]).encode()).hexdigest())
    if fw == ADDUCE:
        config.update(adduce.prism.mode_settings("FULL"), inner_workers=1, runner_sha256=h["algorithm_sha256"])
    if fw == COT_N:
        config["n"] = N
    return config


def process(fw, d, cp, key, gate, capture):
    if fw == COT_N:
        return many.process(d, N, cp, key, gate, log)
    obj = read(cp) if cp.exists() else {"runs": []}
    assert not obj.get("prediction")
    client = Qwen(key, gate)
    if fw == ADDUCE:
        r, pred = adduce.infer_record(client, d, "FULL", fw, capture, inner_workers=1)
    else:
        r, pred = single.infer_record(client, d, fw, capture)
    obj["runs"].append(r)
    obj["prediction"] = pred
    save(cp, obj)
    if pred is None:
        raise ValueError(r["error"])
    return r


def run_one(fw, method, config, rows, key, gate):
    cache = WORK / "attack" / fw / method
    definition = cache / "config.json"
    if not definition.exists():
        assert not cache.exists() or not any(cache.iterdir())
        save(definition, config)
    assert read(definition) == config
    target = folder(fw)/method
    paths = [cache/f"{i:04d}.json" for i in range(len(rows))]
    todo, retries, pending = {}, Counter(), deque()
    for i in sorted(range(len(rows)), key=lambda i:-len(rows[i].transcript)):
        c = read(paths[i]) if paths[i].exists() else {}
        if ("claims" not in c if fw == COT_N else not c.get("prediction")):
            pending.append(i)
    done = len(rows)-len(pending)
    log(fw, method, "resumed", done, "of", len(rows))
    last = 0
    with ThreadPoolExecutor(max_workers=MAX) as pool:
        while pending or todo:
            while pending and len(todo) < gate.limit and not gate.fatal:
                i = pending.popleft()
                future = pool.submit(process, fw, rows[i], paths[i], key, gate, i==0 or retries[i]>0)
                todo[future] = i
            if not todo:
                raise RuntimeError(gate.fatal)
            if time.monotonic() - last >= 30:
                save(WORK/"attack/progress.json", dict(at=stamp(), framework=fw, method=method,
                     complete=done, requests=gate.snapshot()))
                log(fw, method, done, "/", len(rows), "HTTP", gate.ok, "errors", gate.bad, "limit", gate.limit)
                last = time.monotonic()
            for fut in wait(todo, timeout=3, return_when=FIRST_COMPLETED)[0]:
                i = todo.pop(fut)
                try:
                    fut.result()
                except (ApiError, ValueError) as error:
                    msg = str(error).replace(key, "[redacted]")
                    log(fw, method, rows[i].dialog_id, msg[:230])
                    retries[i] += 1
                    if gate.fatal or retries[i] > 5:
                        raise
                    pending.append(i)
                else:
                    done += 1
    assert done == len(rows) and gate.active == 0 and gate.peak <= MAX
    records = [read(p) for p in paths]
    if fw == COT_N:
        many.export(target, config, rows, {r["dialog_id"]:r for r in records})
    else:
        runs = [r for c in records for r in c["runs"]]
        predictions = {d.dialog_id:c["prediction"] for d,c in zip(rows, records, strict=True)}
        rpath, ppath = files(target, fw)
        summary = (adduce.summarize(runs, len(rows), predictions) if fw == ADDUCE
                   else single.summarize(runs, len(rows), {fw:predictions}))
        save(rpath, {**config, "summary": summary, "runs": runs})
        save(ppath, list(predictions.values()))
    result = validate_output(target, fw, rows, config)
    log(fw, method, "verified", done)
    return result


def validate_group(fw, ids, views, data):
    h = header(fw, ids)
    assert all(data[k] == v for k,v in h.items())
    assert data["state"] == "complete" and set(data["methods"]) == set(STEMS)
    for method in STEMS:
        assert validate_output(folder(fw)/method, fw, views[method], settings(h, method, views[method])) == data["methods"][method]
    groups, sources = read_defenses(folder(fw), ["all"], data, *load_dataset(DATA))
    assert len(groups) == len(sources) == 7 and all(len(batch) == 100 for batch in groups.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--check-baseline", action="store_true")
    args = ap.parse_args()
    originals()
    for fw in FRAMEWORKS:
        result = validate_output(baseline(fw), fw, many.load_inputs(DATA))
        log("Aligned no-defense", fw, result["schema3_records"])
    if args.check_baseline:
        return
    ids, views = inputs()
    key = None if args.verify else key_from("DASHSCOPE_API_KEY")
    gate = Limit()
    for fw in FRAMEWORKS:
        h = header(fw, ids)
        path = folder(fw)/"manifest.json"
        if not path.exists() and not args.verify:
            assert not any(path.parent.glob("**/*.json"))
            save(path, dict(**h, state="running", methods={}, started_at=stamp(), sessions=[]))
        data = read(path)
        assert all(data[k] == v for k,v in h.items())
        if data["state"] != "complete" and not args.verify:
            for method in STEMS:
                config = settings(h, method, views[method])
                if method in data["methods"]:
                    assert validate_output(folder(fw)/method, fw, views[method], config) == data["methods"][method]
                    continue
                data["methods"][method] = run_one(fw, method, config, views[method], key, gate)
                data["sessions"].append(dict(method=method, at=stamp(), cumulative=gate.snapshot()))
                save(path, data)
            data.update(state="complete", finished_at=stamp())
            validate_group(fw, ids, views, data)
            save(path, data)
        else:
            validate_group(fw, ids, views, data)
    if not args.verify:
        save(WORK/"attack/progress.json", dict(at=stamp(), state="complete", batches=21, dialogues=2100))


if __name__ == "__main__":
    main()
