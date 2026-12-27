"""Schedule the seven A-only defenses across five independent DeepSeek clients."""
import argparse
import importlib
import json
import os
import sys
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from threading import Lock
from common import CANDIDATES, DATA, DIGEST, WORK, STEMS, Gate, key_from, lines, log, originals, read, save, sha, stamp

os.environ.setdefault("USE_TF", "0")
import deepseek_baselines as base

DIR = WORK / "defense"
ORDER = ("rupta", "pragmatic-mincut-v5", "trace-only", "x-defense-v2", "x-defense", "fgaa", "zero-shot")
DETAILED = {"pragmatic-mincut-v5": ("pragmatic_mincut_v5", "PragmaticMinCutV5Config"),
            "x-defense": ("XDefense", "XDefenseConfig"), "x-defense-v2": ("XDefense-v2", "XDefenseV2Config")}
MODULES = {m: importlib.import_module(v[0]) for m, v in DETAILED.items()}
CFG = base.CONFIG
CONFIGS = {m: mod.build_model_config(CFG.model, provider=CFG.provider, base_url=CFG.base_url,
                                     thinking_budget=CFG.thinking_budget) for m, mod in MODULES.items()}
MAX = 20
ATTENTION_LOCK = Lock()
attention_model = None


def attention(turns):
    global attention_model
    with ATTENTION_LOCK:
        if attention_model is None:
            attention_model = base.run.TraceAttention()
        return attention_model(turns)


def checkpoint(m, row):
    return DIR / m / (row["id"] + ".json")


def check(m, row, out, usage, trace=None):
    if m in DETAILED:
        before, after = row["turns"], out["turns"]
        assert {**row, "turns": after} == out and row["id"] == usage["dialog_id"]
        assert before[1::2] == after[1::2] and len(before) == len(after)
        assert all(isinstance(b, str) and (b.strip() or not a.strip()) for a,b in zip(before, after))
        assert usage["changed_a_turns"] == sum(a != b for a,b in zip(before, after))
    else:
        base.validate(row, out, usage)
    good = [c for c in usage["calls"] if c.get("accepted")]
    assert good and all(c["finish_reason"] == "stop" and c["provider"] == CFG.provider
                        and c["provider_model"] == CFG.model for c in good)
    if m in DETAILED:
        assert trace["dialog_id"] == row["id"] and trace["stop_reason"] == usage["stop_reason"]
        assert usage["total_a_turns"] == sum(bool(v.strip()) for v in row["turns"][::2])
        if m.startswith("x-defense"):
            assert trace["rounds_executed"] == usage["rounds_executed"]
    elif m == "zero-shot":
        assert [c["stage"] for c in good] == ["rewrite"]
    elif m == "fgaa":
        assert [c["stage"] for c in good] == ["feedback", "rewrite"]*3
    else:
        assert good[-1]["stop_reason"]


def check_export(m, rows):
    stem = STEMS[m]
    output = lines(CANDIDATES / (stem + ".jsonl"))
    report = read(CANDIDATES / (stem + ".run.json"))
    traces = read(CANDIDATES / (stem + ".trace.json")) if m in DETAILED else [None]*len(rows)
    assert report["dataset"] == str(DATA)
    assert all(report["settings"][k] == getattr(CFG, k) for k in
               "model provider request_model base_url thinking_budget temperature reasoning_effort enable_thinking".split())
    if m in DETAILED:
        mod = MODULES[m]
        assert report["version"] == mod.VERSION and report["method"] == mod.FRAMEWORK
        assert report["model_config"] == asdict(CONFIGS[m])
        assert report["algorithm_config"] == json.loads(json.dumps(asdict(getattr(mod, DETAILED[m][1])())))
    else:
        assert report["method"] == m
    for args in zip(rows, output, report["dialogues"], traces, strict=True):
        check(m, *args)


def raw_copy(rows):
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    target = CANDIDATES / "no-defense.jsonl"
    if not target.exists():
        target.write_bytes(DATA.read_bytes())
    assert sha(target) == DIGEST
    path = CANDIDATES / "no-defense.run.json"
    obj = dict(dataset=str(DATA), method="no-defense", settings={},
               dialogues=[base.run.rewrite_row(row, "no-defense", None, None)[1] for row in rows])
    if not path.exists():
        save(path, obj)
    assert read(path) == obj


def install_limit(mod, gates):
    original = mod.DefenseLLMClient.complete

    def limited(client, *args, **kwargs):
        gate = gates[client._api_key]
        for attempt in range(6):
            epoch = gate.enter()
            err = None
            try:
                return original(client, *args, **kwargs)
            except mod.DefenseApiError as exc:
                if "truncated at" not in str(exc):
                    err = exc
                if gate.fatal or attempt == 5 or not (exc.retryable or "gateway_concurrency_limit" in str(exc)):
                    raise
                if attempt == 0:
                    log(gate.label, "retry", str(exc).replace(client._api_key, "[redacted]")[:165])
            except Exception as exc:
                err = exc
                raise
            finally:
                gate.leave(epoch, err)
            time.sleep(min(30, 2**attempt))

    mod.DefenseLLMClient.complete = limited


def detailed(m, row, key, utility_gate):
    mod = MODULES[m]
    algo = getattr(mod, DETAILED[m][1])()
    client = mod.DefenseLLMClient(key, CONFIGS[m])
    turns = row["turns"].copy()
    pos = {f"A{i+1}": i for i in range(0, len(turns), 2) if turns[i].strip()}
    a = {k: turns[i] for k, i in pos.items()}
    started = time.perf_counter()
    if m == "pragmatic-mincut-v5":
        r = mod.pragmatic_mincut_v5_detailed(client, a, config=algo, utility_gate=utility_gate)
        extra = {k: getattr(r, k) for k in ("utility_ledger", "exposure_graph", "mincut_plan",
                                           "utility_gate_report", "arbiter_report", "residual_audit")}
    else:
        if m == "x-defense":
            r = mod.x_defense_detailed(client, a, config=algo, attention=None)
            extra = dict(substance_restore=r.restore_trace)
        else:
            r = mod.x_defense_v2_detailed(client, a, config=algo)
            extra = dict(fidelity_polish=r.polish_trace)
        extra.update(rounds_executed=r.rounds_executed, confirmed_vocatives=r.confirmed_vocatives, rounds=r.rounds_trace)
    for k, idx in pos.items():
        turns[idx] = r.rewritten_turns[k]
    out = {**row, "turns": turns}
    common = dict(dialog_id=row["id"], stop_reason=r.stop_reason)
    usage = dict(**common, changed_a_turns=sum(a[k] != r.rewritten_turns[k] for k in a),
                 total_a_turns=len(a), elapsed_seconds=round(time.perf_counter()-started, 2), calls=r.calls)
    if m != "pragmatic-mincut-v5":
        mod._validate_exported_row(row, out)
        usage.update(rounds_executed=r.rounds_executed)
    return out, usage, dict(**common, **extra)


def process(m, row, key, slot, retry, utility_gate):
    if m in DETAILED:
        out, usage, trace = detailed(m, row, key, utility_gate)
    else:
        client = base.BatchClient(key, Lock(), m, recovery=retry)
        out, usage = base.rewrite_one(m, row, client, attention)
        trace = None
    check(m, row, out, usage, trace)
    save(checkpoint(m, row), dict(out=out, usage=usage, trace=trace, key_slot=slot))
    return len(usage["calls"])


def export(m, rows, key):
    if m in DETAILED:
        # Delegate export and summary generation to the original CLI, from complete checkpoints.
        assert all(checkpoint(m, r).is_file() for r in rows)
        os.environ[CFG.key_env] = key
        try:
            rc = MODULES[m].main(["--dataset", str(DATA), "--limit", "0", "--output-dir", str(CANDIDATES),
                                  "--output-name", m, "--checkpoint-dir", str(DIR/m), "--model", CFG.model,
                                  "--provider", CFG.provider, "--base-url", CFG.base_url, "--save-trace",
                                  "--thinking-budget", str(CFG.thinking_budget), "--temperature", str(CFG.temperature),
                                  "--reasoning-effort", CFG.reasoning_effort, "--workers", str(MAX)])
            assert rc == 0
        finally:
            os.environ.pop(CFG.key_env, None)
    else:
        saved = [read(checkpoint(m, row)) for row in rows]
        base.export(m, rows, {(m, s["out"]["id"]): (s["out"], s["usage"]) for s in saved})
    check_export(m, rows)
    log(m, "verified", len(rows))


def schedule(rows, keys):
    assert CFG.verify_provider_model and len(keys) == len(set(keys)) == 5
    gates = {key: Gate(f"key{i+1}", MAX) for i, key in enumerate(keys)}
    for mod in (base.pmd, *MODULES.values()):
        install_limit(mod, gates)
    utility = MODULES["pragmatic-mincut-v5"].LocalUtilityGate(use_roberta=False)
    queues, finished, failures, todo, active = {}, Counter(), Counter(), {}, Counter()
    slots = range(len(keys))
    owners = [None]*len(keys)
    ordered = sorted(rows, key=lambda r: -sum(map(len, r["turns"][::2])))
    for m in ORDER:
        queues[m] = deque()
        for row in ordered:
            p = checkpoint(m, row)
            if p.exists():
                s = read(p)
                check(m, row, s["out"], s["usage"], s["trace"])
                finished[m] += 1
            else:
                queues[m].append(row)
        if not queues[m]:
            export(m, rows, keys[0])

    def status():
        save(DIR / "progress.json", dict(at=stamp(), dataset_sha256=DIGEST, counts={m:finished[m] for m in ORDER},
             keys=[dict(method=owners[i], **gate.snapshot()) for i,gate in enumerate(gates.values())]))

    last = 0
    with ThreadPoolExecutor(max_workers=MAX*len(keys)) as pool:
        while todo or any(queues.values()):
            for i, key in enumerate(keys):
                if gates[key].fatal or active[i] or (owners[i] and queues[owners[i]]):
                    continue
                pending = [m for m in ORDER if queues[m]]
                if not pending:
                    continue
                users = Counter(owners[j] for j in slots if not gates[keys[j]].fatal)
                new = [m for m in pending if not users[m]]
                owners[i] = new[0] if new else max(pending, key=lambda m: len(queues[m])/(users[m]+1))
                log(f"key{i+1}", "assigned", owners[i])
            while True:
                free = [i for i in slots if owners[i] and queues[owners[i]] and not gates[keys[i]].fatal
                        and active[i] < gates[keys[i]].limit]
                if not free:
                    break
                i = min(free, key=lambda j: active[j])
                m = owners[i]
                row = queues[m].popleft()
                retry = failures[m,row["id"]] > 0
                f = pool.submit(process, m, row, keys[i], i+1, retry, utility)
                todo[f] = (i, m, row)
                active[i] += 1
            if time.monotonic() - last > 20 or not todo:
                status()
                log("verified dialogues", dict(finished), "http", [g.ok for g in gates.values()])
                last = time.monotonic()
            if not todo:
                raise RuntimeError("All five accounts unavailable. See progress.json.")
            for f in wait(todo, timeout=3, return_when=FIRST_COMPLETED)[0]:
                i, m, row = todo.pop(f)
                active[i] -= 1
                try:
                    f.result()
                except Exception as exc:
                    log(f"key{i+1}", m, row["id"], type(exc).__name__, str(exc).replace(keys[i], "[redacted]")[:220])
                    if not gates[keys[i]].fatal:
                        failures[m,row["id"]] += 1
                        if failures[m,row["id"]] > 3:
                            raise
                    queues[m].append(row)
                else:
                    finished[m] += 1
                    if finished[m] == len(rows):
                        export(m, rows, keys[i])
    status()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    rows = originals()
    raw_copy(rows)
    DIR.mkdir(exist_ok=True, parents=True)
    binding = dict(dataset_sha256=DIGEST, config=asdict(CFG), methods=STEMS, max_concurrency=MAX)
    if (DIR/"config.json").exists():
        assert read(DIR/"config.json") == binding
    else:
        save(DIR/"config.json", binding)
    if args.prepare:
        log("Prepared original, validated", len(rows), "dialogues", CFG.model)
        return
    if not args.verify:
        schedule(rows, [key_from(f"TJUSAI_API_KEY_{i}") for i in range(1,6)])
    for m in ORDER:
        check_export(m, rows)
    save(DIR/"verified.json", dict(**binding, sha256={p.name:sha(p) for p in sorted(CANDIDATES.glob("*.json*"))}))
    log("verified all eight defenses")


if __name__ == "__main__":
    main()
