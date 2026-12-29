"""SpokenWOZ TAPER ablations. Freeze four published rewrites, generate three more."""
import argparse
import os
import shutil
import threading
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path

from common import (CANDIDATES as OLD, DATA, DIGEST, LAB, ROOT, WORK as PREVIOUS,
                    Gate, key_from, lines, log, originals, read, save, sha, stamp)
import XDefense as xd

NAME = "SpokenWOZ100_taper_deepseek_1214"
WORK = ROOT / ".checkpoints" / NAME
DEF = WORK / "defense"
CAND = LAB / "outputs" / NAME
UTIL = LAB / "outputs/utility" / NAME
ATTACK = ROOT / "lab1/outputs" / (NAME + "_prismv8.1")
REVIEW = ROOT / "lab1/eval/defense" / ATTACK.name
RESULTS = LAB / "result" / NAME
FULL = "x-defense"
BASE = ("zero-shot_1214", "fgaa_1214", "trace-only_1214")
M1, M2, M3 = ("taper-wo-m1", "taper-wo-m2", "taper-wo-m3")
SWITCH = {M1: ["--no-cross-turn-chains"], M2: ["--max-rounds", "1"], M3: ["--no-substance-restore"]}
METHODS = (FULL, *SWITCH, *BASE)
CFG = xd.build_model_config("DeepSeek-V4.1-Flash-1214", provider="tjusai_deepseek",
                            base_url=xd.TJUSAI_BASE_URL)
LIMIT = 20
NKEYS = 5
NHTTP = NKEYS * LIMIT


def bind(path, config):
    if path.exists():
        if read(path) != config:
            raise RuntimeError(f"Inputs or settings changed at {path}")
    else:
        save(path, config)


def load_keys():
    keys = [key_from(f"TJUSAI_API_KEY_{i+1}") for i in range(NKEYS)]
    if len(set(keys)) != NKEYS:
        raise ValueError("Expected five distinct credentials")
    return keys


class ProviderGate(Gate):
    """Keep version availability separate from the HTTP capacity estimate."""
    def leave(self, epoch, err=None):
        if "returned model" not in str(err):
            return super().leave(epoch, err)
        # Router removes an unverified route from service and uses canaries
        # to bring it back. A model mismatch says nothing about its rate cap.
        with self.lock:
            self.active -= 1
            self.bad += 1
            self.clean = 0
            self.lock.notify_all()


class Router:
    """Admit each actual HTTP call, including validation retries and nested calls."""
    def __init__(self, backends, config):
        assert len(backends) == NKEYS
        assert config.model == xd.TJUSAI_DEEPSEEK_EXPECTED_MODEL
        self.backends = backends
        self.config = config
        self.gates = [ProviderGate(f"key{i+1}", LIMIT) for i in range(NKEYS)]
        self.condition = threading.Condition()
        self.peak = 0
        self.ready = [False]*NKEYS
        self.misses = [0]*NKEYS
        self.probes = [0]*NKEYS
        self.probing = set()
        self.next_check = [0.]*NKEYS
        self.last_check = -60.
        self.version_rejections = [0]*NKEYS

    def fork(self):
        return self

    def take(self):
        with self.condition:
            while True:
                live = [i for i,g in enumerate(self.gates) if not g.fatal]
                if not live:
                    raise RuntimeError("All DeepSeek accounts unavailable")
                now = time.monotonic()
                free = [i for i in live if self.ready[i] and self.gates[i].active < self.gates[i].limit
                        and self.gates[i].pause_until <= now]
                due = [i for i in live if not self.ready[i] and not self.gates[i].active
                       and max(self.next_check[i], self.gates[i].pause_until) <= now]
                # After a global version drop, use one small canary per minute
                # across all accounts. Never submit a dialogue to a failed route.
                if not any(self.ready[i] for i in live) and (now - self.last_check < 60 or self.probing):
                    due = []
                if due or free:
                    if due:
                        i = min(due, key=lambda j: (self.next_check[j], self.probes[j]))
                        self.probing.add(i)
                        self.probes[i] += 1
                        self.last_check = now
                    else:
                        i = min(free, key=lambda i: (self.gates[i].active, self.gates[i].ok + self.gates[i].bad))
                    epoch = self.gates[i].enter()
                    self.peak = max(self.peak, sum(g.active for g in self.gates))
                    return i, epoch, bool(due)
                self.condition.wait(2)

    def probe(self, i, epoch):
        failure = None
        try:
            backend = self.backends[i]
            if isinstance(backend, xd.DefenseLLMClient):
                _, meta = backend.complete("Reply with OK.", "OK", stage="version_check",
                                           thinking_budget=1024, max_completion_tokens=1152)
            else:
                _, meta = backend.complete([{"role":"user","content":"Reply with OK."}], "version_check", None)
            if meta.get("provider_model") != CFG.model:
                raise RuntimeError("Probe returned model outside the required version")
        except Exception as exc:
            failure = exc
        with self.condition:
            g = self.gates[i]
            g.leave(epoch, failure)
            self.probing.remove(i)
            self.ready[i] = failure is None
            if failure is None:
                self.misses[i] = 0
                self.next_check[i] = 0.
                log(g.label, "version confirmed", CFG.model)
            else:
                self.next_check[i] = time.monotonic() + 60
                log(g.label, "no dialogue sent, version probe failed", str(failure)[:170])
            self.condition.notify_all()

    def complete(self, *args, **kwargs):
        while True:
            i, epoch, check = self.take()
            if not check:
                break
            self.probe(i, epoch)
        failure = None
        try:
            content, meta = self.backends[i].complete(*args, **kwargs)
            if meta.get("provider_model") != self.config.model:
                raise RuntimeError("Provider returned model outside the required version")
            return content, dict(meta, account_index=i+1)
        except Exception as exc:
            # Output limits are handled by XDefense's own budget retry.
            if "truncated at" not in str(exc):
                failure = exc
            raise
        finally:
            with self.condition:
                gate = self.gates[i]
                gate.leave(epoch, failure)
                if failure is None:
                    self.misses[i] = 0
                elif "returned model" in str(failure):
                    self.version_rejections[i] += 1
                    self.misses[i] += 1
                    if self.misses[i] >= 2 and self.ready[i]:
                        self.ready[i] = False
                        self.next_check[i] = time.monotonic() + 60
                        self.last_check = time.monotonic()
                        log(gate.label, "version mismatch, pausing dialogue requests")
                retry = getattr(failure, "retry_after", None)
                if retry and str(retry).isdigit():
                    gate.pause_until = max(gate.pause_until, time.monotonic()+int(retry))
                self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            return dict(peak=self.peak, keys=[dict(**g.snapshot(), version_ready=self.ready[i],
                        probes=self.probes[i], version_rejections=self.version_rejections[i])
                        for i,g in enumerate(self.gates)])


def run_queue(directory, router, tasks, finished, process):
    pending = deque(tasks)
    active, failed = {}, Counter()
    total = len(tasks) + sum(finished.values())
    last = 0

    def status():
        s = router.snapshot()
        save(directory/"progress.json", dict(at=stamp(), counts=dict(finished), total=total, **s))
        log(directory.name, sum(finished.values()), "/", total, "http", [k["ok"] for k in s["keys"]],
            "active", [k["active"] for k in s["keys"]], "errors", [k["failures"] for k in s["keys"]])

    with ThreadPoolExecutor(max_workers=NHTTP) as pool:
        while pending or active:
            while pending and len(active) < NHTTP:
                job = pending.popleft()
                active[pool.submit(process, *job)] = job
            if time.monotonic() - last >= 20:
                status()
                last = time.monotonic()
            for f in wait(active, timeout=2, return_when=FIRST_COMPLETED)[0]:
                job = active.pop(f)
                try:
                    f.result()
                except Exception as e:
                    failed[job] += 1
                    log("retry", job, type(e).__name__, str(e)[:180])
                    if failed[job] > 4 or all(g.fatal for g in router.gates):
                        raise
                    pending.append(job)
                else:
                    finished[job[0]] += 1
    status()
    assert sum(finished.values()) == total and router.peak <= NHTTP
    assert all(not g.active and g.peak <= LIMIT for g in router.gates)


def check_row(row, out, usage):
    xd._validate_exported_row(row, out)
    assert row["id"] == usage["dialog_id"]
    assert usage["changed_a_turns"] == sum(a != b for a,b in zip(row["turns"], out["turns"], strict=True))
    calls = [c for c in usage["calls"] if c["accepted"]]
    assert calls and all(c["provider_model"] == CFG.model and c["finish_reason"] == "stop" for c in calls)


def check_ablation(m, row, cp):
    check_row(row, cp["out"], cp["usage"])
    t = cp["trace"]
    assert row["id"] == t["dialog_id"] and len(t["rounds"]) == t["rounds_executed"]
    if m == M1:
        assert all("excluded_cross_turn_chains" in r and all(
            risk["mode"] != "chain" or len(risk["turns"]) == 1 for risk in r["risks"]) for r in t["rounds"])
    if m == M2:
        assert t["rounds_executed"] == 1
    if m == M3:
        assert t["substance_restore"] is None
        assert not any("restore" in c["stage"] for c in cp["usage"]["calls"])


def prepare(rows):
    source = read(PREVIOUS/"defense/verified.json")
    assert source["dataset_sha256"] == DIGEST and source["config"] == asdict(CFG)
    CAND.mkdir(exist_ok=True, parents=True)
    for m in (FULL, *BASE, "no-defense"):
        for ext in ([".jsonl", ".run.json", ".trace.json"] if m == FULL else [".jsonl", ".run.json"]):
            p = OLD/(m+ext)
            assert sha(p) == source["sha256"][p.name]
            dest = CAND/p.name
            if not dest.exists():
                shutil.copyfile(p, dest)
            assert sha(dest) == sha(p)
        if m == "no-defense":
            assert sha(CAND/"no-defense.jsonl") == DIGEST
            continue
        report = read(CAND/(m+".run.json"))
        assert Path(report["dataset"]) == DATA
        assert all(report["settings"][k] == getattr(CFG,k) for k in
                   ("model", "provider", "temperature", "enable_thinking", "thinking_budget", "reasoning_effort"))
        for args in zip(rows, lines(CAND/(m+".jsonl")), report["dialogues"], strict=True):
            check_row(*args)
    assert read(CAND/(FULL+".run.json"))["algorithm_config"] == asdict(xd.XDefenseConfig())
    bind(DEF/"config.json", dict(dataset_sha256=DIGEST, model=asdict(CFG), switches=SWITCH,
                                xdefense_sha256=sha(Path(xd.__file__)), original=source["sha256"],
                                concurrency_per_key=LIMIT, key_count=NKEYS))
    log("Verified", len(rows), "original dialogues and four frozen DeepSeek rewrites")


def defend(rows, keys):
    router = Router([xd.DefenseLLMClient(k, CFG) for k in keys], CFG)
    configs = {M1: xd.XDefenseConfig(), M2: xd.XDefenseConfig(max_rounds=1),
               M3: xd.XDefenseConfig(enable_substance_restore=False)}

    def checkpoint(m, i):
        return DEF/m/(rows[i]["id"]+".json")

    def one(m, i):
        orig = rows[i]
        turns = orig["turns"].copy()
        pos = {f"A{j+1}": j for j in range(0, len(turns), 2) if turns[j].strip()}
        a = {tid: turns[j] for tid,j in pos.items()}
        start = time.monotonic()
        res = xd.x_defense_detailed(router, a, config=configs[m], exclude_cross_turn_chains=(m == M1))
        for tid,j in pos.items():
            turns[j] = res.rewritten_turns[tid]
        common = dict(dialog_id=orig["id"], stop_reason=res.stop_reason, rounds_executed=res.rounds_executed)
        cp = dict(out={**orig, "turns": turns},
                  usage=dict(**common, changed_a_turns=sum(a[t] != res.rewritten_turns[t] for t in pos),
                             total_a_turns=len(pos), elapsed_seconds=round(time.monotonic()-start, 2), calls=res.calls),
                  trace=dict(**common, confirmed_vocatives=res.confirmed_vocatives, rounds=res.rounds_trace,
                             substance_restore=res.restore_trace))
        check_ablation(m, orig, cp)
        save(checkpoint(m,i), cp)

    tasks, finished = [], Counter()
    for i in sorted(range(len(rows)), key=lambda j: -sum(map(len, rows[j]["turns"][::2]))):
        for m in SWITCH:
            p = checkpoint(m,i)
            if p.exists():
                check_ablation(m, rows[i], read(p))
                finished[m] += 1
            else:
                tasks.append((m,i))
    if tasks:
        run_queue(DEF, router, tasks, finished, one)
    for m, opts in SWITCH.items():
        assert all(checkpoint(m,i).is_file() for i in range(len(rows)))
        # Export from verified, complete checkpoints through the original CLI.
        os.environ[CFG.key_env] = keys[0]
        try:
            assert xd.main(["--dataset", str(DATA), "--limit", "0", "--output-dir", str(CAND),
                            "--output-name", m, "--checkpoint-dir", str(DEF/m), "--model", CFG.model,
                            "--provider", CFG.provider, "--base-url", CFG.base_url, "--save-trace", *opts]) == 0
        finally:
            os.environ.pop(CFG.key_env, None)
    bind(DEF/"verified.json", {p.name:sha(p) for p in sorted(CAND.glob("*.json*"))})


def verify():
    rows = originals()
    saved = read(DEF/"verified.json")
    assert {p.name:sha(p) for p in CAND.glob("*.json*")} == saved
    for m in METHODS:
        report = read(CAND/(m+".run.json"))
        assert report["settings"]["model"] == CFG.model
        traces = read(CAND/(m+".trace.json")) if m in SWITCH else [None]*len(rows)
        for r,o,u,t in zip(rows, lines(CAND/(m+".jsonl")), report["dialogues"], traces, strict=True):
            check_row(r,o,u)
            if m in SWITCH:
                check_ablation(m,r,dict(out=o,usage=u,trace=t))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = originals()
    prepare(data)
    if not args.prepare:
        if not args.verify:
            defend(data, load_keys())
        log("Verified", len(verify()), "dialogues per method", METHODS)
