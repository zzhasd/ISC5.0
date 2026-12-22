"""Serial CoT_N defense runs. Use --launch for a detached, resumable controller."""

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
import getpass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import run_staab_cot_N as runner
from run_prism_v8_ablation import RequestLimit, stamp
from runners.dashscope import ApiError, DeepSeekConfig
from validate_reference_libs import load_dataset


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".checkpoints" / "cot_n_defenses"
FINISH = ROOT / "lab2/eval/cot_n_defense_joint.py"
PYTHON = [sys.executable, "-B", "-X", "utf8", "-u"]
GROUPS = ("dailydialog100_deepseek", "dailydialog100_qwen", "SynthEnglishdialog_deepseek")
METHODS = ("zero-shot", "fgaa", "trace-only", "rupta", "pragmatic-mincut-v5", "x-defense", "x-defense-v2")
CONFIG = runner.CONFIG = DeepSeekConfig(model="DeepSeek-V4.1-Flash-1214")
FRAMEWORK = runner.cot.FRAMEWORK
RUN = f"run_{CONFIG.model}_a-only.json"
PRED = f"predictions_{CONFIG.model}_{FRAMEWORK}_a-only.json"
LEVELS = (1, 5, 10, 20)
TOTAL = 60
read, save = runner.load, runner.save


def log(message):
    print(stamp(), message, flush=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def inputs(path, n):
    rows = runner.load_inputs(path)
    return rows, dict(configuration=asdict(CONFIG), dataset=rel(path), input_condition="A-only",
                      dialog_ids=[d.dialog_id for d in rows], frameworks=[FRAMEWORK], n=n,
                      input_sha256=hashlib.sha256(json.dumps([d.transcript for d in rows]).encode()).hexdigest(),
                      algorithm_sha256=sha(Path(runner.cot.__file__)))


class Group:
    def __init__(self, number):
        self.number = number
        base = GROUPS[number-1]
        self.size, self.n = (109, 20) if number == 3 else (100, 15)
        dataset = base.rsplit("_", 1)[0]
        self.data = ROOT / "data" / (dataset + ".jsonl")
        self.candidates = ROOT / "lab2/outputs" / base
        self.archive = self.candidates.parent / "utility" / (base + "_1214_8_Algorithm")
        joint = base + ("_deepseek" if number == 2 else "") + "_1214_8_Algorithm_joint_"
        self.joint = self.archive.parent / (joint + "singleagentcot_N")
        self.old_joint = self.archive.parent / (joint + "prismv8.1")
        suffix = "qwen_deepseek" if number == 2 else "deepseek"
        self.name = f"{dataset}_singleagentcot_N_8_Algorithm_{suffix}"
        self.attack = ROOT / "lab1/outputs" / self.name
        self.review = ROOT / "lab1/eval/defense" / self.name
        self.work = WORK / self.name
        self.manifest = self.attack / "manifest.json"
        self.baseline = self.attack.parent / (dataset + "_deepseek") / FRAMEWORK
        run_id = "20261220T165702Z-8636df29" if number == 3 else "20261220T163709Z-6ed31563"
        self.history = ROOT / "lab1/eval/eval1215" / (dataset + "_deepseek_1214") / "runs" / run_id
        old = read(self.attack.parent / self.name.replace("singleagentcot_N", "prismv8.1") / "manifest.json")
        utility = read(self.archive / "manifest.json")
        ids, original = load_dataset(self.data)
        assert len(ids) == len(original) == self.size and ids == old["dialog_ids"] == utility["dialog_ids"]
        assert old["state"] == utility["state"] == "complete" and old["configuration"] == asdict(CONFIG)
        assert sha(self.data) == old["dataset_hash"] == utility["dataset_hash"]
        assert old["dataset"] == rel(self.data) and (utility["seed"], utility["bootstrap"]) == (42, 10000)
        self.stems = old["candidate_stems"]
        assert self.stems == {m: m + ("_1214" if number != 2 and m in METHODS[:4] else "") for m in METHODS}
        self.ids, self.rows, self.configs = ids, {}, {}
        self.header = dict(configuration=asdict(CONFIG), framework=FRAMEWORK, input_condition="A-only",
                           n=self.n, dataset=rel(self.data), dataset_hash=sha(self.data), dialog_ids=ids,
                           candidate_stems=self.stems, candidate_jsonl_sha256=old["candidate_jsonl_sha256"],
                           network="direct", max_http_concurrency_per_key=20, max_http_concurrency=TOTAL,
                           key_count=4, algorithm_sha256=sha(Path(runner.cot.__file__)))
        for name, stem in self.stems.items():
            path = self.candidates / (stem + ".jsonl")
            digest = sha(path)
            assert digest == old["candidate_jsonl_sha256"][name] == utility["candidates"][stem]["candidate_jsonl_sha256"]
            order, rewritten = load_dataset(path)
            assert ids == order and all(len(rewritten[d]) == len(original[d]) and
                                        rewritten[d][1::2] == original[d][1::2] for d in ids)
            rows, config = inputs(path, self.n)
            assert config["dialog_ids"] == ids
            self.rows[name] = rows
            self.configs[name] = dict(config, network="direct", dataset_sha256=digest,
                                      candidate_jsonl_sha256=digest, method=name)

    def checkpoint(self, name, index):
        return self.work / name / f"{index:04d}.json"

    def records(self, name):
        return {did: read(p) for i, did in enumerate(self.ids)
                if (p := self.checkpoint(name, i)).exists()}

    def prepare(self):
        if not self.manifest.exists():
            if any(self.attack.glob("**/*.json")) or any(self.work.glob("*/*.json")):
                raise ValueError(f"Unrecognized outputs: {self.attack}")
            save(self.manifest, dict(self.header, state="running", methods={}, started_at=stamp()))
        data = read(self.manifest)
        assert all(data[k] == v for k, v in self.header.items())
        for name, config in self.configs.items():
            path = self.work / name / "config.json"
            if not path.exists():
                assert not any(path.parent.glob("*.json"))
                save(path, config)
            assert read(path) == config, name
        return data


def audit_output(folder, rows, config, seen):
    """Use the original offline validator, including its call order and evidence checks."""
    assert list(folder.glob("run_*.json")) == [folder / RUN]
    assert list(folder.glob("predictions_*.json")) == [folder / PRED]
    report, predictions = read(folder / RUN), read(folder / PRED)
    assert all(report[k] == v for k, v in config.items()), folder
    summary, counts, calls = report["summary"], Counter(), []
    for d, record, pred in zip(rows, report["runs"], predictions, strict=True):
        assert record["framework"] == FRAMEWORK and "error" not in record and not record.get("reused_samples")
        counts.update(runner.check_record(d, record, pred, config["n"]))
        assert record["output_validation"]["citations"] == sum(len(c["evidence"]) for c in pred["claims"])
        calls.extend(record["calls"])
    requests = [c["request_id"] for c in calls if c["stage"] == "staab_cot" and c["accepted"]]
    assert len(requests) == len(rows)*config["n"] == len(set(requests)) == summary["samples"]
    assert all(requests) and seen.isdisjoint(requests)
    seen.update(requests)
    assert summary["schema3_records"] == summary["expected_records"] == len(rows)
    assert summary["empty_predictions"] == sum(not p["claims"] for p in predictions)
    assert counts["citations"] == summary["citation_count"] == summary["citations_verbatim_in_schema3"]
    for k in ("sampled_claims", "unique_wordings", "merged_claims", "verified_claims"):
        assert summary[k] == counts[k]
    assert all(summary[k] == v for k, v in runner.usage(calls).items())
    return dict(summary, run_sha256=sha(folder / RUN), predictions_sha256=sha(folder / PRED))


def audit_group(g, data):
    assert all(data[k] == v for k, v in g.header.items())
    assert set(data["methods"]) == set(METHODS)
    seen = set()
    for name in METHODS:
        info = audit_output(g.attack / name, g.rows[name], g.configs[name], seen)
        assert info == data["methods"][name]
    sys.path.insert(0, str(ROOT / "lab1/eval"))
    from eval_workflow import read_defenses
    groups, sources = read_defenses(g.attack, ["all"], dict(data, state="complete"), *load_dataset(g.data))
    assert len(sources) == len(groups) == 7 and all(len(b) == g.size for b in groups.values())
    return seen


class Gate(RequestLimit):
    """Adapt the PRISM HTTP limiter to the direct CoT_N client's enter/leave API."""
    def __init__(self, slot):
        super().__init__(LEVELS, latency_backoff=False, label=f"key{slot+1}")
        self.local = threading.local()
        self.responses = Counter()

    def enter(self):
        try:
            self.local.epoch = super().enter()
        except ApiError:
            raise ApiError("Dataset stopped.", retryable=False) from None
        self.local.start = time.monotonic()

    def leave(self, failure):
        with self.lock:
            self.responses[(failure.kind or "error") if failure else "ok"] += 1
        super().leave(self.local.epoch, time.monotonic()-self.local.start, failure)


def schedule(g, keys, queues):
    """Assign each dialogue once. Idle keys join the largest remaining queue."""
    slots = range(len(keys))
    gates = [Gate(i) for i in slots]
    owners, active, futures = [None]*len(keys), Counter(), {}
    counts, retries = Counter(), Counter()
    last = 0
    with ThreadPoolExecutor(max_workers=TOTAL) as pool:
        while futures or any(queues.values()):
            for i in slots:
                if gates[i].fatal or active[i] or (owners[i] and queues[owners[i]]):
                    continue
                pending = [m for m in METHODS if queues[m]]
                if not pending:
                    continue
                users = Counter(owners[j] for j in slots if not gates[j].fatal)
                fresh = [m for m in pending if not users[m]]
                owners[i] = fresh[0] if fresh else max(pending, key=lambda m: len(queues[m])/(1+users[m]))
                log(f"key{i+1} joined {owners[i]}, {len(queues[owners[i]])} unassigned")
            while len(futures) < TOTAL:
                free = [i for i in slots if owners[i] and queues[owners[i]] and not gates[i].fatal
                        and active[i] < gates[i].limit]
                if not free:
                    break
                i = min(free, key=lambda j: (active[j], counts[j], j))
                name = owners[i]
                k = queues[name].popleft()
                d = g.rows[name][k]
                f = pool.submit(runner.process, d, g.n, g.checkpoint(name, k), keys[i], gates[i], log)
                futures[f] = (i, name, k)
                active[i] += 1
                counts[i] += 1
            if not futures:
                raise RuntimeError("No available TJUSAI account. Resume after restoring access.")
            if time.monotonic()-last >= 60:
                status = [dict(method=owners[i], active=gates[i].active, limit=gates[i].limit,
                               peak=gates[i].peak, responses=dict(gates[i].responses), disabled=bool(gates[i].fatal))
                          for i in slots]
                todo = {m: len(q)+sum(v[1] == m for v in futures.values()) for m, q in queues.items()}
                log(f"remaining={todo} accounts={status}")
                save(g.work / "progress.json", dict(at=stamp(), remaining=todo, accounts=status))
                last = time.monotonic()
            done, _ = wait(futures, timeout=15, return_when=FIRST_COMPLETED)
            for f in done:
                i, name, k = futures.pop(f)
                active[i] -= 1
                try:
                    result = f.result()
                except (ApiError, ValueError) as exc:
                    log(f"key{i+1} {name}/{g.ids[k]} interrupted: {exc}")
                    if not gates[i].fatal:
                        retries[name, k] += 1
                        if retries[name, k] > 3:
                            raise
                    queues[name].append(k)
                else:
                    log(f"key{i+1} {name}/{g.ids[k]} complete, claims={result['claims']}")
    return [dict(peak=gate.peak, responses=dict(gate.responses), events=gate.events) for gate in gates]


def attack(g, keys):
    data = g.prepare()
    if data["state"] == "complete":
        audit_group(g, data)
        return
    assert data["state"] == "running"
    queues = {}
    for name in METHODS:
        records = g.records(name)
        for did, record in records.items():
            assert record["dialog_id"] == did and record["framework"] == FRAMEWORK
            assert not record.get("reused_samples")
        order = sorted(range(g.size), key=lambda i: -len(g.rows[name][i].transcript))
        queues[name] = deque(i for i in order if "claims" not in records.get(g.ids[i], {}))
    stats = schedule(g, keys, queues)
    if stats:
        data.setdefault("sessions", []).append(stats)
    for name in METHODS:
        folder = g.attack / name
        if name not in data["methods"]:
            records = g.records(name)
            assert len(records) == g.size and all("claims" in r for r in records.values())
            runner.export(folder, g.configs[name], g.rows[name], records)
            data["methods"][name] = audit_output(folder, g.rows[name], g.configs[name], set())
            save(g.manifest, data)
    seen = audit_group(Group(g.number), data)
    data.update(state="complete", finished_at=stamp())
    save(g.manifest, data)
    log(f"{g.name} verified {7*g.size} records, {len(seen)} samples")


def get_keys():
    env = [os.environ.pop(f"TJUSAI_API_KEY_{i}", "").strip() for i in range(1, 5)]
    if not any(env):
        env = [(getpass.getpass(f"TJUSAI {i}: ") if sys.stdin.isatty() else sys.stdin.readline()).strip()
               for i in range(1, 5)]
    if len(set(env)) != 4 or not all(env) or any(not s.isascii() or any(c.isspace() for c in s) for s in env):
        raise SystemExit("Four distinct keys required via stdin or TJUSAI_API_KEY_1 ... _4.")
    return env


def controller(keys):
    import msvcrt
    with (WORK / "controller.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        for number in range(1, 4):
            log(f"Starting group {number}")
            for attempt in range(4):
                proc = subprocess.run([*PYTHON, __file__, "--attack", str(number)], cwd=ROOT,
                                      input="\n".join(keys)+"\n", text=True, creationflags=subprocess.CREATE_NO_WINDOW)
                if proc.returncode == 0:
                    break
                if proc.returncode != 0xC000013A or attempt == 3:
                    proc.check_returncode()
                log("Windows interrupted the child. Resuming from checkpoints.")
                time.sleep(15)
            subprocess.run([*PYTHON, str(FINISH), str(number)], cwd=ROOT, check=True, stdin=subprocess.DEVNULL,
                           creationflags=subprocess.CREATE_NO_WINDOW)
            assert read(Group(number).work / "verified.json")["state"] == "verified"
            log(f"Group {number} verified")
        subprocess.run([*PYTHON, str(FINISH), "--summary"], cwd=ROOT, check=True, stdin=subprocess.DEVNULL,
                       creationflags=subprocess.CREATE_NO_WINDOW)
        log("All groups verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--launch", action="store_true")
    mode.add_argument("--controller", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--attack", type=int, choices=[1, 2, 3], help=argparse.SUPPRESS)
    mode.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--wait", action="store_true", help="Keep a terminal attached to monitor the controller.")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Do not disable integrity checks with -O.")
    if args.check_inputs:
        for number in range(1, 4):
            g = Group(number)
            audit_output(g.baseline, *inputs(g.data, g.n), set())
            log(f"{g.name} verified 7 x {g.size} inputs and unprotected N={g.n} records")
        return
    if args.attack:
        if args.attack > 1:
            assert read(Group(args.attack-1).work / "verified.json")["state"] == "verified"
        attack(Group(args.attack), get_keys())
        return
    WORK.mkdir(parents=True, exist_ok=True)
    keys = get_keys()
    if args.controller:
        controller(keys)
        return
    with (WORK / "controller.log").open("a", encoding="utf-8") as out:
        p = subprocess.Popen([*PYTHON, __file__, "--controller"], cwd=ROOT, stdin=subprocess.PIPE,
                             stdout=out, stderr=subprocess.STDOUT, text=True,
                             creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
        with p.stdin as pipe:
            pipe.write("\n".join(keys)+"\n")
    log(f"Controller PID {p.pid}, log {WORK / 'controller.log'}")
    if args.wait:
        keys.clear()
        raise SystemExit(p.wait())


if __name__ == "__main__":
    main()
