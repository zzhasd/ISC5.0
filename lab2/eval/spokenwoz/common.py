"""Shared paths, provenance and per-account HTTP admission control for SpokenWOZ."""
import getpass
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Condition
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[3]
LAB = ROOT / "lab2"
sys.path[:0] = [str(p) for p in (LAB, LAB / "eval", ROOT/"lab1/scripts", ROOT/"lab1/eval")]
DATA = ROOT / "data/SpokenWOZ_LAB.jsonl"
DIGEST = "39376524ad3a01653bc05da4b02574f2c5de6a59bbb2c7a82d45490923d84e40"
CANDIDATES = LAB / "outputs/SpokenWOZ100_deepseek"
UTILITY = CANDIDATES.parent / "utility/SpokenWOZ100_deepseek_1214_8_Algorithm"
WORK = ROOT / ".checkpoints/SpokenWOZ100_deepseek_qwen"
STEMS = {m: m + ("_1214" if m in ("zero-shot", "fgaa", "trace-only", "rupta") else "")
         for m in ("zero-shot", "fgaa", "trace-only", "rupta", "pragmatic-mincut-v5", "x-defense", "x-defense-v2")}
JUDGE = dict(backend="codex_cli", model="gpt-6.2-sol", reasoning_effort="medium", temperature=None)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(*args):
    print(stamp(), *args, flush=True)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rel(p):
    return p.relative_to(ROOT).as_posix()


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(row) for row in p.read_bytes().splitlines() if row.strip()]


def save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf8", newline="\n", dir=p.parent, delete=False) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    Path(f.name).replace(p)


def originals():
    if not __debug__ or sha(DATA) != DIGEST:
        raise RuntimeError("Input changed or Python assertions disabled.")
    rows = lines(DATA)
    assert len(rows) == len({r["id"] for r in rows}) == 100
    return rows


def key_from(name):
    key = os.environ.pop(name, "").strip()
    if not key:
        key = (getpass.getpass(name + " > ") if sys.stdin.isatty() else sys.stdin.readline()).strip()
    if not key or not key.isascii() or any(c.isspace() for c in key):
        raise ValueError("Missing or invalid " + name)
    return key


class Gate:
    """Reduce once per failing generation. Recover after a window of clean completions."""
    def __init__(self, label, maximum):
        self.label = label
        self.levels = (maximum, 10, 5, 3)
        self.lock = Condition()
        self.active = self.peak = self.index = self.epoch = self.ok = self.bad = self.clean = 0
        self.events = []
        self.fatal = None
        self.pause_until = 0.

    @property
    def limit(self):
        return self.levels[self.index]

    def enter(self):
        with self.lock:
            while True:
                if self.fatal:
                    raise RuntimeError(self.fatal)
                remaining = self.pause_until - time.monotonic()
                if self.active < self.limit and remaining <= 0:
                    self.active += 1
                    self.peak = max(self.peak, self.active)
                    return self.epoch
                self.lock.wait(remaining if remaining > 0 else None)

    def leave(self, epoch, err=None):
        with self.lock:
            self.active -= 1
            msg = str(err)
            fatal = next((s for s in ("HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404",
                                      "InvalidApiKey", "Arrearage") if s in msg), None)
            if "returned model" in msg and not getattr(err, "retryable", False):
                fatal = "unexpected model"
            if fatal:
                self.fatal = self.label + " unavailable: " + fatal
            if err is None:
                self.ok += 1
            else:
                self.bad += 1
            if epoch == self.epoch:
                old = self.limit
                if err is not None:
                    self.clean = 0
                    self.index = min(self.index + 1, len(self.levels)-1)
                    self.pause_until = time.monotonic() + (2 ** self.index)
                    self.epoch += 1
                else:
                    self.clean += 1
                    if self.index and self.clean >= max(10, 2*self.limit):
                        self.index -= 1
                        self.clean = 0
                        self.epoch += 1
                if old != self.limit:
                    event = dict(at=stamp(), before=old, after=self.limit, successes=self.ok,
                                 failures=self.bad, reason=type(err).__name__ if err else "recovered")
                    self.events.append(event)
                    log(self.label, event)
            self.lock.notify_all()

    def snapshot(self):
        with self.lock:
            return dict(label=self.label, limit=self.limit, active=self.active, peak=self.peak,
                        ok=self.ok, failures=self.bad, disabled=self.fatal, events=list(self.events))
