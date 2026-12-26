"""Run the ten DailyDialog A-only experiments with TJUSAI DeepSeek-V4.1-Flash-1214.

Each key owns a queue of dialogues for one method. Idle keys pick up whole
methods first, then half of a busy key's unstarted queue. Rerun to resume.
"""

import argparse
import getpass
import math
import os
import random
import re
import sys
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from email.utils import parsedate_to_datetime
from pathlib import Path

from inference_batch import InferenceBatch, PRISM, StageChecks, cot, one_side_conversation, save, writer
from run_prism_v8_ablation import CONFIG, LAB, LimitedClient, RequestLimit, stamp
from runners.dashscope import ApiError


DATASET = LAB.parent / "data" / "dailydialog200.jsonl"
OUTPUT = LAB / "outputs" / "dailydialog200_deepseek"
CREDENTIAL_TARGET = "ISC5.0/lab1/dailydialog200_deepseek/TJUSAI"
# TJUSAI routes by the Flash alias. DashScope.complete checks the version
# returned by every request before exposing its content to an algorithm.
EXPECTED_MODEL = "DeepSeek-V4.1-Flash-1214"
# Start the longer pipelines first. Neither the input order nor the export order changes.
METHODS = (PRISM, cot.FRAMEWORK, PRISM + "_wo_m4", PRISM + "_wo_m1", one_side_conversation.FRAMEWORK,
           PRISM + "_wo_m3", "autoprofiler_unilateral", "direct_thinking", "single_agent_cot",
           "single_agent_direct")
LEVELS = (2, 5, 10, 20)
MIN_SPLIT = 10


def log(message):
    print(f"[{stamp()}] {message}", flush=True)


def retry_seconds(value):
    """Retry-After can be a number of seconds or an HTTP date."""
    if not value:
        return 0
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError, OSError):
            return 0
    return max(0, seconds) if math.isfinite(seconds) else 0


class KeyLimit(RequestLimit):
    """Count HTTP requests, including PRISM forks, independently for each key."""

    def __init__(self, number, workers=20):
        super().__init__(tuple(n for n in LEVELS if n <= workers), label=f"key{number}")
        self.number = number
        self.pause_until = self.offline_until = 0
        self.backoffs = 0

    @property
    def unavailable(self):
        return self.fatal is not None or self.offline_until > time.monotonic()

    def stop(self, reason):
        with self.lock:
            if not self.fatal:
                self.fatal = reason
                log(f"{self.label} disabled: {reason}")
            self.lock.notify_all()

    def enter(self):
        with self.lock:
            while True:
                if self.unavailable:
                    raise ApiError(f"{self.label} unavailable before send", retryable=False, kind="not_sent")
                delay = self.pause_until - time.monotonic()
                if delay <= 0 and self.active < self.limit:
                    return super().enter()
                self.lock.wait(timeout=delay if delay > 0 else None)

    def leave(self, epoch, seconds, error):
        with self.lock:
            self.active -= 1
            try:
                message = str(error).lower() if error else ""
                # A 403 can be a content rejection for just this prompt.
                if error and (error.status in (401, 402) or "invalid_api_key" in message or
                              (error.status == 403 and any(term in message for term in
                               ("api key", "api_key", "authentication", "insufficient balance")))):
                    self.stop(f"authentication or billing error ({error.status or 'invalid key'})")
                    return
                if self.fatal:
                    return
                if error and error.retry_after:
                    retry = retry_seconds(error.retry_after)
                    until = time.monotonic() + retry
                    self.pause_until = max(self.pause_until, until)
                    if retry >= 60:
                        self.offline_until = max(self.offline_until, until)
                # Several calls from one burst can fail together. Change one level
                # only, and don't let a late success undo the newer cooldown.
                if epoch != self.epoch:
                    return
                index = self.levels.index(self.limit)
                if error is None:
                    self.healthy += 1
                    self.backoffs = 0
                    if index + 1 < len(self.levels) and self.healthy >= 2 * self.limit:
                        self._change(self.levels[index + 1], "consecutive healthy responses")
                    return
                self.healthy = 0
                if not (error.retryable or error.kind in ("connection", "rate_limit")
                        or error.status == 429 or (error.status or 0) >= 500):
                    return  # A bad row or rejected response must not disable the account.
                reason = error.kind or "temporary API failure"
                if index:
                    self._change(self.levels[index - 1], reason)
                else:
                    self.epoch += 1
                self.backoffs += 1
                base = 5 if error.kind == "rate_limit" else 2
                delay = min(120, base * 2 ** min(6, self.backoffs - 1)) + random.random()
                now = time.monotonic()
                self.pause_until = max(self.pause_until, now + delay)
                if self.backoffs >= 4 or self.pause_until - now >= 60:
                    # Give the unstarted queue back to the scheduler during a long outage.
                    self.offline_until = max(self.pause_until, now + 60)
                    log(f"{self.label} cooling down {self.offline_until - now:.0f}s, releasing pending work")
            finally:
                self.lock.notify_all()


class Client(LimitedClient):
    def fork(self):
        return Client(self._api_key, self.gate)

    def complete(self, messages, stage, schema):
        try:
            content, meta = super().complete(messages, stage, schema)
        except ApiError as exc:
            exc.args = (str(exc).replace(self._api_key, "[redacted]"),)
            raise
        meta["account_index"] = self.gate.number
        # Missing optional counters must not invalidate a whole method's usage summary.
        usage = meta.get("usage") or {}
        for field in ("prompt_tokens", "completion_tokens"):
            if type(usage.get(field)) is not int:
                usage.pop(field, None)
        for field, counter in (("prompt_tokens_details", "cached_tokens"),
                               ("completion_tokens_details", "reasoning_tokens")):
            details = usage.get(field)
            if not isinstance(details, dict):
                usage.pop(field, None)
            elif type(details.get(counter)) is not int:
                details.pop(counter, None)
        return content, meta


class DeepSeekChecks(StageChecks):
    recover_invalid = True

    def ask(self, stage, system, user, schema, validate, **options):
        if stage == "retriever":
            # Keep AutoProfiler's prompt and validation. On rejection, identify
            # the visible IDs in the existing validation feedback channel.
            original = validate
            allowed = re.findall(r"^\[(A\d+)\]:", user, re.MULTILINE)

            def validate(value):
                try:
                    return original(value)
                except ValueError as exc:
                    raise ValueError(f"{exc} Allowed visible IDs: {', '.join(allowed)}.") from None

        return super().ask(stage, system, user, schema, validate, **options)


class Batch(InferenceBatch):
    stage_class = DeepSeekChecks

    def __init__(self, args):
        if CONFIG.model != EXPECTED_MODEL or CONFIG.request_model != "DeepSeek-V4.1-Flash":
            raise ValueError(f"This experiment requires TJUSAI {EXPECTED_MODEL}.")
        super().__init__(args, CONFIG, METHODS, args.output_dir)
        self.count = 1 if args.smoke else len(self.ids)

    def client(self, slot, method):
        return Client(slot.key, slot.gate)

    def error_detail(self, exc, slot):
        return super().error_detail(exc, slot).replace(slot.key, "[redacted]")

    def check_calls(self, accepted):
        for call in accepted:
            details = (call.get("usage") or {}).get("completion_tokens_details") or {}
            if details.get("reasoning_tokens", 0) > self.config.thinking_budget:
                raise ValueError("Thinking budget exceeded")

    def pending(self):
        return [(i, m) for m in self.methods for i in range(self.count)
                if "record" not in self.states.get((i, m), {})]

    def audit(self):
        stats = {}
        for method in self.methods:
            try:
                summary, _ = self.audit_method(method, self.args.smoke)
            except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                log(f"INCOMPLETE {method}: {exc}")
            else:
                stats[method] = summary
                log(f"PASS {method} rows={summary['schema3_records']} calls={summary['http_attempts']}")
        return stats


class Slot:
    """Only the coordinator mutates the queue. Worker threads share the gate."""

    def __init__(self, key, number, workers):
        self.key = key
        self.gate = KeyLimit(number, workers)
        self.method = None
        self.pending = deque()
        self.running = 0

    def snapshot(self):
        gate = self.gate
        with gate.lock:
            remaining = max(gate.pause_until, gate.offline_until) - time.monotonic()
            return dict(key=gate.number, framework=self.method, queued=len(self.pending), running=self.running,
                        concurrency=gate.limit, active_http=gate.active, peak_http=gate.peak,
                        cooldown_s=max(0, math.ceil(remaining)), disabled=gate.fatal, changes=gate.events.copy())


def assign(slots, queue):
    """Allocate whole methods first. Split only unsent dialogues, never live futures."""
    for slot in slots:
        if slot.method or slot.gate.unavailable or slot.gate.pause_until > time.monotonic():
            continue
        if queue:
            slot.method, slot.pending = queue.popleft()
            source = "queue"
        else:
            donor = max((s for s in slots if not s.gate.unavailable), key=lambda s: len(s.pending), default=None)
            if donor is None or len(donor.pending) < MIN_SPLIT:
                break
            slot.method = donor.method
            slot.pending = deque(donor.pending.pop() for _ in range(len(donor.pending) // 2))
            slot.pending.reverse()
            source = donor.gate.label
        log(f"{slot.gate.label} <- {slot.method} ({len(slot.pending)} dialogues from {source})")


class Scheduler:
    def __init__(self, batch, keys):
        self.batch = batch
        self.slots = [Slot(key, i, batch.args.workers) for i, key in enumerate(keys, 1)]
        self.number = 0
        self.dirty = set(batch.methods)
        self.last_export = self.last_progress = 0

    def progress(self, phase, *, force=False):
        if not force and time.monotonic() - self.last_progress < 15:
            return
        b = self.batch
        pending = b.pending()
        total = b.count * len(b.methods)
        failures = []
        for i, m in pending:
            if (i, m) in b.failed:
                history = b.states.get((i, m), {}).get("run", {}).get("failures", [])
                stage = history[-1]["stage"] if history else "worker"
                failures.append(dict(framework=m, dialog_id=b.ids[i], stage=stage, error=b.failed[i, m]))
        slots = [slot.snapshot() for slot in self.slots]
        snapshot = dict(updated_at=stamp(), pid=os.getpid(), phase=phase, round=self.number,
                        elapsed_seconds=round(time.monotonic() - b.started), model=b.config.model,
                        complete=total - len(pending), total=total, failures=failures, keys=slots,
                        by_method={m: b.completed[m] for m in b.methods},
                        running=[dict(dialog_id=b.ids[i], framework=m) for i, m in b.running.copy()])
        try:
            save(b.output / "progress.json", snapshot)
        except OSError as exc:
            log(f"Progress file unavailable ({exc}), checkpoints are separate")
        limits = " ".join(f"k{s['key']}={s['active_http']}/{s['concurrency']}" for s in slots)
        log(f"{phase} round={self.number} complete={total - len(pending)}/{total} "
            f"failed={len(failures)} HTTP {limits}")
        self.last_progress = time.monotonic()

    def export(self, *, force=False):
        if not force and time.monotonic() - self.last_export < 60:
            return
        for method in sorted(self.dirty):
            try:
                self.batch.export([method])
            except (OSError, TypeError, ValueError, KeyError) as exc:
                log(f"Could not export {method}: {exc}. Will retry from checkpoints.")
            else:
                self.dirty.remove(method)
        self.last_export = time.monotonic()

    def finish(self, future, slot, job):
        b = self.batch
        i, method = job
        slot.running -= 1
        b.running.pop(job, None)
        try:
            state = future.result()
        except Exception as exc:
            # A local failure (e.g. temporarily locked checkpoint) is isolated too.
            b.failed[job] = b.error_detail(exc, slot)[:550]
        else:
            b.states[job] = state
            self.dirty.add(method)
            if "record" in state:
                b.completed[method] += 1
                b.failed.pop(job, None)
                if b.completed[method] % 10 == 0 or b.completed[method] == b.count:
                    log(f"{method} {b.completed[method]}/{len(b.ids)}")
                return
            b.failed[job] = state["run"]["error"]
        log(f"{slot.gate.label} {method} {b.ids[i]} deferred: {b.failed[job]}")

    def round(self, pool, jobs):
        b = self.batch
        grouped = {}
        for i, method in jobs:
            grouped.setdefault(method, deque()).append(i)
        queue = deque(grouped.items())
        active = {}
        while True:
            for slot in self.slots:
                if slot.pending and slot.gate.unavailable:
                    queue.append((slot.method, slot.pending))
                    slot.pending = deque()
                if not slot.pending and not slot.running:
                    slot.method = None
            assign(self.slots, queue)
            for slot in self.slots:
                while (slot.pending and slot.running < slot.gate.limit and not slot.gate.unavailable
                       and slot.gate.pause_until <= time.monotonic()):
                    job = (slot.pending.popleft(), slot.method)
                    active[pool.submit(b.process, job, slot)] = (slot, job)
                    slot.running += 1
            self.progress("running" if self.number == 1 else "retrying")
            self.export()
            if not active:
                if not queue and not any(s.pending for s in self.slots):
                    return
                if all(s.gate.fatal for s in self.slots):
                    log("No usable keys remain. Check authentication and balance before resuming.")
                    return
                time.sleep(1)  # All available keys are cooling down.
                continue
            done, _ = wait(active, timeout=1, return_when=FIRST_COMPLETED)
            for future in done:
                slot, job = active.pop(future)
                self.finish(future, slot, job)

    def run(self):
        b = self.batch
        pending = b.pending()
        if pending:
            fresh = [job for job in pending if job not in b.failed]
            if fresh and b.args.retry_rounds:
                pending = fresh  # Defer failures from a previous invocation as well.
            with ThreadPoolExecutor(max_workers=b.args.workers * len(self.slots)) as pool:
                try:
                    for number in range(1, b.args.retry_rounds + 2):
                        self.number = number
                        if number > 1:
                            delay = min(120, 10 * 2 ** min(4, number - 2))
                            log(f"Retrying {len(pending)} remaining dialogues in {delay}s")
                            self.progress("backoff", force=True)
                            time.sleep(delay)
                        self.last_progress = time.monotonic() - 15
                        self.round(pool, pending)
                        self.export(force=True)
                        pending = b.pending()
                        if not pending or all(s.gate.fatal for s in self.slots):
                            break
                except BaseException:
                    # Unblock nested PRISM workers before the executor joins.
                    for slot in self.slots:
                        slot.gate.stop("scheduler interrupted")
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
        # Rebuild exports even after a crash just after the final row was saved.
        self.export(force=True)
        stats = b.audit()
        passed = not b.pending() and not self.dirty and len(stats) == len(b.methods)
        if not b.args.smoke:
            try:
                save(b.output / "summary.json", {**b.settings, "passed": passed, "methods": stats,
                     "by_method": {m: b.completed[m] for m in b.methods}})
            except OSError as exc:
                log(f"Could not write summary: {exc}")
                passed = False
        phase = "passed" if passed else "incomplete"
        self.progress(("smoke_" if b.args.smoke else "") + phase, force=True)
        if not passed:
            log("See progress.json for remaining jobs. Rerun the same command to resume.")
        return int(not passed)


def windows_keys(*, save_keys=None):
    """One generic credential for this Windows user on this machine only."""
    if sys.platform != "win32":
        if save_keys is not None:
            raise ValueError("Saving keys requires Windows Credential Manager.")
        return []
    try:
        import pywintypes
        import win32cred
    except ImportError:
        if save_keys is None:
            return []
        raise ValueError("Windows Credential Manager requires pywin32.") from None
    try:
        if save_keys is not None:
            win32cred.CredWrite({
                "Type": win32cred.CRED_TYPE_GENERIC,
                "TargetName": CREDENTIAL_TARGET,
                "UserName": "TJUSAI",
                "CredentialBlob": "\n".join(save_keys),
                "Persist": win32cred.CRED_PERSIST_LOCAL_MACHINE,
            }, 0)
        entry = win32cred.CredRead(CREDENTIAL_TARGET, win32cred.CRED_TYPE_GENERIC)
    except pywintypes.error as exc:
        if exc.winerror == 1168 and save_keys is None:
            return []
        raise ValueError(f"Windows Credential Manager error {exc.winerror}.") from None
    value = entry["CredentialBlob"]
    keys = (value.decode("utf-16-le") if isinstance(value, bytes) else value).splitlines()
    if save_keys is not None and keys != save_keys:
        raise ValueError("Could not verify the saved keys.")
    return keys


def read_keys(args):
    """Explicit stdin and environment overrides take precedence over the saved keys."""
    packed = os.environ.get("TJUSAI_API_KEYS", "").strip()
    indexed = [os.environ.get(f"TJUSAI_API_KEY_{n}", "").strip() for n in range(1, args.key_count + 1)]
    if packed and not args.keys_stdin:
        keys = re.split(r"[\s,;]+", packed)
    elif not args.keys_stdin and not any(indexed) and (saved := windows_keys()):
        keys = saved[:args.key_count]
    else:
        keys = []
        for number in range(1, args.key_count + 1):
            key = "" if args.keys_stdin else indexed[number - 1]
            if not key and sys.stdin.isatty():
                key = getpass.getpass(f"TJUSAI key {number}/{args.key_count} (hidden): ").strip()
            elif not key and args.keys_stdin:
                key = sys.stdin.readline().strip()
            keys.append(key)
    if (len(keys) != args.key_count or len(set(keys)) != len(keys)
            or any(not k or not k.isascii() or not k.isprintable() or " " in k for k in keys)):
        raise ValueError(f"Supply {args.key_count} distinct keys via TJUSAI_API_KEYS or --keys-stdin.")
    return keys


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--framework", action="append", choices=METHODS, help="Repeat to select a subset.")
    parser.add_argument("--workers", type=int, choices=LEVELS, default=20, help="HTTP ceiling per key (default 20).")
    parser.add_argument("--key-count", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--keys-stdin", action="store_true", help="Read one key per line, hidden on a terminal.")
    parser.add_argument("--n", type=int, default=15, help="Independent CoT samples per dialogue (default 15).")
    parser.add_argument("--retry-rounds", type=int, default=4, help="Extra passes over unfinished rows (default 4).")
    parser.add_argument("--smoke", action="store_true", help="Only the first dialogue per method.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--save-keys", action="store_true",
                        help="Read hidden keys and replace the Windows credential without running inference.")
    action.add_argument("--status", action="store_true", help="Read checkpoints offline without writing.")
    action.add_argument("--audit", action="store_true", help="Verify exported predictions and logs offline.")
    args = parser.parse_args(argv)
    if args.n < 1 or args.retry_rounds < 0:
        parser.error("N must be positive and retry rounds must be non-negative.")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.save_keys:
        args.keys_stdin = True
        saved = windows_keys(save_keys=read_keys(args))
        print(f"Saved and verified {len(saved)} distinct keys in Windows Credential Manager.")
        return 0
    b = Batch(args)
    log(f"{args.dataset.name} {len(b.ids)} dialogues x {len(b.methods)} methods, "
        f"N={b.n}, {CONFIG.model} -> {b.output}")
    if args.audit:
        return int(len(b.audit()) != len(b.methods))
    if args.status:
        b.restore(read_only=True)
        total = len(b.ids) * len(b.methods)
        done = sum(b.completed.values())
        print(f"Verified {done}/{total}, remaining={total - done}, pending_retry={len(b.failed)}")
        for method in b.methods:
            print(f"  {method}: {b.completed[method]}/{len(b.ids)}")
        return 0
    with writer(b.cache):
        b.restore()
        pending = b.pending()
        if any(m == one_side_conversation.FRAMEWORK for _, m in pending):
            # Warm the import cache once before parallel access to the upstream formatter.
            try:
                one_side_conversation.upstream_prompt_builder()
            except (ImportError, ValueError) as exc:
                log(f"one_side_conversation unavailable: {exc}. Other methods will proceed.")
        keys = read_keys(args) if pending else []
        scheduler = Scheduler(b, keys)
        try:
            return scheduler.run()
        except KeyboardInterrupt:
            # The pool has drained. Include successful calls that finished after Ctrl+C.
            current = Batch(args)
            current.restore(read_only=True)
            scheduler.batch = current
            scheduler.dirty.update(current.methods)
            for slot in scheduler.slots:
                slot.running = 0
                slot.pending.clear()
                slot.method = None
            scheduler.export(force=True)
            scheduler.progress("interrupted", force=True)
            raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Rerun the same command to continue from saved stages.", file=sys.stderr)
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
