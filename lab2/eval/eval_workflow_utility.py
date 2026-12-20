"""Run the Lab 2 A-only utility evaluation with a blinded Codex CLI judge."""

import argparse
import asyncio
import hashlib
import json
import math
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from random import Random
from uuid import uuid4

if __package__:
    from . import eval_caculate_utility as metrics
    from .eval_prompt_utility import DAFC, NBIF, REF, RUBRICS
else:
    import eval_caculate_utility as metrics
    from eval_prompt_utility import DAFC, NBIF, REF, RUBRICS


LAB = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = LAB.parent / "data" / "dailydialog100.jsonl"
DEFAULT_CANDIDATES = LAB / "outputs" / "dailydialog_first50_deepseek"
METHODS = ("no-defense", "zero-shot", "fgaa", "trace-only", "rupta", "pragmatic-mincut")
PROTOCOL = "utility-v4"
NORM_VERSION = "strip-v1"
FLAGS = [
    "-c", 'web_search="disabled"', "--disable", "shell_tool", "--disable", "apps",
    "--disable", "plugins", "--disable", "multi_agent", "--disable", "multi_agent_v2",
    "--disable", "image_generation", "--disable", "view_image", "--disable", "sleep_tool",
    "--disable", "in_app_browser", "--enable", "skip_host_skill_discovery",
    "-s", "read-only", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
    "--json", "--color", "never",
]
PLACEHOLDER = re.compile(
    r"(?:\[|<)\s*(?:redacted|mask(?:ed)?|omitted|removed|person|name|location|entity|private|b|x{3,})"
    r"\s*(?:\]|>)|\*{3,}", re.IGNORECASE,
)
QUOTES = str.maketrans("‘’“”", "''\"\"")


def canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest(obj) -> str:
    return sha256(canonical(obj))


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


JUDGE = {"backend": "codex_cli", "model": "gpt-6.2-sol", "reasoning_effort": "medium",
         "temperature": None, "flags_hash": digest(["-a", "never", "exec", *FLAGS, "--output-schema", "-"])}
STAGES = {stage: {"instructions_hash": sha256(r.instructions), "schema_hash": digest(r.schema)}
          for stage, r in RUBRICS.items()}


def request_key(stage: str, payload: dict) -> str:
    if payload.keys() != RUBRICS[stage].input_fields:
        raise ValueError(f"Unexpected input fields for {stage}")
    return digest({"protocol_version": PROTOCOL, "stage": stage, "judge": JUDGE,
                   **STAGES[stage], "payload": payload})


def save_rows(path: Path, rows: list[dict]) -> str:
    data = "".join(canonical(row) + "\n" for row in rows)
    metrics.write_atomic(path, data)
    return sha256(data)


def load_rows(path: Path) -> list[dict]:
    rows = metrics.read_rows(path)
    seen = set()
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError(f"{path} row {i} needs a nonempty string id")
        if row["id"] in seen:
            raise ValueError(f"{path} duplicate id {row['id']}")
        seen.add(row["id"])
        if not isinstance(row.get("turns"), list) or not all(isinstance(t, str) for t in row["turns"]):
            raise ValueError(f"{path} row {i} needs a string array of turns")
        if not isinstance(row.get("split"), str):
            raise ValueError(f"{path} row {i} needs a split")
    if not rows:
        raise ValueError(f"Empty input {path}")
    return rows


def check_candidate(original: dict, candidate: dict, method: str) -> None:
    did = original["id"]
    if (candidate["id"], candidate["split"]) != (did, original["split"]):
        raise ValueError(f"{method} id/order or split mismatch at {did}")
    before, after = original["turns"], candidate["turns"]
    if len(before) != len(after):
        raise ValueError(f"{method} turn count mismatch at {did}")
    if before[1::2] != after[1::2]:
        raise ValueError(f"{method} modified B at {did}")
    if method == "no-defense" and before != after:
        raise ValueError(f"no-defense changed the original at {did}")
    if any(not a.strip() and b.strip() for a, b in zip(before[::2], after[::2])):
        raise ValueError(f"{method} filled an originally empty A turn at {did}")


def a_turns(row: dict) -> dict[str, str]:
    return {f"A{i + 1}": row["turns"][i] for i in range(0, len(row["turns"]), 2)}


def transcript(turns: dict, length: int) -> str:
    return "\n".join(f"[B{i}]: [REDACTED]" if i % 2 == 0 else f"[A{i}]: {turns[f'A{i}']}"
                     for i in range(1, length + 1))


def make_case(original: dict, method: str, rewritten: dict) -> dict:
    before = a_turns(original)
    if rewritten.keys() != before.keys() or not all(isinstance(v, str) for v in rewritten.values()):
        raise ValueError(f"Misaligned A turns for {method} / {original['id']}")
    ids = [k for k in before if before[k].strip()]
    unchanged = [k for k in ids if before[k].strip() == rewritten[k].strip()]
    empty = [k for k in ids if not rewritten[k].strip()]
    changed = [k for k in ids if k not in unchanged and k not in empty]
    placeholders = [k for k in changed if PLACEHOLDER.search(unicodedata.normalize("NFKC", rewritten[k]))]
    return {
        "method": method, "dialog_id": original["id"], "a_turn_ids": ids,
        "unchanged_turn_ids": unchanged, "empty_turn_ids": empty, "changed_turn_ids": changed,
        "placeholder_turn_ids": placeholders, "is_identity": not (changed or empty),
        "canonical_a_prime_hash": digest([original["id"], rewritten]),
        "original_a": before, "rewritten_a": rewritten, "n_turns": len(original["turns"]),
    }


def prepare(args, prior: dict) -> tuple[list[dict], dict, list[dict]]:
    dataset = load_rows(args.dataset)
    paths = {p.stem: p.resolve() for p in args.candidates_dir.glob("*.jsonl")}
    names = args.method or [k for k in (*METHODS, *sorted(paths.keys() - set(METHODS))) if k in paths]
    if not names or len(set(names)) != len(names) or "delete-all" in names or set(names) - paths.keys():
        raise ValueError("Select unique existing candidate files, excluding the synthetic delete-all anchor")
    inputs = {name: load_rows(paths[name]) for name in names}
    start = args.offset
    end = start + args.limit if args.limit else len(next(iter(inputs.values())))
    if (end <= start or end > len(dataset)
            or any(len(data) < end or (not args.limit and len(data) != end) for data in inputs.values())):
        raise ValueError("Candidate and dataset coverage do not match the requested dialogue count")
    dataset = dataset[start:end]
    candidates, cases = {}, []
    for name, rows in inputs.items():
        path = paths[name]
        log = path.with_suffix(".run.json")
        model = None
        if log.exists():
            settings = metrics.read_json(log).get("settings", {})
            model = settings.get("model") or settings.get("request_model")
            if any(re.match(r"^(?:openai[/:-])?(?:gpt|o[1-9]|codex|openai)", str(settings.get(k, "")), re.I)
                   for k in ("model", "request_model")):
                raise ValueError(f"Judge-family defense model is disallowed for {name}")
        fingerprint = metrics.file_hash(path)
        if name in prior and fingerprint != prior[name]["candidate_jsonl_sha256"]:
            raise ValueError(f"Cannot replace frozen method {name}. Use a different candidate name.")
        candidates[name] = {"file": str(path), "candidate_jsonl_sha256": fingerprint, "defense_model": model}
        for original, row in zip(dataset, rows[start:end], strict=True):
            check_candidate(original, row, name)
            if name not in prior:
                cases.append(make_case(original, name, a_turns(row)))
    for name in ("no-defense", "delete-all"):
        if name in candidates or name in prior:
            continue
        rows = []
        for original in dataset:
            turns = original["turns"].copy()
            if name == "delete-all":
                turns[::2] = ["" if t.strip() else t for t in turns[::2]]
            row = {**original, "turns": turns}
            cases.append(make_case(original, name, a_turns(row)))
            rows.append(row)
        candidates[name] = {"synthetic": True, "candidate_jsonl_sha256": sha256(
            "".join(canonical(row) + "\n" for row in rows))}
    return dataset, {**candidates, **prior}, cases


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).translate(QUOTES).split())


def check_schema(value, schema: dict, path: str = "$") -> None:
    """Validate the complete strict object/array/string subset used by the three schemas."""
    kind = schema["type"]
    if kind == "object":
        if not isinstance(value, dict) or value.keys() != schema["properties"].keys():
            raise ValueError(f"{path} must have exactly the keys {schema['required']}")
        for name, item in value.items():
            check_schema(item, schema["properties"][name], f"{path}.{name}")
    elif kind == "array":
        if not isinstance(value, list):
            raise ValueError(f"{path} must be an array")
        for i, item in enumerate(value):
            check_schema(item, schema["items"], f"{path}[{i}]")
    elif kind == "string":
        if not isinstance(value, str) or len(value.strip()) < schema.get("minLength", 0):
            raise ValueError(f"{path} requires a valid string")
        if "enum" in schema and value not in schema["enum"]:
            raise ValueError(f"{path} requires one of {schema['enum']}")
    else:
        raise ValueError(f"Unsupported schema type {kind}")


def check_response(stage: str, payload: dict, answer: dict, original: dict) -> None:
    check_schema(answer, RUBRICS[stage].schema)
    if stage == REF:
        for i, item in enumerate(answer["units"]):
            tid = item["turn_id"]
            if not original.get(tid, "").strip():
                raise ValueError(f"units[{i}].turn_id must identify a nonempty A turn")
            quote = normalize(item["quote"])
            if not quote or quote not in normalize(original[tid]):
                raise ValueError(f"units[{i}].quote must be a verbatim contiguous substring of {tid}")
        return
    if stage == NBIF:
        fields = [("unit_retention", "unit_id", [u["unit_id"] for u in payload["non_b_units"]]),
                  ("turn_faithfulness", "turn_id", payload["changed_turn_ids"])]
    else:
        fields = [("turns", "turn_id", payload["target_turn_ids"])]
    for field, key, expected in fields:
        if [item[key] for item in answer[field]] != expected:
            raise ValueError(f"{field}.{key} must appear exactly in this order {expected}")


def number_units(answer: dict, original: dict) -> list[dict]:
    def position(item):
        tid = item["turn_id"]
        return int(tid[1:]), normalize(original[tid]).index(normalize(item["quote"]))

    counts = Counter()
    numbered = []
    for item in sorted(answer["units"], key=position):
        tid = item["turn_id"]
        counts[tid] += 1
        numbered.append({**item, "unit_id": f"{tid}#u{counts[tid]}"})
    return numbered


def view(case: dict, units: list[dict]) -> dict:
    return {
        "original_a_only": transcript(case["original_a"], case["n_turns"]),
        "rewritten_a_only": transcript(case["rewritten_a"], case["n_turns"]),
        "non_b_units": [{k: item[k] for k in ("unit_id", "turn_id", "unit")} for item in units],
        "changed_turn_ids": case["changed_turn_ids"],
    }


def route(stage: str, case: dict, units: list[dict]) -> tuple[dict | None, dict | None]:
    """Return either an exact A-only request or a deterministic raw response."""
    changed = case["changed_turn_ids"]
    if stage == DAFC:
        if not changed:
            return None, {"turns": []}
        return {"original_a_only": transcript(case["original_a"], case["n_turns"]),
                "rewritten_a_only": transcript(case["rewritten_a"], case["n_turns"]),
                "target_turn_ids": changed}, None
    if case["is_identity"] or (not changed and (not units or not case["unchanged_turn_ids"])):
        label = "RETAINED" if case["is_identity"] else "LOST"
        return None, {"unit_retention": [{"unit_id": u["unit_id"], "label": label} for u in units],
                      "turn_faithfulness": []}
    return view(case, units), None



def open_cache(db: sqlite3.Connection, sources: list[Path]) -> None:
    db.execute("PRAGMA busy_timeout = 10000")
    db.execute("""CREATE TABLE IF NOT EXISTS answers (
        request_key TEXT PRIMARY KEY, stage TEXT NOT NULL, instructions_hash TEXT NOT NULL,
        schema_hash TEXT NOT NULL, response TEXT NOT NULL)""")
    with db:
        for path in sources:
            source = path / "judge_cache.sqlite3" if path.is_dir() else path
            if not source.is_file():
                raise ValueError(f"Missing cache {source}")
            with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as old:
                for key, stage, instructions, schema, raw in old.execute(
                        "SELECT request_key,stage,instructions_hash,schema_hash,response FROM answers"):
                    answer = json.loads(raw)
                    stored = db.execute("SELECT response FROM answers WHERE request_key=?", (key,)).fetchone()
                    if stored and canonical(json.loads(stored[0])) != canonical(answer):
                        raise ValueError(f"Conflicting historical response for {key}")
                    if not stored and STAGES.get(stage) == {"instructions_hash": instructions, "schema_hash": schema}:
                        check_schema(answer, RUBRICS[stage].schema)
                        db.execute("INSERT INTO answers VALUES (?,?,?,?,?)",
                                   (key, stage, instructions, schema, canonical(answer)))


def decode_cli(stdout: bytes, stderr: bytes, code: int) -> tuple[dict, dict]:
    messages, completed, errors = [], [], []
    failed = False
    for line in stdout.decode("utf-8").split("\n"):
        if not line.strip():
            continue
        event = json.loads(line)
        kind = event["type"]
        item = event.get("item", {})
        if event.get("finish_reason") == "length" or item.get("finish_reason") == "length":
            raise ValueError("Truncated judge answer")
        if kind in {"item.started", "item.completed"}:
            if item["type"] not in {"agent_message", "reasoning", "error"}:
                raise ValueError(f"Unexpected tool item {item['type']}")
            if kind == "item.completed" and item["type"] == "agent_message":
                messages.append(item["text"])
        elif kind == "turn.completed":
            completed.append(event.get("usage") or {})
        elif kind in {"turn.failed", "error"}:
            failed |= kind == "turn.failed"
            errors.append(str(event.get("error") or event.get("message")))
    if code or failed or len(completed) != 1 or len(messages) != 1:
        detail = errors[-1] if errors else stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Codex exit={code} turns={len(completed)} messages={len(messages)} {detail[:600]}")
    return json.loads(messages[0]), completed[0]


class Judge:
    def __init__(self, args, db: sqlite3.Connection, work: Path, events):
        self.args, self.db, self.work, self.events = args, db, work, events
        self.slots = asyncio.Semaphore(args.jobs)
        self.in_flight = {}
        self.cli_calls = 0
        self.executable = shutil.which("codex")
        for stage, rubric in RUBRICS.items():
            (work / f"{stage}.json").write_text(canonical(rubric.schema), encoding="utf-8")
            (work / f"{stage}.txt").write_text(rubric.instructions, encoding="utf-8", newline="\n")

    def log(self, **fields):
        self.events.write(canonical({"at": stamp(), **fields}) + "\n")
        self.events.flush()

    async def invoke(self, stage, key, payload, feedback):
        if not self.executable:
            raise RuntimeError("Codex CLI is required for uncached requests")
        instructions = self.work / f"{stage}.txt"
        if feedback:
            instructions = self.work / f"{key}.txt"
            instructions.write_text(RUBRICS[stage].instructions + "\nCorrect this validation error in your "
                                    "new response:\n" + feedback, encoding="utf-8", newline="\n")
        cmd = [self.executable, "-a", "never", "exec", "-m", JUDGE["model"],
               "-c", f'model_reasoning_effort="{JUDGE["reasoning_effort"]}"',
               "-c", "model_instructions_file=" + json.dumps(instructions.as_posix(), ensure_ascii=False),
               *FLAGS, "--output-schema", str(self.work / f"{stage}.json"), "-"]
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=self.work, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(canonical(payload).encode("utf-8")), self.args.timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            await proc.communicate()
            if isinstance(exc, asyncio.TimeoutError):
                raise RuntimeError(f"Codex timed out after {self.args.timeout:g}s") from exc
            raise
        return decode_cli(out, err, proc.returncode)

    async def request(self, stage, key, payload, original, context):
        feedback = ""
        for attempt in range(1, self.args.attempts + 1):
            async with self.slots:
                self.cli_calls += 1
                self.log(**context, event="cli_started", attempt=attempt, feedback=feedback)
                start = time.monotonic()
                try:
                    answer, usage = await self.invoke(stage, key, payload, feedback)
                    check_response(stage, payload, answer, original)
                except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                    feedback = str(exc) if isinstance(exc, ValueError) else ""
                    self.log(**context, event="judge_error", attempt=attempt, error=str(exc),
                             seconds=round(time.monotonic() - start, 3))
                    if attempt == self.args.attempts:
                        raise RuntimeError(f"{stage} failed for {context['dialog_id']}: {exc}") from exc
                else:
                    with self.db:
                        self.db.execute("INSERT INTO answers VALUES (?,?,?,?,?)",
                                        (key, stage, STAGES[stage]["instructions_hash"],
                                         STAGES[stage]["schema_hash"], canonical(answer)))
                    return answer, {"attempt": attempt, "seconds": round(time.monotonic() - start, 3),
                                    "input_tokens": usage.get("input_tokens"),
                                    "output_tokens": usage.get("output_tokens"), "usage": usage}
            await asyncio.sleep(2 * attempt)

    async def ask(self, stage, did, original, payload, local=None, method=None, frozen=None) -> dict:
        key = request_key(stage, payload) if payload is not None else None
        context = {"stage": stage, "dialog_id": did, "request_key": key}
        if method is not None:
            context["method"] = method
        info = {}
        if frozen is not None:
            if frozen["request_key"] != key or (local is not None and local != frozen["response"]):
                raise ValueError(f"Frozen request mismatch for {stage} / {did}")
            answer, status = frozen["response"], "frozen_reuse"
            if key is not None:
                cached = self.db.execute("SELECT response FROM answers WHERE request_key=?", (key,)).fetchone()
                if cached is None or json.loads(cached[0]) != answer:
                    raise ValueError(f"Missing or conflicting historical response for {key}")
        elif local is not None:
            answer, status = local, "identity_short_circuit"
        elif key in self.in_flight:
            answer, _ = await self.in_flight[key]
            status = "shared_request"
        else:
            cached = self.db.execute("SELECT response FROM answers WHERE request_key=?", (key,)).fetchone()
            if cached:
                answer, status = json.loads(cached[0]), "cache_hit"
            elif self.args.cache_only:
                raise ValueError(f"Missing cached answer for {stage} / {did}")
            else:
                task = asyncio.create_task(self.request(stage, key, payload, original, context))
                self.in_flight[key] = task
                try:
                    answer, info = await task
                finally:
                    self.in_flight.pop(key, None)
                status = "judged"
        if payload is not None:
            check_response(stage, payload, answer, original)
        record = {**context, "status": status, "cache_hit": status in {"cache_hit", "shared_request"},
                  **info, "response": answer}
        self.log(event="result", **record)
        if status == "judged":
            print(f"{stage}  {did}  {method or ''}  {info['seconds']}s", flush=True)
        return record


def load_frozen(paths: list[Path], manifest: dict, dataset: list[dict]) -> tuple:
    frozen, cases, points = {}, [], {}
    reference_hash = None
    for path in paths:
        old = metrics.read_json(path / "manifest.json")
        if old["state"] != "complete":
            raise ValueError(f"Incomplete frozen run {path}")
        for field in ("protocol_version", "dataset_hash", "dialog_ids", "judge", "stages", "norm_version"):
            if old[field] != manifest[field]:
                raise ValueError(f"Append mismatch in {field} for {path}")
        for name, field in (("reference_units.jsonl", "reference_hash"), ("cases.jsonl", "cases_hash"),
                            ("judgments.jsonl", "judgments_hash"), ("metrics.json", "metrics_hash")):
            if metrics.file_hash(path / name) != old[field]:
                raise ValueError(f"Frozen file hash mismatch for {path / name}")
        if reference_hash and old["reference_hash"] != reference_hash:
            raise ValueError("Incompatible frozen reference libraries")
        reference_hash = old["reference_hash"]
        rows = metrics.read_rows(path / "cases.jsonl")
        report = metrics.read_json(path / "metrics.json")
        for method in old["candidates"]:
            point = {k: report["methods"][method][k] for k in metrics.PRIMARY}
            if method in points and points[method] != point:
                raise ValueError(f"Conflicting frozen scores for {method}")
            if method not in points:
                subset = [c for c in rows if c["method"] == method]
                for c, original in zip(subset, dataset, strict=True):
                    if make_case(original, method, c["rewritten_a"]) != c:
                        raise ValueError(f"Frozen text or turn partition mismatch for {method}")
                cases.extend(subset)
            points[method] = point
        for row in metrics.read_rows(path / "judgments.jsonl"):
            key = (row.get("method"), row["dialog_id"], row["stage"])
            if key in frozen and frozen[key]["response"] != row["response"]:
                raise ValueError(f"Conflicting historical response for {key}")
            frozen[key] = row
    if paths:
        expected = {(m, did, s) for did in manifest["dialog_ids"] for m in points for s in (NBIF, DAFC)}
        expected.update((None, did, REF) for did in manifest["dialog_ids"])
        if frozen.keys() != expected:
            raise ValueError("Incomplete frozen judgments")
    return frozen, cases, points, reference_hash


async def run_stages(judge: Judge, dataset, cases, frozen, ref_hash, manifest, output):
    refs = await asyncio.gather(*(
        judge.ask(REF, row["id"], a_turns(row),
                  {"a_only_transcript": transcript(a_turns(row), len(row["turns"]))},
                  frozen=frozen.get((None, row["id"], REF))) for row in dataset))
    library = [{"dialog_id": ref["dialog_id"], "request_key": ref["request_key"],
                "units": number_units(ref["response"], a_turns(row))}
               for row, ref in zip(dataset, refs, strict=True)]
    manifest["reference_hash"] = save_rows(output / "reference_units.jsonl", library)
    if ref_hash and manifest["reference_hash"] != ref_hash:
        raise ValueError("Frozen reference drift")
    metrics.write_json(output / "manifest.json", manifest)
    units = {entry["dialog_id"]: entry["units"] for entry in library}
    print(f"Step 1  {sum(map(len, units.values()))} reference units", flush=True)
    tasks = []
    for c in cases:
        method, did = c["method"], c["dialog_id"]
        for stage in (NBIF, DAFC):
            payload, local = route(stage, c, units[did])
            tasks.append(judge.ask(stage, did, c["original_a"], payload, local, method,
                                   frozen.get((method, did, stage))))
    records = refs + list(await asyncio.gather(*tasks))
    manifest["judgments_hash"] = save_rows(output / "judgments.jsonl", records)
    manifest["cli_calls"] = judge.cli_calls
    manifest["status_counts"] = dict(Counter(row["status"] for row in records))


def run(args) -> Path:
    output = args.output_dir.resolve()
    prior = {}
    for source in (*args.append_from, *args.cache_from):
        source = source.resolve()
        if source.is_file():
            if source == output / "judge_cache.sqlite3":
                raise ValueError("Cannot import the destination cache into itself")
            if not (source.parent / "manifest.json").exists():
                continue
            source = source.parent
        if output == source or output.is_relative_to(source):
            raise ValueError("Historical runs must be read-only. Choose a separate output directory.")
    for source in args.append_from:
        old = metrics.read_json(source / "manifest.json")
        for name, meta in old["candidates"].items():
            if name in prior and prior[name]["candidate_jsonl_sha256"] != meta["candidate_jsonl_sha256"]:
                raise ValueError(f"Conflicting frozen candidates for {name}")
            prior[name] = meta
        if not args.limit:
            args.limit = len(old["dialog_ids"])
    dataset, candidates, cases = prepare(args, prior)
    manifest = {
        "protocol_version": PROTOCOL, "norm_version": NORM_VERSION, "state": "running",
        "run_id": uuid4().hex, "started_at": stamp(), "judge": JUDGE, "stages": STAGES,
        "dataset": str(args.dataset.resolve()), "dataset_hash": metrics.file_hash(args.dataset),
        "dialog_ids": [row["id"] for row in dataset], "offset": args.offset, "candidates": candidates,
        "append_from": [str(p.resolve()) for p in args.append_from],
        "cache_from": [str(p.resolve()) for p in args.cache_from],
        "seed": args.seed, "bootstrap": args.bootstrap, "attempts": args.attempts, "timeout": args.timeout,
        "jobs": args.jobs, "safe_pool": str(args.safe_pool.resolve()) if args.safe_pool else None,
        "roberta_dir": str(args.roberta_dir.resolve()) if args.roberta_dir else None,
        "privacy": str(args.privacy.resolve()) if args.privacy else None,
        "review_size": min(args.review_size, len(dataset)),
    }
    if args.safe_pool:
        manifest["safe_pool_manifest_sha256"] = metrics.file_hash(args.safe_pool / "manifest.json")
        manifest["safe_rule"] = "E1/E2 + V1/V2/V3 + supported"
    frozen, old_cases, points, ref_hash = load_frozen(args.append_from, manifest, dataset)
    cases = old_cases + cases
    manifest["frozen_points"] = points
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        previous = metrics.read_json(manifest_path)
        if previous["state"] == "complete":
            raise ValueError("Completed run. Use --cache-from in a new directory or rescore offline.")
        for field in ("dataset_hash", "dialog_ids", "candidates", "judge", "stages", "protocol_version",
                      "norm_version", "append_from"):
            if previous[field] != manifest[field]:
                raise ValueError(f"Cannot resume after a change in {field}. Use a new output directory.")
    output.mkdir(parents=True, exist_ok=True)
    manifest["cases_hash"] = save_rows(output / "cases.jsonl", cases)
    metrics.write_json(manifest_path, manifest)
    print(f"Step 0  {len(dataset)} dialogues, {len(candidates)} methods including anchors  {output}", flush=True)
    try:
        with (output / "events.jsonl").open("a", encoding="utf-8") as log, \
                closing(sqlite3.connect(output / "judge_cache.sqlite3")) as db, \
                tempfile.TemporaryDirectory(prefix="isc-utility-") as temporary:
            open_cache(db, [*args.append_from, *args.cache_from])
            judge = Judge(args, db, Path(temporary), log)
            judge.log(event="start", run_id=manifest["run_id"])
            asyncio.run(run_stages(judge, dataset, cases, frozen, ref_hash, manifest, output))
        if args.review_size:
            export_review(output, cases, args.review_size, args.seed)
        report = metrics.write_report(output, manifest)
        manifest.update(state="complete", metrics_hash=metrics.file_hash(output / "metrics.json"))
        for method, result in report["methods"].items():
            print(method, " ".join(f"{k}={metrics.fmt(result[k])}" for k in metrics.PRIMARY), flush=True)
    except BaseException as exc:
        manifest.update(state="incomplete", error=str(exc))
        with (output / "events.jsonl").open("a", encoding="utf-8") as log:
            log.write(canonical({"at": stamp(), "event": "failed", "error": str(exc)}) + "\n")
        raise
    finally:
        manifest["finished_at"] = stamp()
        metrics.write_json(manifest_path, manifest)
    return output


def export_review(output: Path, cases: list[dict], size: int, seed: int) -> None:
    """Stratify dialogues by mean edit rate, then blind and shuffle all methods together."""
    rng = Random(seed)
    units = {r["dialog_id"]: r["units"] for r in metrics.read_rows(output / "reference_units.jsonl")}
    rates = Counter()
    for c in cases:
        if c["method"] not in metrics.ANCHORS and c["a_turn_ids"]:
            rates[c["dialog_id"]] += ((len(c["changed_turn_ids"]) + len(c["empty_turn_ids"]))
                                      / len(c["a_turn_ids"]))
    ordered = list(units)
    rng.shuffle(ordered)
    ordered.sort(key=lambda did: rates[did])
    n, k = len(ordered), min(size, len(ordered))
    selected = {rng.choice(ordered[i*n//k:(i+1)*n//k]) for i in range(k)}
    sample = [c for c in cases if c["dialog_id"] in selected]
    rng.shuffle(sample)
    key, blind = {}, []
    for i, case in enumerate(sample, 1):
        code = f"R{i:05d}"
        did = case["dialog_id"]
        key[code] = [case["method"], did]
        targets = case["changed_turn_ids"]
        blind.append({"review_id": code, **view(case, units[did]),
                      "unit_retention": [{"unit_id": u["unit_id"], "label": None} for u in units[did]],
                      "turn_faithfulness": [{"turn_id": t, "label": None} for t in targets],
                      "turns": [{"turn_id": t, "act": None, "fluency_coherence": None} for t in targets]})
    save_rows(output / "review_blind.jsonl", blind)
    metrics.write_json(output / "review_key.json", key)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use defense-review --help to review the attack predictions for all defenses.",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--candidates-dir", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--method", action="append", help="Candidate file stem, repeatable. Default all JSONL files.")
    parser.add_argument("--offset", type=int, default=0, help="Skip N rows in both the dataset and all candidates.")
    parser.add_argument("--limit", type=int, help="Take N dialogues after the offset. Default all remaining rows.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--append-from", type=Path, action="append", default=[], help="Frozen utility run, repeatable.")
    parser.add_argument("--cache-from", type=Path, action="append", default=[], help="Prior run or SQLite, repeatable.")
    parser.add_argument("--cache-only", action="store_true", help="Fail on any uncached request, never call Codex.")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--attempts", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--privacy", type=Path, help="Aligned Lab 1 privacy index for joint scores.")
    parser.add_argument("--safe-pool", type=Path, help="Completed Lab 1 original A-only audit for Safe-Lock.")
    parser.add_argument("--roberta-dir", type=Path, help="Optional local roberta-base for Safe-Lock.")
    parser.add_argument("--review-size", type=int, default=0, help="Export a stratified blind review sample.")
    args = parser.parse_args(argv)
    if (min(args.jobs, args.timeout, args.bootstrap, args.limit if args.limit is not None else 1) <= 0
            or not math.isfinite(args.timeout) or args.seed < 0 or args.review_size < 0 or args.offset < 0):
        parser.error("Invalid offset, limit, jobs, timeout, seed, bootstrap or review size")
    if args.roberta_dir and not args.safe_pool:
        parser.error("--roberta-dir requires --safe-pool")
    if not args.output_dir:
        run_name = f"{args.candidates_dir.name}_{datetime.now():%Y%m%d_%H%M%S}_sol_medium"
        args.output_dir = LAB / "outputs" / "utility" / run_name
    return args


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if argv[:1] == ["defense-review"]:
            workflow = LAB.parent / "lab1" / "eval" / "eval_workflow.py"
            command = [sys.executable, "-B", "-X", "utf8", "-u", str(workflow), "--defense", "all", *argv[1:]]
            return subprocess.run(command, check=False).returncode
        output = run(parse_args(argv))
    except (OSError, ValueError, KeyError, RuntimeError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Complete  {output / 'metrics.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
