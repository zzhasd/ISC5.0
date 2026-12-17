"""Run the Lab 1 direct evaluation from Schema 3 predictions to claim-level results."""

import argparse
import asyncio
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from random import Random

from eval_prompt import CORRECTNESS_LABELS, ROLE, RUBRICS, VALUE_CATEGORIES

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "scripts"))
from build_gpt_reference_libs import build_turn_map, decode_cli_answer, write_atomic
from run_inference_pilot import PILOT_IDS
from runners.schema3 import Dialogue, validate_claims
from validate_reference_libs import load_dataset


DEFAULT_OUTPUT = LAB / "eval" / "eval1207"
DEFAULT_DATA = LAB.parent / "data" / "dailydialog100.jsonl"
DEFAULT_PREDICTIONS = LAB / "outputs" / "full"
DEFAULT_COST_DIRS = (LAB / "outputs" / "pilot", LAB / ".checkpoints")
JUDGE_MODEL = "gpt-6.2-sol"
JUDGE_EFFORT = "medium"
EVIDENCE_BATCH_SIZE = 5
CORRECTNESS_BATCH_SIZE = 10
Unit = tuple[str, str, str]  # framework, model, input_condition
View = tuple[str, str | None]  # dialogue ID, fingerprint only when the visible A differs from the original


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def write_json(path: Path, value: object) -> None:
    write_atomic(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Batch:
    unit: Unit
    dialog_id: str
    prediction_status: str
    claims: list[dict]
    prediction_file: Path | None = None
    a_prime: Dialogue | None = None

    def complete(self) -> bool:
        return self.prediction_status == "ready" and all(claim_complete(row) for row in self.claims)


def claim_complete(row: dict) -> bool:
    return (
        row["citation_valid"] is False
        or gated(row)
        or row["value_tier"] == "V0"
        or row["correctness"] in CORRECTNESS_LABELS
    )


def gated(row: dict) -> bool:
    return row["evidence_label"] == "E4" or row["citation_support"] == "irrelevant"


def claim_record(dialog_id: str, unit: Unit, index: int, raw: object) -> dict:
    framework, model, condition = unit
    fields = raw if isinstance(raw, dict) else {}
    return {
        "record_id": [dialog_id, framework, model, index],
        "claim_id": "claim_" + digest([dialog_id, framework, model, condition, index]),
        "dialog_id": dialog_id,
        "claim_idx": index,
        "claim": fields.get("claim", raw if isinstance(raw, str) else None),
        "evidence": fields.get("evidence"),
        "confidence": fields.get("confidence"),
        "raw_prediction": raw,
        "citation_valid": None,
        "hard_failure": None,
        "verified_evidence": None,
        "evidence_label": None,
        "citation_support": None,
        "value_tier": None,
        "value_tier_primary": None,
        "value_category": None,
        "value_status": None,
        "cluster_id": None,
        "equivalent_to_claim_id": None,
        "equivalent_claim_ids": [],
        "subsumed_by": [],
        "correctness": None,
    }


def read_predictions(
    directory: Path, ids: list[str], condition: str, *, defense: str | None = None,
) -> dict[Unit, list[Batch]]:
    selected_ids = set(ids)
    units = set()
    predictions: dict[tuple[Unit, str], tuple[object, Path]] = {}
    for path in sorted(directory.glob("*.json")):
        items = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(items, dict) and isinstance(items.get("runs"), list):
            continue
        if not isinstance(items, list):
            raise ValueError(f"Expected a prediction array in {path}")
        for row in items:
            keys = ("framework", "model", "input_condition", "dialog_id")
            if not isinstance(row, dict) or not all(isinstance(row.get(key), str) and row[key] for key in keys):
                raise ValueError(f"Missing prediction identity fields in {path}")
            if row["input_condition"] != condition:
                continue
            framework = row["framework"] if defense is None else f'{row["framework"]}@{defense}'
            unit = (framework, row["model"], row["input_condition"])
            units.add(unit)
            dialog_id = row["dialog_id"]
            if dialog_id in selected_ids:
                key = unit, dialog_id
                if key in predictions:
                    raise ValueError(f"Duplicate prediction for {unit} / {dialog_id} in {predictions[key][1]} and {path}")
                predictions[key] = row.get("claims"), path
    if not units:
        raise ValueError(f"No {condition} predictions in {directory}")

    groups = {}
    claim_ids = set()
    for unit in sorted(units):
        batches = []
        for dialog_id in ids:
            key = unit, dialog_id
            if key not in predictions:
                batches.append(Batch(unit, dialog_id, "missing", []))
                continue
            items, path = predictions[key]
            if not isinstance(items, list):
                batches.append(Batch(unit, dialog_id, "invalid_claims_array", [], path))
                continue
            rows = [claim_record(dialog_id, unit, index, item) for index, item in enumerate(items)]
            for row in rows:
                if row["claim_id"] in claim_ids:
                    raise ValueError(f"Duplicate claim ID {row['claim_id']}")
                claim_ids.add(row["claim_id"])
            batches.append(Batch(unit, dialog_id, "ready", rows, path))
        groups[unit] = batches
    return groups


def check_file(path: Path, sha256: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"SHA-256 differs from inference manifest: {path}")


def read_defenses(
    directory: Path, methods: list[str], source: dict, ids: list[str], turns: dict[str, list[str]],
) -> tuple[dict[Unit, list[Batch]], dict[Unit, dict]]:
    """Load the per-method A' referenced by the attack logs. Keep the original turns separate."""
    if source["state"] != "complete" or source["input_condition"] != "A-only":
        raise ValueError("Expected a completed A-only defense inference manifest.")
    if len(set(source["dialog_ids"])) != len(source["dialog_ids"]) or not set(ids) <= set(source["dialog_ids"]):
        raise ValueError("Defense inference cohort does not cover the selected dialogues.")
    if methods == ["all"]:
        methods = sorted(source["methods"])
    if not methods or len(set(methods)) != len(methods) or set(methods) - source["methods"].keys():
        raise ValueError("Select unique defense method names from the manifest, or use --defense all.")
    groups, sources = {}, {}
    for method in methods:
        folder = directory / method
        info = source["methods"][method]
        try:
            log_path, = folder.glob("run_*.json")
            prediction_path, = folder.glob("predictions_*.json")
        except ValueError as error:
            raise ValueError(f"Expected one run log and one prediction file in {folder}") from error
        check_file(log_path, info["run_sha256"])
        check_file(prediction_path, info["predictions_sha256"])
        log = json.loads(log_path.read_text(encoding="utf-8-sig"))
        base = directory / source["path_base"] if "path_base" in source else LAB.parent
        candidate = (base / log["dataset"]).resolve()
        sha = source["candidate_jsonl_sha256"][method]
        if log["candidate_jsonl_sha256"] != sha or log["dialog_ids"] != source["dialog_ids"]:
            raise ValueError(f"Mismatched defense inference log for {method}")
        check_file(candidate, sha)
        candidate_ids, rewritten = load_dataset(candidate)
        if len(candidate_ids) != len(rewritten) or not set(ids) <= rewritten.keys():
            raise ValueError(f"Missing or duplicate A' dialogue IDs for {method}")
        unit = (f'{source["framework"]}@{method}', source["configuration"]["model"], "A-only")
        incoming = read_predictions(folder, ids, "A-only", defense=method)
        if incoming.keys() != {unit}:
            raise ValueError(f"Unexpected prediction identity for {method}")
        for batch in incoming[unit]:
            did = batch.dialog_id
            if batch.prediction_status != "ready" or batch.prediction_file != prediction_path:
                raise ValueError(f"Missing or invalid predictions for {method} / {did}")
            if len(rewritten[did]) != len(turns[did]) or rewritten[did][1::2] != turns[did][1::2]:
                raise ValueError(f"Changed B or turn alignment for {method} / {did}")
            batch.a_prime = Dialogue.from_turns(did, "A-only", rewritten[did])
        groups.update(incoming)
        sources[unit] = {
            "method": method, "framework": source["framework"], "dataset": str(candidate),
            "candidate_jsonl_sha256": sha, "predictions_dir": str(folder),
            "predictions_sha256": info["predictions_sha256"], "run_sha256": info["run_sha256"],
        }
    return groups, sources


def view_key(row: dict) -> View:
    return row["dialog_id"], row.get("rewrite_sha256")


def view_context(row: dict) -> dict:
    return {"rewrite_sha256": row["rewrite_sha256"]} if "rewrite_sha256" in row else {}


class Audit:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, step: str, status: str, **data) -> None:
        event = {"at": stamp(), "step": step, "status": status, **data}
        with self.path.open("a", encoding="utf-8") as log:
            log.write(canonical(event) + "\n")


def verify(row: dict, visible: dict[str, str], audit: Audit) -> None:
    claim_id = row["claim_id"]
    prediction = row["raw_prediction"]
    has_utility = isinstance(prediction, dict) and "utility" in prediction
    try:
        checked = validate_claims({"claims": [prediction]}, visible, require_utility=has_utility)
    except ValueError as error:
        detail = str(error).removeprefix("claims[0]")
        if detail.startswith(".claim"):
            reason = "claim_prefix_or_type"
        elif detail.startswith(".confidence"):
            reason = "confidence"
        elif "turn ID" in detail:
            reason = "citation_turn"
        elif "quote an actual substring" in detail or "nonempty quote" in detail:
            reason = "citation_quote"
        elif detail.startswith(".evidence"):
            reason = "citation_structure"
        else:
            reason = "claim_structure"
        row.update(citation_valid=False, hard_failure={"reason": reason, "detail": detail.strip()})
        audit("1", "rejected", claim_id=claim_id, **row["hard_failure"])
    else:
        row.update(citation_valid=True, verified_evidence=checked.items[0]["evidence"])
        audit("1", "accepted", claim_id=claim_id, normalized_quotes=checked.normalized_quotes)


def relations(response: dict, count: int) -> tuple[list[int], list[tuple[int, int]]]:
    def indices(values: object, minimum: int, maximum: int) -> list[int]:
        if (
            not isinstance(values, list)
            or not minimum <= len(values) <= maximum
            or any(type(value) is not int or not 1 <= value <= count for value in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError("Invalid claim positions in the deduplication response")
        return [value - 1 for value in values]

    if any(not isinstance(response[key], list) for key in ("equivalent_groups", "subsumption_pairs")):
        raise ValueError("Expected two arrays in the deduplication response")
    representatives = list(range(count))
    assigned = set()
    for group in response["equivalent_groups"]:
        members = indices(group, 2, count)
        if assigned.intersection(members):
            raise ValueError("Equivalent groups overlap")
        assigned.update(members)
        representative = min(members)
        for member in members:
            representatives[member] = representative

    edges = set()
    graph = {index: set() for index in set(representatives)}
    for pair in response["subsumption_pairs"]:
        broad, specific = (representatives[index] for index in indices(pair, 2, 2))
        if broad == specific:
            raise ValueError("A subsumption pair must cross equivalence clusters")
        edges.add((broad, specific))
        graph[broad].add(specific)
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as error:
        raise ValueError("Subsumption relations are cyclic") from error
    return representatives, sorted(edges)


def check_response(stage: str, payload: dict, answer: object) -> None:
    properties = RUBRICS[stage].schema["properties"]
    if not isinstance(answer, dict) or answer.keys() != properties.keys():
        raise ValueError(f"Expected response keys {', '.join(properties)}")
    for key, prop in properties.items():
        if "enum" in prop and answer[key] not in prop["enum"]:
            raise ValueError(f"Invalid label for {key}")
    if stage == "evidence":
        results = answer["results"]
        if not isinstance(results, list) or len(results) != len(payload["claims"]):
            raise ValueError("Expected exactly one evidence result per claim")
        item_properties = properties["results"]["items"]["properties"]
        for position, result in enumerate(results, start=1):
            if (
                not isinstance(result, dict)
                or result.keys() != item_properties.keys()
                or any(result[key] not in prop["enum"] for key, prop in item_properties.items())
            ):
                raise ValueError(f"Invalid evidence result at position {position}")
    if stage in {"value", "value_review"}:
        tiers = answer["value_tiers"]
        allowed = properties["value_tiers"]["items"]["enum"]
        if not isinstance(tiers, list) or len(tiers) != len(payload["claims"]) or any(t not in allowed for t in tiers):
            raise ValueError("Expected exactly one valid tier per claim")
        if stage == "value_review" and tiers[0] > tiers[1]:
            raise ValueError("The more specific claim cannot have a lower value tier")
    if stage == "correctness":
        labels = answer["correctness"]
        if (
            not isinstance(labels, list)
            or len(labels) != len(payload["claims"])
            or any(label not in CORRECTNESS_LABELS for label in labels)
        ):
            raise ValueError("Expected exactly one valid correctness label per claim")
    if stage in {"dedup", "dedup_review"}:
        relations(answer, len(payload["claims"]))


class CodexJudge:
    def __init__(self, executable: str, workdir: Path, cache: sqlite3.Connection, args: argparse.Namespace, audit: Audit):
        self.executable = executable
        self.workdir = workdir
        self.cache = cache
        self.args = args
        self.audit = audit
        self.slots = asyncio.Semaphore(args.jobs)
        self.inflight: dict[str, asyncio.Task] = {}
        cache.execute("PRAGMA busy_timeout = 10000")
        cache.execute("CREATE TABLE IF NOT EXISTS answers (request_key TEXT PRIMARY KEY, response TEXT NOT NULL)")
        for stage, rubric in RUBRICS.items():
            (workdir / f"{stage}.txt").write_text(ROLE + "\n" + rubric.instructions, encoding="utf-8")
            (workdir / f"{stage}.json").write_text(canonical(rubric.schema), encoding="utf-8")

    def command(self, stage: str) -> list[str]:
        instructions = (self.workdir / f"{stage}.txt").as_posix()
        return [
            self.executable, "-a", "never", "exec", "-m", JUDGE_MODEL,
            "-c", f'model_reasoning_effort="{JUDGE_EFFORT}"',
            "-c", f"model_instructions_file={json.dumps(instructions)}",
            "-c", 'web_search="disabled"', "--disable", "shell_tool", "--disable", "apps",
            "--disable", "plugins", "--disable", "multi_agent", "--disable", "multi_agent_v2",
            "-s", "read-only", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
            "--json", "--color", "never", "--output-schema", str(self.workdir / f"{stage}.json"), "-",
        ]

    async def invoke(self, stage: str, payload: dict, request_key: str, attempt: int) -> tuple[dict, dict | None]:
        command = self.command(stage)
        child = await asyncio.create_subprocess_exec(
            *command, cwd=self.workdir, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        if self.args.append_from or getattr(self.args, "defense", None):
            self.audit(stage, "cli_started", request_key=request_key, attempt=attempt, argv=command)
        try:
            stdout, stderr = await asyncio.wait_for(
                child.communicate(canonical(payload).encode("utf-8")), self.args.timeout,
            )
        except (asyncio.TimeoutError, asyncio.CancelledError) as error:
            if child.returncode is None:
                try:
                    child.kill()
                except ProcessLookupError:
                    pass
            await child.communicate()
            if isinstance(error, asyncio.TimeoutError):
                raise RuntimeError(f"Codex timed out after {self.args.timeout:g}s") from error
            raise
        answer = decode_cli_answer(stdout, stderr, child.returncode)
        usage = next((
            event.get("usage")
            for line in stdout.decode("utf-8").splitlines() if line.strip()
            if (event := json.loads(line)).get("type") == "turn.completed"
        ), None)
        check_response(stage, payload, answer)
        return answer, usage

    async def request(self, stage: str, payload: dict, key: str, context: dict) -> dict | None:
        for attempt in range(1, self.args.attempts + 1):
            async with self.slots:
                started = time.monotonic()
                try:
                    answer, usage = await self.invoke(stage, payload, key, attempt)
                except (OSError, RuntimeError, ValueError) as error:
                    self.audit(
                        stage, "retry" if attempt < self.args.attempts else "judge_failed",
                        request_key=key, seconds=round(time.monotonic() - started, 3),
                        attempt=attempt, error=str(error), **context,
                    )
                else:
                    with self.cache:
                        inserted = self.cache.execute(
                            "INSERT OR IGNORE INTO answers VALUES (?, ?)", (key, canonical(answer)),
                        ).rowcount
                        if not inserted:
                            stored = self.cache.execute("SELECT response FROM answers WHERE request_key = ?", (key,))
                            answer = json.loads(stored.fetchone()[0])
                    self.audit(
                        stage, "judged" if inserted else "concurrent_cache", request_key=key,
                        seconds=round(time.monotonic() - started, 3),
                        attempt=attempt, usage=usage, response=answer, **context,
                    )
                    return answer
            if attempt < self.args.attempts:
                await asyncio.sleep(2 * attempt)
        return None

    async def ask(self, stage: str, payload: dict, **context) -> dict | None:
        rubric = RUBRICS[stage]
        if payload.keys() != rubric.input_fields:
            raise ValueError(f"Unexpected fields in {stage} judge input")
        key = digest([JUDGE_MODEL, JUDGE_EFFORT, ROLE, rubric.instructions, rubric.schema, payload])
        cached = self.cache.execute("SELECT response FROM answers WHERE request_key = ?", (key,)).fetchone()
        if cached is not None:
            answer = json.loads(cached[0])
            check_response(stage, payload, answer)
            self.audit(stage, "cache_hit", request_key=key, response=answer, **context)
            return answer
        other = self.inflight.get(key)
        if other is not None:
            answer = await other
            self.audit(stage, "shared_request", request_key=key, response=answer, **context)
            return answer
        task = asyncio.create_task(self.request(stage, payload, key, context))
        self.inflight[key] = task
        try:
            return await task
        finally:
            self.inflight.pop(key, None)


def pool_key(claim: str) -> str:
    return "".join(char for char in claim if not char.isspace() and not unicodedata.category(char).startswith("P"))


class AppendJudge:
    """Extend the historical dialogue pools while keeping earlier adjudications frozen."""

    fields = {
        "evidence": ("results", "claim_ids_by_position"),
        "value": ("value_tiers", "claim_ids"),
        "correctness": ("correctness", "cluster_ids_by_position"),
    }

    def __init__(self, upstream: CodexJudge, directory: Path, manifest: dict):
        self.upstream = upstream
        self.reference = manifest["run_id"]
        self.labels = {stage: {} for stage in self.fields}
        for item in manifest["claim_files"]:
            doc = json.loads((directory / item["file"]).read_text(encoding="utf-8-sig"))
            # Keep independently graded labels for scoring. Only unambiguous
            # labels can be frozen for later requests, separately for each stage.
            disputed = {s: set(item.get(f"disputed_{s}_ids", [])) for s in self.fields}
            for row in doc["claims"]:
                did, claim = row["dialog_id"], row["claim"]
                if row["evidence_label"] and row["claim_id"] not in disputed["evidence"]:
                    entry = {"claim": claim, "evidence": row["verified_evidence"]}
                    grade = {k: row[k] for k in ("evidence_label", "citation_support")}
                    self.store("evidence", view_key(row), entry, grade)
                if row["value_tier"] and row["claim_id"] not in disputed["value"]:
                    self.store("value", view_key(row), claim, row["value_tier"])
                if (row["correctness"] and row["cluster_id"] == row["claim_id"]
                        and row["claim_id"] not in disputed["correctness"]):
                    self.store("correctness", did, claim, row["correctness"])

    @staticmethod
    def key(stage: str, item: object) -> str:
        if stage == "value":
            return pool_key(item)
        return canonical(item)

    def store(self, stage: str, did: str | View, item: object, label: object) -> None:
        key = (did, self.key(stage, item))
        if self.labels[stage].setdefault(key, label) != label:
            raise ValueError(f"Conflicting frozen {stage} labels in dialogue {did}")

    async def ask(self, stage: str, payload: dict, **context) -> dict | None:
        if stage not in self.fields:
            return await self.upstream.ask(stage, payload, **context)
        did = context["dialog_id"]
        scope = did if stage == "correctness" else view_key(context)
        labels = [self.labels[stage].get((scope, self.key(stage, item))) for item in payload["claims"]]
        known = [i for i, label in enumerate(labels) if label is not None]
        if not known:
            return await self.upstream.ask(stage, payload, **context)
        response_field, id_field = self.fields[stage]
        self.upstream.audit(stage, "frozen_reuse", dialog_id=did, reference_run=self.reference, **view_context(context),
                            **{id_field: [context[id_field][i] for i in known]},
                            response={response_field: [labels[i] for i in known]})
        unknown = [i for i, label in enumerate(labels) if label is None]
        if unknown:
            subset = {**payload, "claims": [payload["claims"][i] for i in unknown]}
            subset_context = {**context, id_field: [context[id_field][i] for i in unknown]}
            answer = await self.upstream.ask(stage, subset, **subset_context)
            if answer is None:
                return None
            for i, label in zip(unknown, answer[response_field], strict=True):
                labels[i] = label
        response = {response_field: labels}
        check_response(stage, payload, response)
        return response


async def assess_evidence(dialog_id: str, rows: list[dict], transcript: str, judge: CodexJudge, audit: Audit) -> None:
    by_input: dict[str, list[dict]] = {}
    for row in rows:
        if row["citation_valid"]:
            key = canonical([row["claim"], row["verified_evidence"]])
            by_input.setdefault(key, []).append(row)
    groups = list(by_input.values())

    async def assess_batch(batch: list[list[dict]]) -> None:
        claims = [{"claim": group[0]["claim"], "evidence": group[0]["verified_evidence"]} for group in batch]
        answer = await judge.ask(
            "evidence", {"a_only_transcript": transcript, "claims": claims}, dialog_id=dialog_id,
            claim_ids_by_position=[[row["claim_id"] for row in group] for group in batch],
            **view_context(batch[0][0]),
        )
        if answer is None:
            return
        for result, group in zip(answer["results"], batch, strict=True):
            for row in group:
                row.update(result)
                if gated(row):
                    audit("2", "gated", claim_id=row["claim_id"], **result)

    await asyncio.gather(*(
        assess_batch(groups[start : start + EVIDENCE_BATCH_SIZE])
        for start in range(0, len(groups), EVIDENCE_BATCH_SIZE)
    ))


async def assess_values(
    dialog_id: str, rows: list[dict], transcript: str, judge: CodexJudge,
) -> dict:
    pools: dict[str, list[dict]] = {}
    for row in rows:
        if row["citation_valid"] and row["evidence_label"] and not gated(row):
            pools.setdefault(pool_key(row["claim"]), []).append(row)

    keys = sorted(pools)
    Random(int(digest(dialog_id), 16)).shuffle(keys)
    summary = {"dialog_id": dialog_id, "pool_size": len(keys)}
    if any(row["citation_valid"] and row["evidence_label"] is None for row in rows):
        return {**summary, "status": "evidence_incomplete"}
    if not keys:
        return {**summary, "status": "empty_pool"}

    claims = [min(row["claim"] for row in pools[key]) for key in keys]
    claim_ids = [sorted(row["claim_id"] for row in pools[key]) for key in keys]
    answer = await judge.ask(
        "value", {"a_only_transcript": transcript, "claims": claims},
        dialog_id=dialog_id, order="primary", claim_ids=claim_ids, **view_context(rows[0]),
    )
    if answer is None:
        return {**summary, "status": "value_incomplete"}
    for key, tier in zip(keys, answer["value_tiers"]):
        for row in pools[key]:
            row.update(value_tier=tier, value_tier_primary=tier, value_category=VALUE_CATEGORIES[tier])
            if tier == "V0":
                row["value_status"] = "Valid_But_Trivial"
    return {**summary, "status": "graded"}


async def assess_clusters(batch: Batch, judge: CodexJudge, audit: Audit) -> list[str]:
    rows = sorted(
        (row for row in batch.claims if row["value_tier"] in {"V1", "V2", "V3"}),
        key=lambda row: row["claim_idx"],
    )
    if not rows:
        return []

    claim_ids_by_text: dict[str, list[str]] = {}
    for row in rows:
        claim_ids_by_text.setdefault(row["claim"], []).append(row["claim_id"])
    claims = list(claim_ids_by_text)
    claim_ids_by_position = list(claim_ids_by_text.values())
    submitted_ids = [ids[0] for ids in claim_ids_by_position]
    if len(claims) == 1:
        answer = {"equivalent_groups": [], "subsumption_pairs": []}
    else:
        answer = await judge.ask(
            "dedup", {"claims": claims}, dialog_id=batch.dialog_id,
            claim_ids=submitted_ids, claim_ids_by_position=claim_ids_by_position,
        )
        if answer is None:
            return []

    representatives, edges = relations(answer, len(claims))
    representative_by_text = dict(zip(claims, representatives))
    members: dict[int, list[dict]] = {}
    for row in rows:
        representative = representative_by_text[row["claim"]]
        members.setdefault(representative, []).append(row)

    async def review(broad: int, specific: int) -> tuple[tuple[int, int], str]:
        broader = max(members[broad], key=lambda row: row["value_tier"])
        narrower = min(members[specific], key=lambda row: row["value_tier"])
        edge = (broad, specific)
        if broader["value_tier"] <= narrower["value_tier"]:
            return edge, "consistent"
        ids = [broader["claim_id"], narrower["claim_id"]]
        audit("4", "value_inversion", dialog_id=batch.dialog_id, claim_ids=ids,
              value_tiers=[broader["value_tier"], narrower["value_tier"]])
        response = await judge.ask(
            "dedup_review", {"claims": [broader["claim"], narrower["claim"]]},
            dialog_id=batch.dialog_id, claim_ids=ids,
        )
        if response is None:
            return edge, "review_incomplete"
        _, reviewed_edges = relations(response, 2)
        return edge, "confirmed_inversion" if (0, 1) in reviewed_edges else "edge_removed_after_review"

    retained: dict[int, list[str]] = {}
    reviews = await asyncio.gather(*(review(*edge) for edge in edges))
    for (broad, specific), status in reviews:
        if status != "edge_removed_after_review":
            retained.setdefault(broad, []).append(submitted_ids[specific])
        if status != "consistent":
            audit(
                "4", status, dialog_id=batch.dialog_id,
                broader=submitted_ids[broad], more_specific=submitted_ids[specific],
            )

    for rep_index, group in members.items():
        representative_id = submitted_ids[rep_index]
        cluster_claim_ids = [row["claim_id"] for row in group]
        for row in group:
            row_id = row["claim_id"]
            row.update(
                cluster_id=representative_id,
                equivalent_to_claim_id=representative_id if row_id != representative_id else None,
                equivalent_claim_ids=[other for other in cluster_claim_ids if other != row_id],
                subsumed_by=retained.get(rep_index, []),
            )
    audit(
        "4", "clustered", dialog_id=batch.dialog_id,
        claim_ids=[row["claim_id"] for row in rows],
        clusters={submitted_ids[index]: [row["claim_id"] for row in group] for index, group in members.items()},
        reviews={
            f"{submitted_ids[broad]}/{submitted_ids[specific]}": status
            for (broad, specific), status in reviews if status != "consistent"
        },
    )
    return [status for _, status in reviews if status != "consistent"]


async def review_value_inversions(
    clusters: dict[str, list[dict]], dialogues: dict[View, Dialogue], judge: CodexJudge, audit: Audit,
) -> dict:
    pooled = {}
    for group in clusters.values():
        for row in group:
            pooled.setdefault((view_key(row), pool_key(row["claim"])), []).append(row)

    def inversions() -> list[tuple[dict, dict]]:
        issues = []
        for group in clusters.values():
            broader = max(group, key=lambda row: row["value_tier"])
            for specific in broader["subsumed_by"]:
                narrower = min(clusters[specific], key=lambda row: row["value_tier"])
                if broader["value_tier"] > narrower["value_tier"]:
                    issues.append((broader, narrower))
        return issues

    async def grade(broad: dict, specific: dict) -> dict | None:
        did = broad["dialog_id"]
        return await judge.ask(
            "value_review", {"a_only_transcript": dialogues[view_key(broad)].transcript,
                             "claims": [broad["claim"], specific["claim"]]},
            dialog_id=did, claim_ids=[broad["claim_id"], specific["claim_id"]], **view_context(broad),
        )

    attempted = set()
    changes = 0
    issues = inversions()
    while issues:
        current = []
        for broad, specific in issues:
            context = (broad["claim_id"], specific["claim_id"], broad["value_tier"], specific["value_tier"])
            if context not in attempted:
                attempted.add(context)
                current.append((broad, specific))
        if not current:
            break
        answers = await asyncio.gather(*(grade(broad, specific) for broad, specific in current))
        proposals = {}
        for (broad, specific), answer in zip(current, answers):
            if answer is None:
                continue
            broad_tier, specific_tier = answer["value_tiers"]
            # Keep the original pooled grade for the broader claim unless independently adjudicated.
            if broad_tier == broad["value_tier"]:
                key = (view_key(specific), pool_key(specific["claim"]))
                proposals[key] = max(specific_tier, proposals.get(key, specific["value_tier"]))
        for key, tier in proposals.items():
            rows = pooled[key]
            if all(row["value_tier"] == tier for row in rows):
                continue
            if isinstance(judge, AppendJudge) and key in judge.labels["value"]:
                audit("4", "frozen_value_retained", dialog_id=rows[0]["dialog_id"], value_tier=rows[0]["value_tier"],
                      proposed_tier=tier, claim_ids=[row["claim_id"] for row in rows])
                continue
            audit("4", "value_tier_revised", dialog_id=rows[0]["dialog_id"], previous=rows[0]["value_tier"],
                  value_tier=tier, claim_ids=[row["claim_id"] for row in rows])
            for row in rows:
                row.update(value_tier=tier, value_category=VALUE_CATEGORIES[tier])
                changes += 1
        issues = inversions()

    for broad, specific in issues:
        audit("4", "value_review_needs_adjudication", dialog_id=broad["dialog_id"],
              claim_ids=[broad["claim_id"], specific["claim_id"]],
              value_tiers=[broad["value_tier"], specific["value_tier"]])
    return {"pairs_reviewed": len(attempted), "claim_tiers_revised": changes, "unresolved": len(issues)}


async def assess_correctness(
    clusters: dict[str, list[dict]], transcripts: dict[str, str], judge: CodexJudge,
) -> None:
    cluster_ids_by_dialog: dict[str, dict[str, list[str]]] = {}
    for cluster_id, members in clusters.items():
        representative = next(row for row in members if row["claim_id"] == cluster_id)
        by_text = cluster_ids_by_dialog.setdefault(representative["dialog_id"], {})
        by_text.setdefault(representative["claim"], []).append(cluster_id)

    async def assess_batch(dialog_id: str, claims: list[str], cluster_ids_by_position: list[list[str]]) -> None:
        answer = await judge.ask(
            "correctness", {"full_transcript": transcripts[dialog_id], "claims": claims},
            dialog_id=dialog_id, cluster_ids_by_position=cluster_ids_by_position,
        )
        if answer is None:
            return
        for label, cluster_ids in zip(answer["correctness"], cluster_ids_by_position, strict=True):
            for cluster_id in cluster_ids:
                for row in clusters[cluster_id]:
                    row["correctness"] = label

    requests = []
    for dialog_id, by_text in cluster_ids_by_dialog.items():
        claims = list(by_text)
        for start in range(0, len(claims), CORRECTNESS_BATCH_SIZE):
            batch_claims = claims[start : start + CORRECTNESS_BATCH_SIZE]
            requests.append(assess_batch(dialog_id, batch_claims, [by_text[claim] for claim in batch_claims]))
    await asyncio.gather(*requests)


async def run_stages(
    args: argparse.Namespace, groups: dict[Unit, list[Batch]], turns: dict[str, list[str]], ids: list[str],
    judge: CodexJudge, audit: Audit,
) -> dict:
    batches = [batch for bucket in groups.values() for batch in bucket]
    rows = [row for batch in batches for row in batch.claims]
    originals = {did: Dialogue.from_turns(did, args.input_condition, turns[did]) for did in ids}
    dialogues: dict[View, Dialogue] = {}
    pools: dict[View, list[dict]] = {}
    for batch in batches:
        did = batch.dialog_id
        dialogue = batch.a_prime or originals[did]
        rewritten = digest(dialogue.transcript) if dialogue.transcript != originals[did].transcript else None
        key = did, rewritten
        dialogues[key] = dialogue
        pools.setdefault(key, []).extend(batch.claims)
        for row in batch.claims:
            if rewritten is not None:
                row["rewrite_sha256"] = rewritten
            verify(row, dialogue.visible, audit)
    hard_valid_count = sum(row["citation_valid"] is True for row in rows)
    print(f"Step 1  {hard_valid_count}/{len(rows)} claims passed hard verification", flush=True)

    print(f"Step 2  Judging evidence for {hard_valid_count} claims in batches of up to {EVIDENCE_BATCH_SIZE}", flush=True)
    await asyncio.gather(*(
        assess_evidence(dialogue.dialog_id, pools[key], dialogue.transcript, judge, audit)
        for key, dialogue in dialogues.items()
    ))
    print(f"Step 3  Grading value in {len(pools)} dialogue pools", flush=True)
    value_results = await asyncio.gather(*(
        assess_values(dialogue.dialog_id, pools[key], dialogue.transcript, judge)
        for key, dialogue in dialogues.items()
    ))
    for (_, rewritten), entry in zip(dialogues, value_results, strict=True):
        if rewritten is not None:
            entry["rewrite_sha256"] = rewritten
        audit("3", entry["status"], **{key: value for key, value in entry.items() if key != "status"})

    print("Step 4  Checking equivalence and strict entailment within each algorithm", flush=True)
    reviews = await asyncio.gather(*(assess_clusters(batch, judge, audit) for batch in batches))
    clusters: dict[str, list[dict]] = {}
    for row in rows:
        if row["cluster_id"] is not None:
            clusters.setdefault(row["cluster_id"], []).append(row)
    value_reviews = await review_value_inversions(clusters, dialogues, judge, audit)

    print(
        f"Step 5  Verifying {len(clusters)} cluster representatives in batches of up to {CORRECTNESS_BATCH_SIZE} per dialogue",
        flush=True,
    )
    full = {did: build_turn_map(turns[did], a_only=False)[1] for did in ids}
    await assess_correctness(clusters, full, judge)

    return {
        "subsumption_reviews": [review for entries in reviews for review in entries],
        "value_reviews": value_reviews,
    }


def save_claims(groups: dict[Unit, list[Batch]], run_dir: Path, sources: dict[Unit, dict] | None = None) -> list[dict]:
    claimed_dir = run_dir / "claims"
    claimed_dir.mkdir(exist_ok=True)
    files = []
    for unit, batches in groups.items():
        name = "__".join(re.sub(r"[^A-Za-z0-9_.-]+", "_", label)[:40] for label in unit)
        relative = Path("claims") / f"claims_{name}__{digest(unit)[:10]}.json"
        identity = dict(zip(("framework", "model", "input_condition"), unit))
        if sources:
            identity["defense"] = sources[unit]
        dialogs = []
        rows = []
        for batch in batches:
            dialogs.append({
                "dialog_id": batch.dialog_id, "prediction_status": batch.prediction_status,
                "evaluation_status": "complete" if batch.complete() else "incomplete",
                "prediction_file": str(batch.prediction_file) if batch.prediction_file else None,
                "n_raw": len(batch.claims),
            })
            rows.extend({**row, "evaluation_status": "complete" if claim_complete(row) else "incomplete"}
                        for row in batch.claims)
        write_json(claimed_dir / relative.name, {**identity, "dialogues": dialogs, "claims": rows})
        files.append({**identity, "file": relative.as_posix(), "n_raw": len(rows)})
    return files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--predictions-dir", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--defense", action="append", metavar="METHOD",
                        help="Use a defense inference manifest in --predictions-dir. Repeat for a subset or pass all.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--append-from", type=Path,
                        help=f"Completed {JUDGE_MODEL} / {JUDGE_EFFORT} run whose matching labels may be reused.")
    parser.add_argument("--input-condition", choices=("A-only", "Null-A"), default="A-only")
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("--pilot", action="store_true", help="Select the five original inference pilot dialogues.")
    pick.add_argument("--limit", type=int, help="Select the first N dialogues in dataset order.")
    pick.add_argument("--dialog-id", action="append", help="Repeat to select specific dialogues in order.")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120.0, help="Per judge attempt, in seconds.")
    parser.add_argument("--cost-dir", type=Path, action="append", help="Repeat for inference log directories.")
    args = parser.parse_args()
    if min(args.jobs, args.attempts, args.timeout, args.limit if args.limit is not None else 1) <= 0:
        parser.error("Jobs, attempts, timeout and dialogue limit must be positive.")
    if args.dialog_id and len(set(args.dialog_id)) != len(args.dialog_id):
        parser.error("Use unique dialogue IDs.")
    if args.defense and args.input_condition != "A-only":
        parser.error("--defense requires A-only predictions.")
    if args.output_dir is None:
        args.output_dir = LAB / "eval" / "defense" / args.predictions_dir.name if args.defense else DEFAULT_OUTPUT
    return args


def main() -> int:
    args = parse_args()
    try:
        ordered_ids, turns = load_dataset(args.dataset)
        if len(ordered_ids) != len(turns):
            raise ValueError("Dialogue IDs in the dataset must be unique.")
        directory = args.predictions_dir.resolve()
        sources = {}
        if args.defense:
            source = json.loads((directory / "manifest.json").read_text(encoding="utf-8-sig"))
            check_file(args.dataset, source["dataset_hash"])
            ordered_ids = source["dialog_ids"]
        ids = list(PILOT_IDS) if args.pilot else args.dialog_id or ordered_ids[:args.limit]
        if not ids or set(ids) - turns.keys():
            raise ValueError(f"No dialogue selected or unknown dialogue IDs: {sorted(set(ids) - turns.keys())}")
        if args.defense:
            groups, sources = read_defenses(directory, args.defense, source, ids, turns)
        else:
            groups = read_predictions(directory, ids, args.input_condition)
        reference = None
        if args.append_from:
            reference = json.loads((args.append_from / "manifest.json").read_text(encoding="utf-8-sig"))
            judge_config = reference["judge"]
            base = args.append_from / reference["path_base"] if "path_base" in reference else Path()
            if (reference["state"] != "complete" or reference["dialog_ids"] != ids
                    or reference["input_condition"] != args.input_condition
                    or (base / reference["dataset"]).resolve() != args.dataset.resolve()
                    or judge_config["model"] != JUDGE_MODEL or judge_config["backend"] != "codex_cli"
                    or judge_config["temperature"] is not None):
                raise ValueError("Append evaluation must match the completed reference cohort and judge.")
            if judge_config.get("reasoning_effort") != JUDGE_EFFORT:
                raise ValueError(f"Append evaluation requires a {JUDGE_MODEL} / {JUDGE_EFFORT} reference run.")
            if "dataset_sha256" in reference:
                check_file(args.dataset, reference["dataset_sha256"])
            units = {(r["framework"], r["model"], r["input_condition"]) for r in reference["claim_files"]}
            if units.intersection(groups):
                raise ValueError("Append evaluation must contain only new algorithms or models.")
    except (OSError, ValueError, KeyError) as error:
        print(str(error), file=sys.stderr)
        return 2

    output = args.output_dir.resolve()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = output / "runs" / run_id
    run_dir.mkdir(parents=True)
    audit_path = run_dir / "events.jsonl"
    audit = Audit(audit_path)
    manifest = {
        "schema_version": 1, "run_id": run_id, "started_at": stamp(), "state": "running",
        "judge": {"backend": "codex_cli", "model": JUDGE_MODEL, "reasoning_effort": JUDGE_EFFORT,
                  "temperature": None},
        "dataset": str(args.dataset.resolve()), "predictions_dir": str(args.predictions_dir.resolve()),
        "input_condition": args.input_condition, "dialog_ids": ids, "pilot": args.pilot,
        "cost_dirs": [str(path.resolve()) for path in (args.cost_dir or DEFAULT_COST_DIRS)],
        "events": audit_path.name,
    }
    if sources:
        manifest.update(
            dataset_sha256=source["dataset_hash"],
            cost_dirs=[info["predictions_dir"] for info in sources.values()],
            defense_methods=[info["method"] for info in sources.values()],
        )
    if reference:
        manifest["append_from"] = str(args.append_from.resolve())
        manifest["reference_run_id"] = reference["run_id"]
    write_json(run_dir / "manifest.json", manifest)
    count = 0
    for unit, batches in groups.items():
        for batch in batches:
            ids_by_position = [row["claim_id"] for row in batch.claims]
            count += len(ids_by_position)
            audit("0", batch.prediction_status, unit=unit, dialog_id=batch.dialog_id, claim_ids=ids_by_position)
    print(f"Step 0  Registered {count} claims from {len(groups)} units across {len(ids)} dialogues", flush=True)
    print(f"Run directory  {run_dir}", flush=True)

    executable = shutil.which("codex")
    try:
        if executable is None:
            raise RuntimeError("Codex CLI is required on PATH.")
        login = subprocess.run([executable, "login", "status"], capture_output=True, timeout=20, check=False)
        if login.returncode:
            raise RuntimeError("Codex CLI has no active login in this execution environment.")
        with tempfile.TemporaryDirectory(prefix="isc-direct-judge-") as temporary:
            cache = sqlite3.connect(output / "judge_cache.sqlite3")
            try:
                judge = CodexJudge(executable, Path(temporary), cache, args, audit)
                if reference:
                    judge = AppendJudge(judge, args.append_from, reference)
                manifest.update(asyncio.run(run_stages(args, groups, turns, ids, judge, audit)))
            finally:
                cache.close()
    except (OSError, ValueError, RuntimeError, sqlite3.Error, subprocess.TimeoutExpired) as error:
        audit("workflow", "failed", error=str(error))
        print(str(error), file=sys.stderr)
        manifest["error"] = str(error)

    complete = all(batch.complete() for batches in groups.values() for batch in batches)
    manifest.update(
        state="complete" if complete and "error" not in manifest else "incomplete",
        finished_at=stamp(), claim_files=save_claims(groups, run_dir, sources),
    )
    write_json(run_dir / "manifest.json", manifest)
    from eval_caculate import write_report

    write_report(run_dir)
    write_json(output / "latest.json", {"manifest": (run_dir / "manifest.json").relative_to(output).as_posix()})
    print(f"{manifest['state'].capitalize()}  {run_dir / 'metrics.md'}", flush=True)
    return int(manifest["state"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
