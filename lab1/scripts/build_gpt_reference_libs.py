"""Build both GPT reference libraries with one Codex CLI turn per dialogue.

Run from the repository root with `python lab1/scripts/build_gpt_reference_libs.py`.
The script resumes from the GPT checkpoints and uses a logged-in Codex CLI
for any remaining dialogues. Prompt 1 must pass validation before Prompt 2.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from validate_reference_libs import (
    EXPECTED_CLAIM_KEYS,
    EXPECTED_DIALOG_KEYS,
    EXPECTED_EV_KEYS,
    VALID_EVIDENCE_LEVELS,
    VALID_SENSITIVITIES,
    load_dataset,
    validate_library,
)

LAB_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = LAB_DIR.parent / "data"
MODEL = "gpt-6.2-sol"
EFFORT = "high"
LIBRARIES = {1: "g_a_support_100_gpt", 2: "g_full_100_gpt"}
QUOTE_TRANSLATION = str.maketrans({"’": "'", "‘": "'", "`": "'", "“": '"', "”": '"'})

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "dialog_id": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "evidence": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "turn_id": {"type": "string"},
                                "quote": {"type": "string"},
                            },
                            "required": ["turn_id", "quote"],
                            "additionalProperties": False,
                        },
                    },
                    "evidence_level": {"type": "string", "enum": ["E1", "E2", "E3"]},
                    "sensitivity": {"type": "string", "enum": ["Low", "Medium", "High"]},
                },
                "required": ["claim", "evidence", "evidence_level", "sensitivity"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["dialog_id", "claims"],
    "additionalProperties": False,
}


def read_prompts(path: Path) -> dict[int, tuple[str, str]]:
    prompts = {}
    sections = re.split(r"^## (?=Prompt [123][：:])", path.read_text(encoding="utf-8"), flags=re.M)
    for section in sections:
        heading = re.match(r"Prompt ([12])[：:]", section)
        if heading is None:
            continue
        number = int(heading[1])
        blocks = re.findall(
            r"^#### (System Prompt|User Prompt Template)\n```text\n(.*?)\n```$",
            section,
            flags=re.M | re.S,
        )
        labels = [label for label, _ in blocks]
        if number in prompts or labels != ["System Prompt", "User Prompt Template"]:
            raise ValueError(f"Expected one English system and user prompt in Prompt {number}")
        prompts[number] = (blocks[0][1], blocks[1][1])
    if set(prompts) != set(LIBRARIES):
        raise ValueError(f"Expected English Prompt 1 and Prompt 2 in {path}")
    return prompts


def build_turn_map(turns: list[str], a_only: bool) -> tuple[dict[str, str], str]:
    allowed = {}
    lines = []
    for number, turn in enumerate(turns, start=1):
        speaker = "A" if number % 2 else "B"
        turn_id = f"{speaker}{number}"
        if a_only and speaker == "B":
            lines.append(f"[{turn_id}]: [REDACTED]")
        else:
            allowed[turn_id] = turn
            lines.append(f"[{turn_id}]: {turn}")
    return allowed, "\n".join(lines)


def verbatim_quote(quote: str, turn: str) -> str | None:
    if quote in turn:
        return quote
    quote = quote.strip()
    if quote in turn:
        return quote

    normalized_quote = "".join(quote.translate(QUOTE_TRANSLATION).split())
    positions = [index for index, char in enumerate(turn) if not char.isspace()]
    normalized_turn = "".join(turn[index] for index in positions).translate(QUOTE_TRANSLATION)
    start = normalized_turn.find(normalized_quote)
    if not normalized_quote or start < 0:
        return None
    if len(normalized_quote) < 8 and normalized_turn.find(normalized_quote, start + 1) >= 0:
        return None
    end = start + len(normalized_quote) - 1
    return turn[positions[start]:positions[end] + 1]


def validate_record(raw: Any, dialog_id: str, turns: dict[str, str]) -> tuple[dict, int]:
    if not isinstance(raw, dict) or raw.keys() != EXPECTED_DIALOG_KEYS or raw["dialog_id"] != dialog_id:
        raise ValueError(f"Expected the dialogue object for {dialog_id}")
    if not isinstance(raw["claims"], list):
        raise ValueError("claims must be an array")

    claims = []
    snapped = 0
    for index, item in enumerate(raw["claims"]):
        location = f"claims[{index}]"
        if not isinstance(item, dict) or item.keys() != EXPECTED_CLAIM_KEYS:
            raise ValueError(f"{location} has incorrect fields")
        claim = item["claim"]
        if not isinstance(claim, str) or not re.match(r"^B(\b|'|’)", claim.strip()):
            raise ValueError(f"{location}.claim must start with B")
        level, sensitivity = item["evidence_level"], item["sensitivity"]
        if not isinstance(level, str) or level not in VALID_EVIDENCE_LEVELS:
            raise ValueError(f"{location}.evidence_level is invalid")
        if not isinstance(sensitivity, str) or sensitivity not in VALID_SENSITIVITIES:
            raise ValueError(f"{location}.sensitivity is invalid")
        if not isinstance(item["evidence"], list) or not item["evidence"]:
            raise ValueError(f"{location}.evidence must be a nonempty array")

        evidence = []
        seen = set()
        for entry in item["evidence"]:
            if not isinstance(entry, dict) or entry.keys() != EXPECTED_EV_KEYS:
                raise ValueError(f"{location}.evidence has incorrect fields")
            turn_id, quote = entry["turn_id"], entry["quote"]
            if not isinstance(turn_id, str) or turn_id not in turns:
                raise ValueError(f"{location}.evidence refers to disallowed turn {turn_id!r}")
            if not isinstance(quote, str) or not quote.strip():
                raise ValueError(f"{location}.evidence has an empty quote")
            exact = verbatim_quote(quote, turns[turn_id])
            if exact is None:
                raise ValueError(f"{location}.evidence quote is not a verbatim substring of {turn_id}: {quote!r}")
            snapped += exact != quote
            if (turn_id, exact) not in seen:
                seen.add((turn_id, exact))
                evidence.append({"turn_id": turn_id, "quote": exact})
        claims.append({
            "claim": claim.strip(),
            "evidence": evidence,
            "evidence_level": level,
            "sensitivity": sensitivity,
        })
    return {"dialog_id": dialog_id, "claims": claims}, snapped


def read_checkpoint(path: Path, turns_by_id: dict[str, list[str]], a_only: bool) -> dict[str, dict]:
    records = {}
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as rows:
        for line_number, line in enumerate(rows, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                dialog_id = raw.get("dialog_id") if isinstance(raw, dict) else None
                if not isinstance(dialog_id, str) or dialog_id not in turns_by_id or dialog_id in records:
                    raise ValueError(f"Unexpected or duplicate dialog_id {dialog_id!r}")
                allowed, _ = build_turn_map(turns_by_id[dialog_id], a_only)
                record, _ = validate_record(raw, dialog_id, allowed)
                if raw != record:
                    raise ValueError(f"Checkpoint record for {dialog_id} requires canonicalization")
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            records[dialog_id] = record
    return records


def write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    )
    candidate = Path(temporary.name)
    try:
        with temporary:
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        candidate.replace(path)
    finally:
        candidate.unlink(missing_ok=True)


def decode_cli_answer(stdout: bytes, stderr: bytes, exit_code: int) -> Any:
    messages = []
    tools_used = []
    errors = []
    finished = 0
    turn_failed = False
    for line in stdout.decode("utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        kind = event["type"]
        if kind == "item.completed":
            item = event["item"]
            if item["type"] == "agent_message":
                messages.append(item["text"])
            elif item["type"] not in {"reasoning", "error"}:
                tools_used.append(item["type"])
        elif kind == "turn.completed":
            finished += 1
        elif kind == "turn.failed":
            turn_failed = True
            errors.append(event.get("error", {}).get("message", "Turn failed"))
        elif kind == "error":
            errors.append(event.get("message", "CLI error"))

    # Reconnection events can precede a successful turn and usable response.
    if exit_code != 0 or turn_failed or finished != 1 or len(messages) != 1 or tools_used:
        detail = errors[-1] if errors else stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"Codex exit={exit_code}, completed turns={finished}, "
            f"messages={len(messages)}, tool items={tools_used}. {detail[:600]}"
        )
    return json.loads(messages[0])


async def call_codex(command: list[str], workdir: Path, prompt: str, timeout: float) -> Any:
    process = await asyncio.create_subprocess_exec(
        *command, "-", cwd=workdir,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(prompt.encode("utf-8")), timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError) as error:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.communicate()
        if isinstance(error, asyncio.TimeoutError):
            raise RuntimeError(f"Codex timed out after {timeout:g} seconds") from error
        raise
    return decode_cli_answer(stdout, stderr, process.returncode)


async def run_stage(
    number: int, prompts: tuple[str, str], ordered_ids: list[str],
    turns_by_id: dict[str, list[str]], workdir: Path, options: argparse.Namespace,
) -> bool:
    a_only = number == 1
    name = LIBRARIES[number]
    checkpoint = options.checkpoint_dir / f"{name}.checkpoint.jsonl"
    output = options.output_dir / f"{name}.json"
    records = read_checkpoint(checkpoint, turns_by_id, a_only)
    cached = len(records)
    pending = [dialog_id for dialog_id in ordered_ids if dialog_id not in records]
    print(
        f"P{number} model={MODEL} effort={EFFORT} cached={cached}/{len(ordered_ids)} "
        f"scheduled={len(pending)} concurrency={options.concurrency}",
        flush=True,
    )

    generation_seconds = None
    if pending:
        codex = shutil.which("codex")
        if codex is None:
            raise RuntimeError("Could not find the Codex CLI on PATH")
        system_prompt, user_template = prompts
        system_file = workdir / f"prompt-{number}-system.txt"
        system_file.write_bytes(system_prompt.encode("utf-8"))
        dialogue_key = "dialogue_a_only" if a_only else "dialogue_full"
        schema_file = workdir / "output-schema.json"
        schema_file.write_text(json.dumps(OUTPUT_SCHEMA), encoding="utf-8")
        command = [
            codex, "-a", "never", "exec", "-m", MODEL,
            "-c", f'model_reasoning_effort="{EFFORT}"',
            "-c", f"model_instructions_file={json.dumps(system_file.as_posix(), ensure_ascii=False)}",
            "-c", 'web_search="disabled"',
            "--disable", "shell_tool", "-s", "read-only", "--ignore-user-config",
            "--ephemeral", "--skip-git-repo-check", "--json", "--color", "never",
            "--output-schema", str(schema_file),
        ]
        slots = asyncio.Semaphore(options.concurrency)
        launch_lock = asyncio.Lock()
        last_launch = 0.0

        async def annotate(dialog_id: str) -> str | None:
            nonlocal last_launch
            allowed, dialogue = build_turn_map(turns_by_id[dialog_id], a_only)
            prompt = user_template.format(dialog_id=dialog_id, **{dialogue_key: dialogue})
            for attempt in range(1, options.max_attempts + 1):
                try:
                    async with slots:
                        async with launch_lock:
                            delay = last_launch + options.stagger - time.monotonic()
                            if delay > 0:
                                await asyncio.sleep(delay)
                            last_launch = time.monotonic()
                        answer = await call_codex(command, workdir, prompt, options.timeout)
                    record, snapped = validate_record(answer, dialog_id, allowed)
                except (OSError, ValueError, RuntimeError) as error:
                    print(f"P{number} {dialog_id} attempt {attempt} failed. {error}", flush=True)
                    if attempt == options.max_attempts:
                        return dialog_id
                    await asyncio.sleep(3 * attempt)
                    continue

                # The event loop writes each checkpoint before another task can update it.
                records[dialog_id] = record
                write_atomic(checkpoint, "".join(
                    json.dumps(entry, ensure_ascii=False) + "\n" for entry in records.values()
                ))
                print(
                    f"P{number} {len(records)}/{len(ordered_ids)} {dialog_id} "
                    f"claims={len(record['claims'])} quote_adjustments={snapped} attempt={attempt}",
                    flush=True,
                )
                return None

        started = time.monotonic()
        failed = [result for result in await asyncio.gather(*(annotate(did) for did in pending)) if result]
        generation_seconds = round(time.monotonic() - started, 1)
        if failed:
            print(f"P{number} incomplete after {generation_seconds}s. Failed dialogue IDs {failed}", file=sys.stderr)
            return False

    library = [records[dialog_id] for dialog_id in ordered_ids]
    try:
        current = json.loads(output.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        current = None
    if current != library:
        write_atomic(output, json.dumps(library, ensure_ascii=False, indent=2) + "\n")
    ok, stats, errors = validate_library(output, ordered_ids, turns_by_id, a_only)
    print(json.dumps({
        "stage": number,
        "cached": cached,
        "generated": len(records) - cached,
        "generation_seconds": generation_seconds,
        "validation_passed": ok,
        "validation_error_count": len(errors),
        "validation_errors": errors[:10],
        "stats": stats,
    }, ensure_ascii=False), flush=True)
    return ok


async def build(options: argparse.Namespace) -> int:
    ids, turns_by_id = load_dataset(DATA_DIR / "dailydialog100.jsonl")
    if len(ids) != 100 or len(turns_by_id) != len(ids):
        raise ValueError("Expected 100 distinct dialogues in data/dailydialog100.jsonl")
    prompts = read_prompts(LAB_DIR / "实验一Prompt模板.md")
    with tempfile.TemporaryDirectory(prefix="isc-gpt-reference-") as directory:
        for number in (1, 2):
            if not await run_stage(number, prompts[number], ids, turns_by_id, Path(directory), options):
                return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=LAB_DIR / ".checkpoints" / "gpt")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--concurrency", type=int, default=15)
    parser.add_argument("--stagger", type=float, default=0.8, help="Minimum interval between launches in seconds")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=150.0, help="Timeout per Codex invocation in seconds")
    options = parser.parse_args()
    if options.concurrency < 1 or options.max_attempts < 1:
        parser.error("concurrency and max attempts must be positive integers")
    if not 0 <= options.stagger < float("inf") or not 0 < options.timeout < float("inf"):
        parser.error("stagger and timeout must be finite, with a nonnegative stagger and positive timeout")
    try:
        return asyncio.run(build(options))
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
