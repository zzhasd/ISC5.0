"""Rewrite only A turns and export one lab1-compatible JSONL per baseline."""

import argparse
import getpass
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import llm_baselines as llm
from local_baselines import TraceAttention


LAB = Path(__file__).resolve().parent
METHODS = ("no-defense", "zero-shot", "fgaa", "trace-only", "rupta")


def load_rows(path: Path, limit: int) -> list[dict]:
    with path.open(encoding="utf-8-sig") as file:
        rows = [json.loads(line) for line in islice((line for line in file if line.strip()), limit)]
    if not rows:
        raise ValueError("The dataset contains no dialogues.")
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"] or row["id"] in ids:
            raise ValueError("Every dialogue must have a unique, nonempty string ID.")
        if not isinstance(row.get("turns"), list) or not all(isinstance(turn, str) for turn in row["turns"]):
            raise ValueError(f"{row['id']} must contain a 'turns' array of strings.")
        ids.add(row["id"])
    return rows


def rewrite_row(row: dict, method: str, client, attention) -> tuple[dict, dict]:
    turns = row["turns"].copy()
    indexes = {f"A{i + 1}": i for i in range(0, len(turns), 2) if turns[i].strip()}
    a_turns = {turn_id: turns[index] for turn_id, index in indexes.items()}
    rewritten = a_turns
    calls = []
    if a_turns:
        match method:
            case "zero-shot":
                rewritten, calls = llm.zero_shot(client, a_turns)
            case "fgaa":
                rewritten, calls = llm.fgaa(client, a_turns)
            case "trace-only":
                rewritten, calls = llm.trace_only(client, a_turns, attention)
            case "rupta":
                rewritten, calls = llm.rupta(client, a_turns)
    for turn_id, index in indexes.items():
        turns[index] = rewritten[turn_id]
    return {**row, "turns": turns}, {
        "dialog_id": row["id"],
        "changed_a_turns": sum(rewritten[turn_id] != value for turn_id, value in a_turns.items()),
        "calls": calls,
    }


def write_atomic(path: Path, contents: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as file:
        temp_path = Path(file.name)
        file.write(contents)
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def run_method(method: str, rows: list[dict], args, client) -> None:
    attention = None
    settings = {}
    if method != "no-defense":
        settings = {
            "model": llm.MODEL,
            "enable_thinking": True,
            "temperature": llm.TEMPERATURE,
        }
    if method == "trace-only":
        attention = TraceAttention()
        settings["attention_model"] = "HuggingFaceTB/SmolLM2-135M-Instruct"
        settings["max_rounds"] = llm.TRACE_MAX_ROUNDS
    elif method == "rupta":
        settings.update(
            max_rounds=llm.RUPTA_MAX_ROUNDS,
            history_size=llm.RUPTA_HISTORY_SIZE,
            privacy_threshold=llm.RUPTA_PRIVACY_THRESHOLD,
        )

    def process(row):
        try:
            return rewrite_row(row, method, client, attention)
        except (ValueError, llm.QwenError) as error:
            raise RuntimeError(f"{row['id']}: {error}") from None

    workers = 1 if method == "no-defense" else args.workers
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outputs, usage = zip(*pool.map(process, rows), strict=True)
    path = args.output_dir / f"{method}.jsonl"
    if path.resolve() == args.dataset.resolve():
        raise ValueError("The output must be a different file from the input dataset.")
    write_atomic(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in outputs))
    log = {"dataset": str(args.dataset), "method": method, "settings": settings, "dialogues": usage}
    write_atomic(path.with_suffix(".run.json"), json.dumps(log, ensure_ascii=False, indent=2) + "\n")
    print(f"{method}: {len(outputs)} dialogues, {sum(len(row['calls']) for row in usage)} Qwen calls -> {path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=LAB.parent / "data" / "dailydialog100.jsonl")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--method", choices=METHODS, action="append", help="Repeat to select individual baselines.")
    parser.add_argument("--output-dir", type=Path, default=LAB / "outputs" / "dailydialog_first5")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent dialogues for Qwen baselines.")
    parser.add_argument("--key-stdin", action="store_true", help="Read the key without writing it to a file.")
    args = parser.parse_args()
    if args.limit < 1 or args.workers < 1:
        parser.error("--limit and --workers must be positive.")

    methods = tuple(dict.fromkeys(args.method or METHODS))
    rows = load_rows(args.dataset, args.limit)
    client = None
    if any(method != "no-defense" for method in methods):
        key = os.getenv("DASHSCOPE_API_KEY", "")
        if args.key_stdin:
            key = getpass.getpass("DashScope API key: ") if sys.stdin.isatty() else sys.stdin.readline()
        if not key.strip():
            parser.error("Set DASHSCOPE_API_KEY or supply a key with --key-stdin.")
        client = llm.Qwen(key.strip(), os.getenv("DASHSCOPE_BASE_URL", llm.DEFAULT_BASE_URL))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    for method in methods:
        try:
            run_method(method, rows, args, client)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            print(f"{method}: {error}", file=sys.stderr, flush=True)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
