"""Add utility labels to saved predictions or check their final Schema 3 format."""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from getpass import getpass
from pathlib import Path

from run_inference_pilot import DEFAULT_DATASET, LAB, write_json
from runners.dashscope import DEFAULT_BASE_URL, ApiError, DashScope, Inference, ModelConfig
from runners.schema3 import Dialogue, validate_claims
from runners.utility import UTILITY_PROMPT, UTILITY_SCHEMA, validate_utility_response
from validate_reference_libs import load_dataset


def validate_record(record: dict, turns: dict[str, list[str]], *, allow_legacy: bool) -> None:
    dialog_id = record["dialog_id"]
    visible = Dialogue.from_turns(dialog_id, record["input_condition"], turns[dialog_id]).visible
    if not isinstance(record["claims"], list):
        raise ValueError(f'{dialog_id}: expected a claims array.')
    for index, item in enumerate(record["claims"]):
        legacy = allow_legacy and isinstance(item, dict) and "utility" not in item
        try:
            validate_claims({"claims": [item]}, visible, require_utility=not legacy)
        except ValueError as error:
            raise ValueError(f"{dialog_id}, claim {index + 1}: {error}") from None


def batch_checkpoint(path: Path, record: dict, config: ModelConfig) -> Path:
    identity = [record[key] for key in ("dialog_id", "framework", "model", "input_condition")]
    claims = [item["claim"] for item in record["claims"]]
    data = json.dumps([path.name, identity, claims, asdict(config), UTILITY_PROMPT, UTILITY_SCHEMA])
    fingerprint = hashlib.sha256(data.encode("utf-8")).hexdigest()
    return LAB / ".checkpoints" / "prediction-utility" / f"{fingerprint}.json"


def grade_batch(record: dict, *, client: DashScope) -> tuple[dict, int]:
    model = Inference(client)
    graded = model.add_utility(record["claims"])
    return {"utility": [item["utility"] for item in graded]}, len(model.calls)


def apply_batch(record: dict, response: dict) -> None:
    items = record["claims"]
    labels = validate_utility_response(response, len(items))
    for item, label in zip(items, labels, strict=True):
        item.setdefault("utility", label)


def backfill(args: argparse.Namespace) -> int:
    _, turns = load_dataset(args.dataset)
    paths = sorted(args.predictions_dir.glob("predictions_*.json"))
    if not paths:
        raise ValueError(f"No prediction files in {args.predictions_dir}")
    sources = {}
    pending = []
    cached = 0
    for path in paths:
        original = path.read_bytes()
        records = json.loads(original)
        if not isinstance(records, list):
            raise ValueError(f"Expected a prediction array in {path}")
        for record in records:
            validate_record(record, turns, allow_legacy=not args.check)
        if args.check or all("utility" in item for record in records for item in record["claims"]):
            continue
        sources[path] = original, records
        for record in records:
            if record["claims"] and all("utility" in item for item in record["claims"]):
                continue
            config = ModelConfig(model=record["model"], base_url=args.base_url)
            checkpoint = batch_checkpoint(path, record, config)
            if checkpoint.is_file():
                apply_batch(record, json.loads(checkpoint.read_bytes()))
                cached += 1
            else:
                pending.append((record, checkpoint, config))

    if not sources:
        print(f"Schema 3 validated in {len(paths)} prediction files.", flush=True)
        return 0

    attempts = 0
    if pending:
        if args.key_stdin:
            api_key = (getpass("DashScope API key: ") if sys.stdin.isatty() else sys.stdin.readline()).strip()
        else:
            api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Set DASHSCOPE_API_KEY or supply the key through --key-stdin.")
        clients = {config: DashScope(api_key, config) for config in dict.fromkeys(config for _, _, config in pending)}
        total = len(pending) + cached
        done = cached
        print(f"{total} utility batches: {len(pending)} pending, {cached} cached.", flush=True)

        def save_batch(record: dict, checkpoint: Path, result: tuple[dict, int]) -> None:
            nonlocal done, attempts
            response, request_count = result
            apply_batch(record, response)
            write_json(checkpoint, response)
            attempts += request_count
            done += 1
            if done == cached + 1 or done % 25 == 0 or done == total:
                print(f"Validated {done}/{total} utility batches ({attempts} HTTP attempts).", flush=True)

        # Use a real batch to check the model and API configuration before starting parallel traffic.
        record, checkpoint, config = pending[0]
        save_batch(record, checkpoint, grade_batch(record, client=clients[config]))
        failed = 0
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            futures = {
                executor.submit(grade_batch, record, client=clients[config]): (record, checkpoint)
                for record, checkpoint, config in pending[1:]
            }
            for future in as_completed(futures):
                record, checkpoint = futures[future]
                try:
                    result = future.result()
                except (ApiError, ValueError) as error:
                    print(f'{record["framework"]}/{record["dialog_id"]}: {error}', file=sys.stderr, flush=True)
                    failed += 1
                    if isinstance(error, ApiError) and not error.retryable:
                        for job in futures:
                            job.cancel()
                        raise
                else:
                    save_batch(record, checkpoint, result)
        if failed:
            raise ValueError(f"{failed} batches failed. Rerun to continue using saved utility results.")

    for path, (original, records) in sources.items():
        for record in records:
            validate_record(record, turns, allow_legacy=False)
        if path.read_bytes() != original:
            raise ValueError(f"Prediction file changed during backfill: {path}")
    for path, (_, records) in sources.items():
        write_json(path, records)
    print(f"Updated {len(sources)} files and validated Schema 3 ({attempts} HTTP attempts, {cached} cached batches).", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path, default=LAB / "outputs" / "full")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--base-url", default=os.environ.get("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--key-stdin", action="store_true")
    parser.add_argument("--check", action="store_true", help="Validate saved predictions locally without model calls.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Jobs must be positive.")
    try:
        return backfill(args)
    except (ApiError, OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
