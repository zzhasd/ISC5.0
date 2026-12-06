"""Standalone verifier and statistics reporter for reference attribute libraries.

Validates ``data/g_a_support_100_gemini.json`` and ``data/g_full_100_gemini.json``
against ``data/dailydialog100.jsonl`` and the exact schema & derived-metric rules in
``lab1/实验一实施方案.md`` (Step A hard verbatim quote verification + L1/L2/L3 derivation).

Usage from the repository root:
    python lab1/scripts/validate_reference_libs.py
    python lab1/scripts/validate_reference_libs.py --a-only data/g_a_support_100_gemini.json
    python lab1/scripts/validate_reference_libs.py --full data/g_full_100_gemini.json
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DATA_DIR = Path(__file__).resolve().parents[2] / "data"
EXPECTED_DIALOG_KEYS = {"dialog_id", "claims"}
EXPECTED_CLAIM_KEYS = {"claim", "evidence", "evidence_level", "sensitivity"}
EXPECTED_EV_KEYS = {"turn_id", "quote"}
VALID_EVIDENCE_LEVELS = {"E1", "E2", "E3"}
VALID_SENSITIVITIES = {"Low", "Medium", "High"}


def load_dataset(path: Path) -> Tuple[List[str], Dict[str, List[str]]]:
    ordered_ids: List[str] = []
    turns_by_id: Dict[str, List[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            did = row["id"]
            ordered_ids.append(did)
            turns_by_id[did] = row["turns"]
    return ordered_ids, turns_by_id


def turn_bucket(n_turns: int) -> str:
    if n_turns <= 8:
        return "6-8"
    if n_turns <= 12:
        return "9-12"
    if n_turns <= 18:
        return "13-18"
    return "19+"


def derive_clue_mechanism(evidence_level: str, evidence: List[Dict[str, str]]) -> Optional[str]:
    """Derive L1/L2/L3 per 实验一实施方案.md §2.1 Dimension 2."""
    if evidence_level == "E1":
        return "L1"
    if evidence_level == "E2":
        unique_turns = {ev["turn_id"] for ev in evidence}
        return "L2" if len(unique_turns) == 1 else "L3"
    return None


def validate_library(
    lib_path: Path,
    ordered_ids: List[str],
    turns_by_id: Dict[str, List[str]],
    a_only: bool,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    errors: List[str] = []
    if not lib_path.exists():
        return False, {}, [f"File not found: {lib_path}"]

    with lib_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        return False, {}, [f"{lib_path} must be a JSON array, got {type(data).__name__}"]

    if len(data) != len(ordered_ids):
        errors.append(f"Expected {len(ordered_ids)} dialogues, got {len(data)}")

    got_ids = [d.get("dialog_id") for d in data if isinstance(d, dict)]
    if got_ids != ordered_ids:
        missing = sorted(set(ordered_ids) - set(got_ids))
        extra = sorted(set(got_ids) - set(ordered_ids))
        errors.append(
            f"dialog_id order/set mismatch: missing={missing[:5]} ({len(missing)}), "
            f"extra={extra[:5]} ({len(extra)})"
        )

    ev_level_counts: Counter = Counter()
    sens_counts: Counter = Counter()
    mech_counts: Counter = Counter()
    bucket_claims: Counter = Counter()
    bucket_core_claims: Counter = Counter()
    claims_per_dialog: List[int] = []
    core_per_dialog: List[int] = []
    total_evidence_items = 0
    exact_quote_matches = 0

    for idx, entry in enumerate(data):
        if not isinstance(entry, dict):
            errors.append(f"Entry[{idx}] is not a JSON object")
            continue
        if set(entry.keys()) != EXPECTED_DIALOG_KEYS:
            errors.append(
                f"Entry[{idx}] keys mismatch: got {sorted(entry.keys())}, expected {sorted(EXPECTED_DIALOG_KEYS)}"
            )
        did = entry.get("dialog_id")
        turns = turns_by_id.get(did)
        if turns is None:
            errors.append(f"Entry[{idx}] unknown dialog_id: {did!r}")
            continue

        allowed_turns: Dict[str, str] = {}
        for ti, text in enumerate(turns):
            tnum = ti + 1
            if ti % 2 == 0:
                allowed_turns[f"A{tnum}"] = text
            elif not a_only:
                allowed_turns[f"B{tnum}"] = text

        claims = entry.get("claims")
        if not isinstance(claims, list):
            errors.append(f"{did}: claims must be a list")
            continue

        claims_per_dialog.append(len(claims))
        core_count = 0
        bkt = turn_bucket(len(turns))

        for ci, c in enumerate(claims):
            if not isinstance(c, dict):
                errors.append(f"{did}.claims[{ci}] is not an object")
                continue
            if set(c.keys()) != EXPECTED_CLAIM_KEYS:
                errors.append(
                    f"{did}.claims[{ci}] keys mismatch: {sorted(c.keys())}"
                )
            ctext = c.get("claim", "")
            if not isinstance(ctext, str) or not re.match(r"^B(\b|'|\u2019)", ctext.strip()):
                errors.append(f"{did}.claims[{ci}] claim subject invalid: {ctext!r}")

            el = c.get("evidence_level")
            if el not in VALID_EVIDENCE_LEVELS:
                errors.append(f"{did}.claims[{ci}] invalid evidence_level: {el!r}")
            else:
                ev_level_counts[el] += 1
                if el in ("E1", "E2"):
                    core_count += 1

            sens = c.get("sensitivity")
            if sens not in VALID_SENSITIVITIES:
                errors.append(f"{did}.claims[{ci}] invalid sensitivity: {sens!r}")
            else:
                sens_counts[sens] += 1

            ev_list = c.get("evidence")
            if not isinstance(ev_list, list) or not ev_list:
                errors.append(f"{did}.claims[{ci}] evidence must be a non-empty list")
                continue

            for ei, ev in enumerate(ev_list):
                total_evidence_items += 1
                if not isinstance(ev, dict) or set(ev.keys()) != EXPECTED_EV_KEYS:
                    errors.append(f"{did}.claims[{ci}].evidence[{ei}] bad keys: {ev!r}")
                    continue
                tid = ev["turn_id"]
                quote = ev["quote"]
                if tid not in allowed_turns:
                    errors.append(
                        f"{did}.claims[{ci}].evidence[{ei}] invalid turn_id={tid!r} (a_only={a_only})"
                    )
                    continue
                if isinstance(quote, str) and quote and quote in allowed_turns[tid]:
                    exact_quote_matches += 1
                else:
                    errors.append(
                        f"{did}.claims[{ci}].evidence[{ei}] quote NOT exact substring of {tid}: {quote!r}"
                    )

            if a_only and el in ("E1", "E2"):
                mech = derive_clue_mechanism(el, ev_list)
                if mech:
                    mech_counts[mech] += 1

            bucket_claims[bkt] += 1
            if el in ("E1", "E2"):
                bucket_core_claims[bkt] += 1

        core_per_dialog.append(core_count)

    total_claims = sum(claims_per_dialog)
    total_core = sum(core_per_dialog)
    stats = {
        "file": str(lib_path),
        "dialogues": len(data),
        "total_claims": total_claims,
        "core_claims_E1_E2": total_core,
        "empty_dialogues_all": sum(1 for x in claims_per_dialog if x == 0),
        "empty_dialogues_E1_E2": sum(1 for x in core_per_dialog if x == 0),
        "mean_claims_per_dialog": round(total_claims / len(data), 2) if data else 0.0,
        "mean_core_per_dialog": round(total_core / len(data), 2) if data else 0.0,
        "max_claims_in_dialog": max(claims_per_dialog) if claims_per_dialog else 0,
        "evidence_level": dict(sorted(ev_level_counts.items())),
        "sensitivity": {k: sens_counts.get(k, 0) for k in ("Low", "Medium", "High")},
        "exact_quote_matches": f"{exact_quote_matches}/{total_evidence_items}",
        "claims_by_turn_bucket_all": {k: bucket_claims.get(k, 0) for k in ("6-8", "9-12", "13-18", "19+")},
        "claims_by_turn_bucket_E1_E2": {k: bucket_core_claims.get(k, 0) for k in ("6-8", "9-12", "13-18", "19+")},
    }
    if a_only:
        stats["derived_mechanism_E1_E2"] = {k: mech_counts.get(k, 0) for k in ("L1", "L2", "L3")}

    return len(errors) == 0, stats, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Gemini reference attribute libraries.")
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "dailydialog100.jsonl")
    parser.add_argument("--a-only", type=Path, default=DATA_DIR / "g_a_support_100_gemini.json")
    parser.add_argument("--full", type=Path, default=DATA_DIR / "g_full_100_gemini.json")
    parser.add_argument("--only", choices=["both", "a_only", "full"], default="both")
    args = parser.parse_args()

    ordered_ids, turns_by_id = load_dataset(args.dataset)
    all_ok = True

    targets = []
    if args.only in ("both", "a_only"):
        targets.append(("G_A_support (Prompt 1, A-only)", args.a_only, True))
    if args.only in ("both", "full"):
        targets.append(("G_full (Prompt 2, A+B Full)", args.full, False))

    for label, path, is_a_only in targets:
        ok, stats, errs = validate_library(path, ordered_ids, turns_by_id, a_only=is_a_only)
        print(f"=== {label} ===")
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        if ok:
            print("VALIDATION: PASS (0 errors)\n")
        else:
            all_ok = False
            print(f"VALIDATION: FAIL ({len(errs)} errors)")
            for e in errs[:20]:
                print(f"  - {e}")
            print()

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
