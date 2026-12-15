"""Automated dataset verification & lab1/lab2 smoke-compatibility test."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import rules


REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify(mode: str, input_dir: Path) -> bool:
    prefix = "ChineseOnebyOne_pilot20" if mode == "pilot20" else "ChineseOnebyOne"
    ds_path = input_dir / f"{prefix}.jsonl"
    all_path = input_dir / f"{prefix}_all.jsonl"
    meta_path = input_dir / f"{prefix}_meta.jsonl"
    stats_path = input_dir / f"{prefix}_stats.json"

    target_file = ds_path if ds_path.exists() else all_path
    rows = _load_jsonl(target_file)
    all_rows = _load_jsonl(all_path)
    meta = {m["id"]: m for m in _load_jsonl(meta_path)}
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    blacklists = rules.load_blacklists()

    checks: list[tuple[str, bool, str]] = []

    # Schema & IDs
    ids = [r.get("id") for r in rows]
    schema_ok = all(set(r.keys()) == {"id", "split", "turns"} and isinstance(r["turns"], list) for r in rows)
    checks.append(("AC-01 Schema & unique IDs", schema_ok and len(ids) == len(set(ids)), f"passed_count={len(rows)}, all_count={len(all_rows)}"))

    # Turn counts (strict 6-20 rounds = 12-40 even utterances)
    turn_ok = all(12 <= len(r["turns"]) <= 40 and len(r["turns"]) % 2 == 0 for r in rows)
    checks.append(("AC-03 Rounds 6-20 & strict even utterances", turn_ok, f"min_u={min((len(r['turns']) for r in rows), default=0)}, max_u={max((len(r['turns']) for r in rows), default=0)}"))

    # Track split
    sp_cnt = Counter(r["split"] for r in all_rows)
    expected_per_track = 10 if mode == "pilot20" else 100
    checks.append(("AC-02 Track A/B balance", sp_cnt["social"] == expected_per_track and sp_cnt["task"] == expected_per_track, f"all_splits={dict(sp_cnt)}"))

    # Scenes
    sc_cnt = Counter(m["scene_code"] for m in meta.values())
    checks.append(("AC-05 20 Scenes coverage", len(sc_cnt) == 20, f"covered_scenes={len(sc_cnt)}"))

    # Zero third-party & zero unmasked PII & zero stage directions on passed rows
    tp_fail = 0
    pii_fail = 0
    fmt_fail = 0
    for r in rows:
        ab_names = meta.get(r["id"], {}).get("allowed_ab_names", [])
        g2r = rules.run_gate2_rules(r["turns"], ab_names, blacklists)
        if g2r["third_party_hits"]:
            tp_fail += 1
        if g2r["pii_hits"]:
            pii_fail += 1
        for t in r["turns"]:
            if rules.STAGE_DIRECTION_RE.search(t) or rules.SPEAKER_PREFIX_RE.match(t) or rules.LIST_FORMAT_RE.search(t):
                fmt_fail += 1
    checks.append(("AC-06 Rule zero third-party", tp_fail == 0, f"tp_fail={tp_fail}"))
    checks.append(("AC-07 Clean format (no stage directions/prefixes)", fmt_fail == 0, f"fmt_fail={fmt_fail}"))
    checks.append(("AC-14 Zero unmasked real PII", pii_fail == 0, f"pii_fail={pii_fail}"))

    # Diversity & AI cliches
    g5 = stats["gate5_summary"]
    checks.append(("AC-12 Internal diversity (<0.82 cos, <0.25 jac4)", g5["max_internal_cos_overall"] < 0.82 and g5["max_internal_jac4_overall"] < 0.25, f"max_cos={g5['max_internal_cos_overall']}, max_jac4={g5['max_internal_jac4_overall']}"))
    checks.append(("AC-13 AI cliche rate <= 2% (or <=1 in pilot)", g5["ai_cliche_rate"] <= (0.05 if mode == "pilot20" else 0.02), f"ai_cliche_rate={g5['ai_cliche_rate']}"))

    # AC-16 Smoke test with lab1 & lab2 loaders
    smoke_ok = True
    smoke_msg = ""
    try:
        sys.path.insert(0, str(REPO_ROOT / "lab1" / "scripts"))
        sys.path.insert(0, str(REPO_ROOT / "lab2"))
        from validate_reference_libs import load_dataset  # type: ignore
        from runners.schema3 import Dialogue  # type: ignore
        from run import load_rows  # type: ignore

        ordered_ids, turns_by_id = load_dataset(target_file)
        assert len(ordered_ids) == len(rows)
        if rows:
            dlg = Dialogue.from_turns(rows[0]["id"], "A-only", turns_by_id[rows[0]["id"]])
            assert "[REDACTED]" in dlg.transcript
        lab2_rows = load_rows(target_file, len(rows) + 10)
        assert len(lab2_rows) == len(rows)
        smoke_msg = f"lab1 & lab2 loaded {len(rows)} dialogues cleanly"
    except Exception as exc:
        smoke_ok = False
        smoke_msg = str(exc)
    checks.append(("AC-16 lab1 & lab2 compatibility smoke test", smoke_ok, smoke_msg))

    all_ok = True
    for name, ok, detail in checks:
        mark = "PASS" if ok else "FAIL"
        if not ok:
            all_ok = False
        print(f"[{mark}] {name}: {detail}")
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify exported dataset and run lab1/lab2 smoke tests.")
    parser.add_argument("--mode", choices=("pilot20", "full200"), default="pilot20")
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    ok = verify(args.mode, args.input_dir)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
