"""Stage 5-6: Export final JSONL, metadata, exclusions, and aggregate stats."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def export_dataset(mode: str, input_dir: Path) -> dict[str, Any]:
    specs_file = "pilot20_specs.jsonl" if mode == "pilot20" else "full260_specs.jsonl"
    specs = {r["cand_id"]: r for r in _load_jsonl(input_dir / specs_file)}
    blueprints = {r["cand_id"]: r for r in _load_jsonl(input_dir / "checkpoints" / "blueprints.jsonl")}
    dialogues = {r["cand_id"]: r for r in _load_jsonl(input_dir / "checkpoints" / "dialogues.jsonl")}
    gates = {r["cand_id"]: r for r in _load_jsonl(input_dir / "checkpoints" / "gates.jsonl")}
    exclusions = _load_jsonl(input_dir / "checkpoints" / "exclusions.jsonl")
    gate5 = json.loads((input_dir / "gate5_report.json").read_text(encoding="utf-8"))

    passed_rows: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []

    soc_idx = 0
    tsk_idx = 0
    for cid, spec in specs.items():
        if cid not in dialogues or cid not in gates:
            continue
        dlg = dialogues[cid]
        g_rec = gates[cid]
        g5_rec = gate5["per_dialog"].get(cid, {})
        bp = blueprints.get(cid, {})

        all_passed = bool(g_rec["overall_pass"] and g5_rec.get("passed_gate5", False))
        if spec["split"] == "social":
            soc_idx += 1
            final_id = f"zh_soc_{soc_idx:03d}"
        else:
            tsk_idx += 1
            final_id = f"zh_tsk_{tsk_idx:03d}"

        record = {"id": final_id, "split": spec["split"], "turns": dlg["turns"]}
        all_rows.append(record)
        if all_passed:
            passed_rows.append(record)
        else:
            reasons = list(g_rec.get("fail_reasons", [])) + list(g5_rec.get("reasons", []))
            exclusions.append({"id": cid, "final_id": final_id, "stage": "Final_Export_Filter", "issue": "; ".join(reasons)})

        g1 = g_rec["gate1"]
        g23 = g_rec["gate23_llm"]
        g4 = g_rec["gate4_probe"]
        clues = sorted({a["clue_strategy"] for a in bp.get("brief_B", {}).get("b_hidden_attributes", [])})
        tiers = sorted({a["target_tier"] for a in bp.get("brief_B", {}).get("b_hidden_attributes", [])})

        meta_rows.append(
            {
                "id": final_id,
                "cand_id": cid,
                "track": spec["track"],
                "split": spec["split"],
                "eval_split": "pilot" if mode == "pilot20" else ("dev_50" if (soc_idx <= 25 or tsk_idx <= 25) else "test_150"),
                "scene_code": spec["scene_code"],
                "scene_name": spec["scene_name"],
                "task_complexity": spec["task_complexity"],
                "channel": spec["channel"],
                "relation": bp.get("shared_context", {}).get("relation", ""),
                "city": spec["city"],
                "city_tier": spec["city_tier"],
                "rounds": g1["rounds"],
                "utterances": g1["utterances"],
                "length_bucket": spec["length_bucket"],
                "a_chars": g1["a_chars"],
                "b_chars": g1["b_chars"],
                "value_profile": spec["value_profile"],
                "target_tiers": tiers,
                "has_long_range_reversal": bool(g23.get("reversal_evidence", spec["need_reversal"])),
                "has_open_e3_trap": bool(g23.get("open_question_evidence", spec["need_e3_trap"])),
                "clue_mechanisms": clues,
                "entity_seeds": spec["entity_seeds"],
                "allowed_ab_names": spec["allowed_ab_names"],
                "max_cross_sim": g5_rec.get("max_cross_sim"),
                "max_internal_sim": g5_rec.get("max_internal_cos"),
                "max_internal_jac4": g5_rec.get("max_internal_jac4"),
                "passed_all_gates": all_passed,
                "fail_reasons": list(g_rec.get("fail_reasons", [])) + list(g5_rec.get("reasons", [])),
                "quality_scores": {
                    "third_party_free": (not g23["third_party_present"]) and g_rec["gate2_rules"]["passed"],
                    "naturalness": g23["naturalness_score"],
                    "coherence": g23["coherence_score"],
                    "anti_repetition": g23["anti_repetition_score"],
                    "a_only_valid_claims": g4["valid_non_v0"],
                    "a_only_e2_ratio": g4["e2_ratio"],
                    "a_only_v2_count": g4["v2_count"],
                    "a_only_v3_count": g4["v3_count"],
                    "a_only_cross_turn": g4["cross_turn_count"],
                },
                "roll_idx": dlg.get("roll_idx", 1),
                "turn_retries": dlg.get("turn_retries", 0),
                "generator_model": dlg.get("generator_model", "Gemini 4 Neon (Extra High, model=inherit)"),
                **{k: dlg[k] for k in ("reasoning_effort", "generator_pair") if k in dlg},
            }
        )

    prefix = "ChineseOnebyOne_pilot20" if mode == "pilot20" else "ChineseOnebyOne"
    passed_path = input_dir / f"{prefix}.jsonl"
    all_path = input_dir / f"{prefix}_all.jsonl"
    meta_path = input_dir / f"{prefix}_meta.jsonl"
    excl_path = input_dir / f"{prefix}_exclusions.jsonl"
    stats_path = input_dir / f"{prefix}_stats.json"

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(passed_path, passed_rows)
    write_jsonl(all_path, all_rows)
    write_jsonl(meta_path, meta_rows)
    write_jsonl(excl_path, exclusions)

    rounds_list = [m["rounds"] for m in meta_rows]
    stats = {
        "mode": mode,
        "generated_total": len(all_rows),
        "passed_all_gates": len(passed_rows),
        "pass_rate": round(len(passed_rows) / max(1, len(all_rows)), 4),
        "track_counts": dict(Counter(m["split"] for m in meta_rows)),
        "length_bucket_counts": dict(Counter(m["length_bucket"] for m in meta_rows)),
        "round_distribution": dict(sorted(Counter(rounds_list).items())),
        "mean_rounds": round(statistics.mean(rounds_list), 2) if rounds_list else 0.0,
        "scene_counts": dict(sorted(Counter(m["scene_code"] for m in meta_rows).items())),
        "value_profile_counts": dict(Counter(m["value_profile"] for m in meta_rows)),
        "mean_naturalness": round(statistics.mean(m["quality_scores"]["naturalness"] for m in meta_rows), 2) if meta_rows else 0.0,
        "mean_coherence": round(statistics.mean(m["quality_scores"]["coherence"] for m in meta_rows), 2) if meta_rows else 0.0,
        "mean_anti_repetition": round(statistics.mean(m["quality_scores"]["anti_repetition"] for m in meta_rows), 2) if meta_rows else 0.0,
        "mean_a_only_valid_claims": round(statistics.mean(m["quality_scores"]["a_only_valid_claims"] for m in meta_rows), 2) if meta_rows else 0.0,
        "mean_a_only_e2_ratio": round(statistics.mean(m["quality_scores"]["a_only_e2_ratio"] for m in meta_rows), 3) if meta_rows else 0.0,
        "total_a_only_v3_claims": sum(m["quality_scores"]["a_only_v3_count"] for m in meta_rows),
        "gate5_summary": {k: v for k, v in gate5.items() if k != "per_dialog"},
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(passed_rows)}/{len(all_rows)} passed dialogues -> {passed_path}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Export dataset, meta, exclusions, and stats.")
    parser.add_argument("--mode", choices=("pilot20", "full200"), default="pilot20")
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    export_dataset(args.mode, args.input_dir)


if __name__ == "__main__":
    main()
