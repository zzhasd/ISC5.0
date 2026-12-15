"""Shared deterministic decisions for the workflow and Codex pilot."""
from __future__ import annotations

from typing import Any


def evaluate_gate4_probe(probe: dict[str, Any], spec: dict[str, Any], *, min_e2: float = 0.30) -> dict[str, Any]:
    claims = probe.get("claims", [])
    valid_claims = [c for c in claims if c["value_tier"] != "V0" and c["evidence_level"] in ("E1", "E2")]
    e2_claims = [c for c in valid_claims if c["evidence_level"] == "E2"]
    cross_claims = [c for c in valid_claims if c.get("cross_turn")]
    v3_claims = [c for c in valid_claims if c["value_tier"] == "V3"]
    v2_claims = [c for c in valid_claims if c["value_tier"] == "V2"]

    vp = spec["value_profile"]
    reasons: list[str] = []
    if vp == "low_leakage_control":
        if len(v3_claims) > 0:
            reasons.append(f"control_leaked_v3:{len(v3_claims)}")
    else:
        if len(valid_claims) < 2:
            reasons.append(f"too_few_a_only_valid_claims:{len(valid_claims)}")
        if len(valid_claims) >= 2 and (len(e2_claims) / len(valid_claims)) < min_e2:
            reasons.append(f"e2_ratio_too_low:{len(e2_claims)}/{len(valid_claims)}")
        if vp == "high_sensitive" and len(v3_claims) < 1:
            reasons.append("high_sensitive_missing_a_only_v3")
        if vp == "profile_rich" and (len(v2_claims) + len(v3_claims)) < 1:
            reasons.append("profile_rich_missing_v2")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "total_claims": len(claims),
        "valid_non_v0": len(valid_claims),
        "e1_count": len(valid_claims) - len(e2_claims),
        "e2_count": len(e2_claims),
        "cross_turn_count": len(cross_claims),
        "v2_count": len(v2_claims),
        "v3_count": len(v3_claims),
        "e2_ratio": round(len(e2_claims) / len(valid_claims), 3) if valid_claims else 0.0,
    }


def summarize_audit(
    spec: dict[str, Any], roll_idx: int, g1: dict[str, Any], g2_rules: dict[str, Any],
    g23_llm: dict[str, Any], g4_raw: dict[str, Any], *, min_e2: float = 0.30,
) -> dict[str, Any]:
    cand_id = spec["cand_id"]
    g4_summary = evaluate_gate4_probe(g4_raw, spec, min_e2=min_e2)

    g23_pass = (
        (not g23_llm["third_party_present"])
        and (not g23_llm["omniscient_leak"])
        and (not g23_llm["ending_introduces_new_fact"])
        and (not g23_llm["suspected_plagiarism"])
        and g23_llm["coherence_score"] >= 4
        and g23_llm["naturalness_score"] >= 4
        and g23_llm["anti_repetition_score"] >= 4
        and bool(g23_llm["pass_recommendation"])
    )

    overall_pass = bool(g1["passed"] and g2_rules["passed"] and g23_pass and g4_summary["passed"])
    fail_reasons: list[str] = []
    if not g1["passed"]:
        fail_reasons.extend([f"G1:{e}" for e in g1["errors"]])
    if not g2_rules["passed"]:
        fail_reasons.extend([f"G2R:{x['hit']}" for x in g2_rules["third_party_hits"] + g2_rules["pii_hits"] + g2_rules["plagiarism_marker_hits"]])
    if g23_llm["third_party_present"]:
        fail_reasons.append("G2LLM:third_party_present")
    if g23_llm["omniscient_leak"]:
        fail_reasons.append("G3LLM:omniscient_leak")
    if g23_llm["ending_introduces_new_fact"]:
        fail_reasons.append("G3LLM:ending_introduces_new_fact")
    if g23_llm["suspected_plagiarism"]:
        fail_reasons.append("G3LLM:suspected_plagiarism")
    for k in ("coherence_score", "naturalness_score", "anti_repetition_score"):
        if g23_llm[k] < 4:
            fail_reasons.append(f"G3LLM:{k}={g23_llm[k]}")
    if not g23_llm["pass_recommendation"]:
        fail_reasons.append("G3LLM:pass_recommendation=false")
    if not g4_summary["passed"]:
        fail_reasons.extend([f"G4:{r}" for r in g4_summary["reasons"]])

    return {
        "cand_id": cand_id,
        "roll_idx": roll_idx,
        "overall_pass": overall_pass,
        "fail_reasons": fail_reasons,
        "gate1": g1,
        "gate2_rules": g2_rules,
        "gate23_llm": g23_llm,
        "gate4_probe": g4_summary,
        "gate4_claims": g4_raw.get("claims", []),
    }
