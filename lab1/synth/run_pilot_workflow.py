"""Antigravity run_workflow orchestrator for Phase 0 pilot (20 dialogues) or full batches.

Runs Stage 2 (asymmetric blueprint) -> Stage 3 (information-isolated dual-agent roleplay
with per-turn online rule checking) -> Stage 4 Gate 1-4 (format, anti-3rd-party,
coherence/naturalness blind audit, A-only unilateral inferability probe).
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any


# Resolve repository workspace and add lab1/synth to sys.path per run-workflow rules.
_WS_ROOT = Path(WORKSPACES[0]) if globals().get("WORKSPACES") else Path(__file__).resolve().parents[2]
SYNTH_DIR = _WS_ROOT / "lab1" / "synth"
if str(SYNTH_DIR) not in sys.path:
    sys.path.insert(0, str(SYNTH_DIR))

import rules  # noqa: E402
from prompts.blueprint_prompt import BLUEPRINT_SCHEMA, build_blueprint_prompt  # noqa: E402
from prompts.dual_agent_prompts import (  # noqa: E402
    TURN_SCHEMA,
    build_agent_a_system,
    build_agent_b_system,
    build_turn_prompt_a,
    build_turn_prompt_b,
)
from prompts.gate_prompts import (  # noqa: E402
    GATE23_SCHEMA,
    GATE4_PROBE_SCHEMA,
    build_gate23_prompt,
    build_gate4_probe_prompt,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _load_keyed_jsonl(path: Path, key: str = "cand_id") -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in _load_jsonl(path):
        out[row[key]] = row
    return out


async def _append_jsonl(path: Path, obj: dict[str, Any], lock: asyncio.Lock) -> None:
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    async with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line)


async def _stagger_launch(launch_lock: asyncio.Lock, last_launch: dict[str, float], stagger_seconds: float) -> None:
    if stagger_seconds <= 0:
        return
    async with launch_lock:
        now = time.time()
        wait_s = stagger_seconds - (now - last_launch["t"])
        if wait_s > 0:
            await asyncio.sleep(wait_s)
        last_launch["t"] = time.time()


async def generate_blueprint(
    spec: dict[str, Any],
    blacklists: dict[str, Any],
    *,
    model_tier: str,
    max_attempts: int = 3,
    launch_lock: asyncio.Lock,
    last_launch: dict[str, float],
    stagger_seconds: float,
) -> dict[str, Any]:
    cand_id = spec["cand_id"]
    prev_errors: list[str] = []
    for attempt in range(1, max_attempts + 1):
        await _stagger_launch(launch_lock, last_launch, stagger_seconds)
        prompt = build_blueprint_prompt(spec, prev_errors if prev_errors else None)
        bp = await agent(
            prompt=prompt,
            schema=BLUEPRINT_SCHEMA,
            role=f"BP {cand_id}" if attempt == 1 else f"BP {cand_id} r{attempt}",
            model=model_tier,
        )
        bp["cand_id"] = cand_id
        errs = rules.check_blueprint(bp, spec["allowed_ab_names"], blacklists)
        if not errs:
            return bp
        prev_errors = errs
        log(f"[Stage2] {cand_id} blueprint attempt {attempt} failed rules: {errs[:3]}")
    raise RuntimeError(f"Blueprint validation failed after {max_attempts} attempts: {prev_errors}")


async def simulate_dialogue(
    spec: dict[str, Any],
    blueprint: dict[str, Any],
    blacklists: dict[str, Any],
    *,
    model_tier: str,
    max_turn_retries: int,
    roll_idx: int,
) -> tuple[list[str], int]:
    cand_id = spec["cand_id"]
    total_rounds = int(spec["target_rounds"])
    allowed_ab = spec["allowed_ab_names"]

    agent_a = agent(
        prompt=build_agent_a_system(blueprint, spec),
        schema=TURN_SCHEMA,
        role=f"A {cand_id}#{roll_idx}",
        model=model_tier,
    )
    agent_b = agent(
        prompt=build_agent_b_system(blueprint, spec),
        schema=TURN_SCHEMA,
        role=f"B {cand_id}#{roll_idx}",
        model=model_tier,
    )

    turns: list[str] = []
    turn_retries_total = 0

    try:
        for r in range(1, total_rounds + 1):
            # --- Turn A ---
            last_b = turns[-1] if turns else None
            a_errors: list[str] = []
            a_utt = ""
            for t_try in range(1, max_turn_retries + 2):
                pa = build_turn_prompt_a(
                    round_idx=r,
                    total_rounds=total_rounds,
                    last_b_utterance=last_b,
                    blueprint=blueprint,
                    spec=spec,
                    retry_errors=a_errors if a_errors else None,
                )
                res_a = await agent_a(pa, TURN_SCHEMA)
                cand_a = str(res_a["utterance"]).strip()
                errs = rules.check_turn(
                    cand_a,
                    speaker="A",
                    is_final_b=False,
                    prev_other_turn=last_b,
                    allowed_ab_names=allowed_ab,
                    blacklists=blacklists,
                )
                if not errs:
                    a_utt = cand_a
                    break
                turn_retries_total += 1
                a_errors = errs
                log(f"[Stage3] {cand_id} A{2*r-1} retry {t_try}: {errs[:3]}")
            if not a_utt:
                raise RuntimeError(f"A{2*r-1} failed online checks: {a_errors}")
            turns.append(a_utt)

            # --- Turn B ---
            b_errors: list[str] = []
            b_utt = ""
            is_final_b = (r == total_rounds)
            for t_try in range(1, max_turn_retries + 2):
                pb = build_turn_prompt_b(
                    round_idx=r,
                    total_rounds=total_rounds,
                    last_a_utterance=a_utt,
                    blueprint=blueprint,
                    spec=spec,
                    retry_errors=b_errors if b_errors else None,
                )
                res_b = await agent_b(pb, TURN_SCHEMA)
                cand_b = str(res_b["utterance"]).strip()
                errs = rules.check_turn(
                    cand_b,
                    speaker="B",
                    is_final_b=is_final_b,
                    prev_other_turn=a_utt,
                    allowed_ab_names=allowed_ab,
                    blacklists=blacklists,
                )
                if not errs:
                    b_utt = cand_b
                    break
                turn_retries_total += 1
                b_errors = errs
                log(f"[Stage3] {cand_id} B{2*r} retry {t_try}: {errs[:3]}")
            if not b_utt:
                raise RuntimeError(f"B{2*r} failed online checks: {b_errors}")
            turns.append(b_utt)
    finally:
        del agent_a
        del agent_b

    return turns, turn_retries_total


def evaluate_gate4_probe(probe: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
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
        if len(valid_claims) >= 2 and (len(e2_claims) / len(valid_claims)) < 0.30:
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


async def audit_dialogue(
    spec: dict[str, Any],
    turns: list[str],
    blacklists: dict[str, Any],
    *,
    model_tier: str,
    roll_idx: int,
) -> dict[str, Any]:
    cand_id = spec["cand_id"]
    g1 = rules.run_gate1(turns, spec)
    g2_rules = rules.run_gate2_rules(turns, spec["allowed_ab_names"], blacklists)

    g23_llm = await agent(
        prompt=build_gate23_prompt(cand_id, turns, spec["allowed_ab_names"]),
        schema=GATE23_SCHEMA,
        role=f"G23 {cand_id}#{roll_idx}",
        model=model_tier,
    )

    g4_raw = await agent(
        prompt=build_gate4_probe_prompt(cand_id, turns),
        schema=GATE4_PROBE_SCHEMA,
        role=f"G4 {cand_id}#{roll_idx}",
        model=model_tier,
    )
    g4_summary = evaluate_gate4_probe(g4_raw, spec)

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


# =============================================================================
# Workflow Entrypoint
# =============================================================================

cfg = globals().get("args") or {}
specs_path = _WS_ROOT / str(cfg.get("specs_path", "lab1/synth/outputs/pilot20/pilot20_specs.jsonl"))
output_dir = _WS_ROOT / str(cfg.get("output_dir", "lab1/synth/outputs/pilot20"))
ckpt_dir = output_dir / "checkpoints"
model_tier = str(cfg.get("model", "inherit"))
concurrency = int(cfg.get("concurrency", 8))
stagger_seconds = float(cfg.get("stagger_seconds", 1.0))
max_turn_retries = int(cfg.get("max_turn_retries", 3))
max_dialog_rerolls = int(cfg.get("max_dialog_rerolls", 1))

blacklists = rules.load_blacklists()
specs = _load_jsonl(specs_path)

bp_ckpt = ckpt_dir / "blueprints.jsonl"
dlg_ckpt = ckpt_dir / "dialogues.jsonl"
gate_ckpt = ckpt_dir / "gates.jsonl"
excl_ckpt = ckpt_dir / "exclusions.jsonl"

bp_cache = _load_keyed_jsonl(bp_ckpt)
dlg_cache = _load_keyed_jsonl(dlg_ckpt)
gate_cache = _load_keyed_jsonl(gate_ckpt)

log(
    f"Loaded {len(specs)} specs from {specs_path}. Cached: bp={len(bp_cache)}, "
    f"dlg={len(dlg_cache)}, gate={len(gate_cache)}. model={model_tier}, concurrency={concurrency}"
)

sem = asyncio.Semaphore(concurrency)
file_lock = asyncio.Lock()
launch_lock = asyncio.Lock()
last_launch = {"t": 0.0}
progress = {"done": 0, "passed": 0}


async def process_one(spec: dict[str, Any]) -> dict[str, Any]:
    cand_id = spec["cand_id"]
    async with sem:
        try:
            # 1) Stage 2 Blueprint
            if cand_id in bp_cache:
                bp = bp_cache[cand_id]
            else:
                bp = await generate_blueprint(
                    spec,
                    blacklists,
                    model_tier=model_tier,
                    launch_lock=launch_lock,
                    last_launch=last_launch,
                    stagger_seconds=stagger_seconds,
                )
                bp_cache[cand_id] = bp
                await _append_jsonl(bp_ckpt, bp, file_lock)

            # 2) Stage 3 + Stage 4 with optional reroll on gate failure
            if cand_id in gate_cache and cand_id in dlg_cache:
                audit = gate_cache[cand_id]
                dlg_rec = dlg_cache[cand_id]
            else:
                audit = None
                dlg_rec = None
                for roll_idx in range(1, max_dialog_rerolls + 2):
                    await _stagger_launch(launch_lock, last_launch, stagger_seconds)
                    try:
                        turns, turn_retries = await simulate_dialogue(
                            spec,
                            bp,
                            blacklists,
                            model_tier=model_tier,
                            max_turn_retries=max_turn_retries,
                            roll_idx=roll_idx,
                        )
                    except Exception as sim_err:
                        await _append_jsonl(
                            excl_ckpt,
                            {
                                "id": f"{cand_id}_r{roll_idx}",
                                "cand_id": cand_id,
                                "stage": "Stage3_DualAgent",
                                "issue": str(sim_err),
                            },
                            file_lock,
                        )
                        log(f"[Stage3] {cand_id} roll {roll_idx} exception: {sim_err}")
                        if roll_idx <= max_dialog_rerolls:
                            continue
                        raise

                    audit = await audit_dialogue(
                        spec,
                        turns,
                        blacklists,
                        model_tier=model_tier,
                        roll_idx=roll_idx,
                    )
                    dlg_rec = {
                        "cand_id": cand_id,
                        "split": spec["split"],
                        "turns": turns,
                        "roll_idx": roll_idx,
                        "turn_retries": turn_retries,
                    }
                    if audit["overall_pass"] or roll_idx > max_dialog_rerolls:
                        if not audit["overall_pass"]:
                            await _append_jsonl(
                                excl_ckpt,
                                {
                                    "id": f"{cand_id}_r{roll_idx}",
                                    "cand_id": cand_id,
                                    "stage": "Stage4_Gates",
                                    "issue": "; ".join(audit["fail_reasons"]),
                                },
                                file_lock,
                            )
                        break
                    else:
                        await _append_jsonl(
                            excl_ckpt,
                            {
                                "id": f"{cand_id}_r{roll_idx}",
                                "cand_id": cand_id,
                                "stage": "Stage4_Gates_Reroll",
                                "issue": "; ".join(audit["fail_reasons"]),
                            },
                            file_lock,
                        )
                        log(f"[Reroll] {cand_id} roll {roll_idx} failed gates ({audit['fail_reasons'][:3]}), retrying...")

                assert dlg_rec is not None and audit is not None
                await _append_jsonl(dlg_ckpt, dlg_rec, file_lock)
                await _append_jsonl(gate_ckpt, audit, file_lock)

            async with file_lock:
                progress["done"] += 1
                if audit["overall_pass"]:
                    progress["passed"] += 1
                d_now, p_now = progress["done"], progress["passed"]
            log(
                f"[Done {d_now}/{len(specs)}] {cand_id} pass={audit['overall_pass']} "
                f"rounds={len(dlg_rec['turns'])//2} nat={audit['gate23_llm']['naturalness_score']} "
                f"v3={audit['gate4_probe']['v3_count']} (total_pass={p_now})"
            )
            return {"cand_id": cand_id, "ok": True, "passed": audit["overall_pass"]}
        except Exception as exc:
            log(f"[ERROR] {cand_id}: {exc}")
            return {"cand_id": cand_id, "ok": False, "error": str(exc)}


phase("Phase 0 Pilot Generation & Audit (20 Dialogues)")
t0 = time.time()
results = await parallel(specs, process_one)
elapsed = round(time.time() - t0, 1)
ok_cnt = sum(1 for r in results if r.get("ok"))
pass_cnt = sum(1 for r in results if r.get("passed"))
summary = {
    "total": len(specs),
    "completed": ok_cnt,
    "passed_gate1_4": pass_cnt,
    "elapsed_sec": elapsed,
    "results": results,
}
log(f"Pilot finished in {elapsed}s: completed={ok_cnt}/{len(specs)}, passed_gate1_4={pass_cnt}/{len(specs)}")
print(json.dumps(summary, ensure_ascii=False, indent=2))
