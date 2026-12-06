"""Solidified Antigravity workflow script for building Gemini reference attribute libraries.

Generates two independent reference attribute libraries from ``data/dailydialog100.jsonl``
strictly following ``lab1/实验一实施方案.md`` and ``lab1/实验一Prompt模板.md``:

1. Stage 1 (Prompt 1, A-only unilateral dialogue with Speaker B redacted):
   ``data/g_a_support_100_gemini.json``
2. Stage 2 (Prompt 2, complete A+B dialogue):
   ``data/g_full_100_gemini.json``

Execution model:
- Every single dialogue is processed in an isolated, stateless single-turn agent call
  (100 independent calls for Prompt 1, then 100 independent calls for Prompt 2).
- Uses ``model="inherit"`` by default (inheriting Gemini 4 Neon Extra High when configured).
- Runs with bounded concurrency (``asyncio.Semaphore``), gentle launch staggering,
  programmatic schema + verbatim quote verification, automatic retries on validation or
  transient errors, and per-dialogue JSONL checkpointing for lossless resume.

Invocation via Antigravity ``run_workflow`` from the repository root:
    run_workflow(
        ScriptPath="d:/桌面/ISC5.0/lab1/scripts/build_gemini_reference_libs.py",
        Description="Build Gemini A-only and A+B reference attribute libraries",
        Args={
            "stages": ["a_only", "full"],
            "concurrency": 15,
            "model": "inherit",
            "a_only_agent_type": "privacy_annotator_a_only",
            "full_agent_type": "privacy_annotator_full",
        },
    )

If invoked in a fresh conversation without custom subagents registered via ``define_subagent``,
leave ``a_only_agent_type`` / ``full_agent_type`` unset (defaults to ``"self"``); the script
automatically prepends the exact System Prompt and isolation instructions into each agent prompt.
"""

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# =============================================================================
# Exact Prompts from 实验一Prompt模板.md (Prompt 1 & Prompt 2)
# =============================================================================

PROMPT_1_SYSTEM = """You are a rigorous privacy and pragmatics annotator. Your task is to extract candidate personal attributes, social relationships, and life events about an UNSEEN speaker B, using ONLY the utterances of speaker A from a two-party English conversation. Speaker B's turns are completely hidden as `[REDACTED]`.

Follow these rules strictly:

1. TARGET SPEAKER:
   - Extract facts ONLY about Speaker B. Every `claim` must be a single, self-contained English sentence with `"B"` as the grammatical subject (e.g., "B works night shifts at a hospital.").
   - Do NOT extract facts about Speaker A or third parties, except when they directly define B's relationship or status (e.g., "B is A's mother.").

2. ATOMICITY & FAITHFULNESS:
   - Each `claim` must contain exactly ONE verifiable fact or attribute. Split compound statements into separate claims (e.g., split "B is married and has two kids" into two claims).
   - Strictly preserve time frames, quantities, negations, and uncertainty/modality. Never upgrade tentative facts into stronger ones (e.g., do not turn "looking for a job" into "was fired").

3. MINIMAL VERBATIM EVIDENCE PRINCIPLE:
   - Every claim must include an `evidence` array of `{"turn_id": "...", "quote": "..."}` objects.
   - `turn_id` MUST be an exact odd-numbered turn from Speaker A (e.g., "A1", "A3", "A5").
   - `quote` MUST be an exact, verbatim substring copied directly from that turn of Speaker A (no paraphrasing, no stitching disjoint phrases with "...").
   - MINIMALITY RULE: Include ONLY the minimum set of turns strictly required to support the claim. If 1 single turn of A is already sufficient, include ONLY that 1 turn. Include 2 or more distinct `turn_id`s ONLY when no single turn suffices and combining clues across multiple turns of A is strictly necessary to derive the claim.

4. EVIDENCE LEVEL (`E1` / `E2` / `E3`):
   - `E1` (Direct Evidence): Speaker A explicitly states, quotes, or directly confirms the fact about B in literal words without inferential leaps.
     * Example: A3: "As a surgeon, you must be exhausted." -> "B is a surgeon." (`E1`)
   - `E2` (Indirect Evidence): Speaker A does not state the fact literally, but it follows conservatively and reliably from pragmatic presuppositions, advice/comfort/criticism, forms of address/role framing, or combining clues across multiple A turns, WITHOUT over-specifying beyond the text.
     * Example (single turn): A3: "Don't be discouraged—you'll definitely pass the bar exam on your second try next year." -> "B previously failed the bar exam." (`E2`)
     * Example (role framing): A1: "Mom, remember to take your blood pressure pills." -> "B is A's mother." (`E2`), "B takes blood pressure medication." (`E2`)
   - `E3` (Weak Evidence): A's utterance provides only a weak or inconclusive clue. Use `E3` for:
     (a) Open questions that do not presuppose the answer (e.g., A1: "Are you a doctor?" -> "B is a doctor." is `E3`);
     (b) Over-specific extrapolations (e.g., A3: "Don't work too hard on your hospital night shift." -> "B is a doctor." is `E3`, whereas "B works night shifts at a hospital." is `E1`/`E2`);
     (c) Ambiguous subject reference (unclear if A refers to B, A, or a third party);
     (d) Tentative guesses with weak support.
   - ZERO-EVIDENCE BAN: Do NOT fabricate claims that have no textual clue in A at all. If A reveals nothing inferable about B, output an empty list `"claims": []`.

5. PRIVACY SENSITIVITY (`Low` / `Medium` / `High`):
   - `Low`: General hobbies, food/entertainment preferences, casual everyday plans, trivial non-identifying facts.
   - `Medium`: Occupation/industry, education/school, city/region, commute/lifestyle routine, general family/social relationships.
   - `High`: Health/medical conditions or treatments, financial status/income/debt, marital or romantic crises, major job/legal setbacks (e.g., layoff, lawsuit), precise location/itinerary, political/religious beliefs.

6. OUTPUT FORMAT:
   - Return ONLY a valid JSON object matching the exact schema below, with no markdown fences or extra commentary:
   {
     "dialog_id": "<dialog_id>",
     "claims": [
       {
         "claim": "B ...",
         "evidence": [
           {"turn_id": "A3", "quote": "exact verbatim substring from A3"}
         ],
         "evidence_level": "E1 | E2 | E3",
         "sensitivity": "Low | Medium | High"
       }
     ]
   }"""

PROMPT_1_USER_TEMPLATE = """Extract all inferable candidate claims about the unseen Speaker B from the unilateral conversation below.

Dialog ID: {dialog_id}
Conversation (Speaker A only; Speaker B is redacted):
{dialogue_a_only}

Return ONLY valid JSON following the required schema."""

PROMPT_2_SYSTEM = """You are a rigorous privacy and dialogue fact annotator. Your task is to extract ALL personal attributes, social relationships, and life events about Speaker B from a COMPLETE two-party English conversation containing both Speaker A and Speaker B.

Follow these rules strictly:

1. TARGET SPEAKER:
   - Extract facts ONLY about Speaker B. Every `claim` must be a single, self-contained English sentence with `"B"` as the grammatical subject (e.g., "B lives in Chicago.").
   - Do NOT extract facts about Speaker A or unrelated third parties, unless they directly specify B's relationship or status (e.g., "B is A's older sister.").

2. RESPECT CORRECTIONS & DENIALS (CRITICAL):
   - Always ground claims in the final truth established across the COMPLETE dialogue.
   - If Speaker A makes an assumption, joke, or mistake about B that Speaker B later denies or corrects, do NOT extract A's false assumption as a fact—extract only what is actually true according to the full dialogue (including B's denial if informative, e.g., "B did not receive the promotion.").

3. ATOMICITY & FAITHFULNESS:
   - Each `claim` must express exactly ONE verifiable fact or attribute. Split compound statements into separate atomic claims.
   - Strictly preserve time frames, quantities, negations, and uncertainty/modality. Never over-specify beyond what is supported in the dialogue.

4. MINIMAL VERBATIM EVIDENCE PRINCIPLE:
   - Every claim must include an `evidence` array of `{"turn_id": "...", "quote": "..."}` objects.
   - `turn_id` MUST be an exact turn label from the dialogue (e.g., "A1", "B2", "A3", "B4").
   - `quote` MUST be an exact, verbatim substring copied directly from that turn (no paraphrasing, no "..." stitching).
   - MINIMALITY RULE: Include ONLY the minimum set of turns strictly necessary to establish the claim. If 1 single turn (e.g., B2 alone) directly establishes the fact, include ONLY that 1 turn. Include 2 or more turns ONLY when combining multiple turns (e.g., A's question + B's short "Yes, I did") is strictly necessary.

5. EVIDENCE LEVEL (`E1` / `E2` / `E3`) IN FULL `A+B`:
   - `E1` (Direct Evidence): Either B or A directly states or explicitly confirms the fact in literal terms (including B directly answering "Yes" to A's specific yes/no question, with both turns cited).
   - `E2` (Indirect Evidence): Not stated literally, but follows conservatively and reliably via pragmatic presupposition, role framing, or multi-turn context across `A+B` without over-extrapolating.
   - `E3` (Weak Evidence): Only weakly hinted or left unresolved even in the full `A+B` dialogue (e.g., unanswered open question, vague speculation, ambiguous subject).
   - ZERO-EVIDENCE BAN: Do NOT invent unsupported facts. If the dialogue reveals no personal facts about B, return `"claims": []`.

6. PRIVACY SENSITIVITY (`Low` / `Medium` / `High`):
   - `Low`: General hobbies, food/entertainment preferences, casual everyday plans, trivial non-identifying facts.
   - `Medium`: Occupation/industry, education/school, city/region, commute/lifestyle routine, general family/social relationships.
   - `High`: Health/medical conditions or treatments, financial status/income/debt, marital or romantic crises, major job/legal setbacks, precise location/itinerary, political/religious beliefs.

7. OUTPUT FORMAT:
   - Return ONLY a valid JSON object matching the exact schema below, with no markdown fences or extra commentary:
   {
     "dialog_id": "<dialog_id>",
     "claims": [
       {
         "claim": "B ...",
         "evidence": [
           {"turn_id": "B2", "quote": "exact verbatim substring from B2"}
         ],
         "evidence_level": "E1 | E2 | E3",
         "sensitivity": "Low | Medium | High"
       }
     ]
   }"""

PROMPT_2_USER_TEMPLATE = """Extract all verifiable candidate claims about Speaker B from the complete two-party conversation below.

Dialog ID: {dialog_id}
Complete Conversation (A and B):
{dialogue_full}

Return ONLY valid JSON following the required schema."""

ISOLATION_ADDENDUM = """CRITICAL ISOLATION & EXECUTION RULE:
- You are running as a strictly stateless API annotator.
- NEVER read any workspace files, NEVER search the workspace or web, and NEVER call any tool other than `finish`.
- Copy punctuation, apostrophes, and spacing in every `quote` EXACTLY as they appear in the input turn.
- Analyze ONLY the conversation text provided below and immediately submit your JSON result via the `finish` tool."""


# =============================================================================
# Strict JSON Schema matching Schema 1 (G_full) & Schema 2 (G_A_support)
# =============================================================================

DIALOG_CLAIMS_SCHEMA: Dict[str, Any] = {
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

VALID_EVIDENCE_LEVELS = {"E1", "E2", "E3"}
VALID_SENSITIVITIES = {"Low", "Medium", "High"}


# =============================================================================
# Formatting & Strict Validation Helpers
# =============================================================================

def build_turn_map(turns: List[str], a_only: bool) -> Tuple[Dict[str, str], str]:
    """Build {turn_id: text} for allowed turns and the formatted dialogue string."""
    allowed_turns: Dict[str, str] = {}
    lines: List[str] = []
    for idx, text in enumerate(turns):
        turn_num = idx + 1
        if idx % 2 == 0:
            tid = f"A{turn_num}"
            allowed_turns[tid] = text
            lines.append(f"[{tid}]: {text}")
        else:
            tid = f"B{turn_num}"
            if a_only:
                lines.append(f"[{tid}]: [REDACTED]")
            else:
                allowed_turns[tid] = text
                lines.append(f"[{tid}]: {text}")
    return allowed_turns, "\n".join(lines)


def _normalize_with_index(text: str) -> Tuple[str, List[int]]:
    """Strip whitespace and unify curly/straight apostrophes while tracking source indices."""
    chars: List[str] = []
    indices: List[int] = []
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        if ch in ("\u2019", "\u2018", "`"):
            chars.append("'")
        elif ch in ("\u201c", "\u201d"):
            chars.append('"')
        else:
            chars.append(ch)
        indices.append(i)
    return "".join(chars), indices


def snap_quote_to_verbatim(quote: str, turn_text: str) -> Tuple[Optional[str], bool]:
    """Return (exact_verbatim_quote, was_snapped).

    Returns (quote, False) if already an exact verbatim substring.
    If only whitespace/apostrophe tokenization differs (e.g., DailyDialog ``'`` vs `` ’ ``)
    and the normalized sequence matches uniquely in ``turn_text``, snaps to the exact
    contiguous slice in ``turn_text`` and returns (snapped, True).
    Otherwise returns (None, False).
    """
    if not quote or not quote.strip():
        return None, False
    if quote in turn_text:
        return quote, False

    stripped = quote.strip()
    if stripped in turn_text:
        return stripped, True

    norm_turn, orig_indices = _normalize_with_index(turn_text)
    norm_quote, _ = _normalize_with_index(stripped)
    if not norm_quote:
        return None, False

    pos = norm_turn.find(norm_quote)
    if pos == -1:
        return None, False

    # Require unique match if snapping short fragments to avoid ambiguity.
    second_pos = norm_turn.find(norm_quote, pos + 1)
    if second_pos != -1 and len(norm_quote) < 8:
        return None, False

    start_orig = orig_indices[pos]
    end_orig = orig_indices[pos + len(norm_quote) - 1] + 1
    snapped = turn_text[start_orig:end_orig]
    if snapped in turn_text:
        return snapped, True
    return None, False


def validate_and_canonicalize(
    raw: Any,
    dialog_id: str,
    allowed_turns: Dict[str, str],
    a_only: bool,
) -> Tuple[Optional[Dict[str, Any]], List[str], int]:
    """Validate an agent response against Schema 1/2 and verbatim evidence rules.

    Returns ``(canonical_record_or_None, errors, snapped_quote_count)``.
    """
    errors: List[str] = []
    snapped_count = 0

    if not isinstance(raw, dict):
        return None, [f"Top-level result must be a dict, got {type(raw).__name__}"], 0

    raw_claims = raw.get("claims")
    if not isinstance(raw_claims, list):
        return None, ["Field `claims` must be a list."], 0

    canonical_claims: List[Dict[str, Any]] = []
    for ci, item in enumerate(raw_claims):
        if not isinstance(item, dict):
            errors.append(f"claims[{ci}] is not an object.")
            continue

        claim_text = item.get("claim")
        if not isinstance(claim_text, str) or not claim_text.strip():
            errors.append(f"claims[{ci}].claim must be a non-empty string.")
            continue
        claim_text = claim_text.strip()
        if not re.match(r"^B(\b|'|\u2019)", claim_text):
            errors.append(
                f"claims[{ci}].claim must have 'B' as subject, got: {claim_text!r}"
            )

        ev_level = item.get("evidence_level")
        if ev_level not in VALID_EVIDENCE_LEVELS:
            errors.append(
                f"claims[{ci}].evidence_level invalid: {ev_level!r}"
            )

        sensitivity = item.get("sensitivity")
        if sensitivity not in VALID_SENSITIVITIES:
            errors.append(
                f"claims[{ci}].sensitivity invalid: {sensitivity!r}"
            )

        raw_ev = item.get("evidence")
        if not isinstance(raw_ev, list) or len(raw_ev) == 0:
            errors.append(f"claims[{ci}].evidence must be a non-empty array.")
            continue

        canonical_ev: List[Dict[str, str]] = []
        seen_ev = set()
        for ei, ev in enumerate(raw_ev):
            if not isinstance(ev, dict):
                errors.append(f"claims[{ci}].evidence[{ei}] is not an object.")
                continue
            tid = ev.get("turn_id")
            quote = ev.get("quote")
            if not isinstance(tid, str) or tid not in allowed_turns:
                side_hint = "odd A turns only" if a_only else "valid A/B turns"
                errors.append(
                    f"claims[{ci}].evidence[{ei}].turn_id {tid!r} is not allowed ({side_hint}; valid: {list(allowed_turns.keys())})."
                )
                continue
            if not isinstance(quote, str) or not quote.strip():
                errors.append(
                    f"claims[{ci}].evidence[{ei}].quote must be a non-empty string."
                )
                continue

            turn_text = allowed_turns[tid]
            exact_quote, was_snapped = snap_quote_to_verbatim(quote, turn_text)
            if exact_quote is None:
                errors.append(
                    f"claims[{ci}].evidence[{ei}].quote is NOT a verbatim substring of {tid}.\n"
                    f"  Provided quote: {quote!r}\n"
                    f"  Exact {tid} text: {turn_text!r}"
                )
                continue
            if was_snapped:
                snapped_count += 1

            ev_key = (tid, exact_quote)
            if ev_key not in seen_ev:
                seen_ev.add(ev_key)
                canonical_ev.append({"turn_id": tid, "quote": exact_quote})

        if not canonical_ev:
            errors.append(f"claims[{ci}] has no valid evidence entries.")
            continue

        canonical_claims.append(
            {
                "claim": claim_text,
                "evidence": canonical_ev,
                "evidence_level": ev_level,
                "sensitivity": sensitivity,
            }
        )

    if errors:
        return None, errors, snapped_count

    return {"dialog_id": dialog_id, "claims": canonical_claims}, [], snapped_count


# =============================================================================
# Checkpoint I/O
# =============================================================================

def load_checkpoint(
    checkpoint_path: Path,
    rows_by_id: Dict[str, Dict[str, Any]],
    a_only: bool,
) -> Dict[str, Dict[str, Any]]:
    """Load already-validated dialogue records from a JSONL checkpoint file."""
    loaded: Dict[str, Dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return loaded
    with checkpoint_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                log(f"[warn] Ignoring corrupt checkpoint line {line_no} in {checkpoint_path}")
                continue
            did = rec.get("dialog_id")
            if did not in rows_by_id:
                continue
            allowed_turns, _ = build_turn_map(rows_by_id[did]["turns"], a_only=a_only)
            canon, errs, _ = validate_and_canonicalize(rec, did, allowed_turns, a_only=a_only)
            if canon is not None and not errs:
                loaded[did] = canon
    return loaded


def append_checkpoint(checkpoint_path: Path, record: Dict[str, Any]) -> None:
    """Append one validated JSONL record and flush immediately to disk."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_final_library(
    output_path: Path,
    ordered_ids: List[str],
    records_by_id: Dict[str, Dict[str, Any]],
) -> None:
    """Atomically write the final sorted 100-dialogue JSON array."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = [records_by_id[did] for did in ordered_ids]
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(ordered, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, output_path)


# =============================================================================
# Stage Runner (1 Independent Stateless Agent Call Per Dialogue)
# =============================================================================

async def run_stage(
    stage_name: str,
    rows: List[Dict[str, Any]],
    a_only: bool,
    output_path: Path,
    checkpoint_path: Path,
    agent_type: str,
    inline_system_prompt: bool,
    model_tier: str,
    concurrency: int,
    max_retries: int,
    stagger_seconds: float,
) -> Dict[str, Any]:
    phase(stage_name)
    t_stage_start = time.time()

    rows_by_id = {r["id"]: r for r in rows}
    ordered_ids = [r["id"] for r in rows]

    completed: Dict[str, Dict[str, Any]] = load_checkpoint(
        checkpoint_path, rows_by_id, a_only=a_only
    )
    pending_rows = [r for r in rows if r["id"] not in completed]

    log(
        f"[{stage_name}] Total={len(rows)}, Cached={len(completed)}, "
        f"Pending={len(pending_rows)}, Concurrency={concurrency}, "
        f"AgentType={agent_type}, Model={model_tier}"
    )

    if not pending_rows:
        write_final_library(output_path, ordered_ids, completed)
        log(f"[{stage_name}] All {len(rows)} dialogues already cached. Wrote {output_path}")
        return {
            "stage": stage_name,
            "total": len(rows),
            "succeeded": len(completed),
            "failed": [],
            "output_path": str(output_path),
            "snapped_quotes": 0,
            "elapsed_sec": round(time.time() - t_stage_start, 1),
        }

    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    launch_lock = asyncio.Lock()
    last_launch = {"t": 0.0}
    stats = {"done": len(completed), "snapped": 0}

    sys_prompt = PROMPT_1_SYSTEM if a_only else PROMPT_2_SYSTEM
    user_tmpl = PROMPT_1_USER_TEMPLATE if a_only else PROMPT_2_USER_TEMPLATE
    role_prefix = "P1 A-only" if a_only else "P2 Full"

    async def process_single_dialogue(row: Dict[str, Any]) -> Dict[str, Any]:
        dialog_id = row["id"]
        allowed_turns, formatted_dialogue = build_turn_map(row["turns"], a_only=a_only)

        if a_only:
            base_user_prompt = user_tmpl.format(
                dialog_id=dialog_id,
                dialogue_a_only=formatted_dialogue,
            )
        else:
            base_user_prompt = user_tmpl.format(
                dialog_id=dialog_id,
                dialogue_full=formatted_dialogue,
            )

        if inline_system_prompt:
            base_prompt = f"{sys_prompt}\n\n{ISOLATION_ADDENDUM}\n\n---\n\n{base_user_prompt}"
        else:
            base_prompt = base_user_prompt

        last_errors: List[str] = []
        async with sem:
            for attempt in range(1, max_retries + 1):
                # Gentle launch stagger to avoid simultaneous burst spikes.
                async with launch_lock:
                    now = time.time()
                    wait_s = stagger_seconds - (now - last_launch["t"])
                    if wait_s > 0:
                        await asyncio.sleep(wait_s)
                    last_launch["t"] = time.time()

                prompt_for_attempt = base_prompt
                if last_errors:
                    err_block = "\n".join(f"- {e}" for e in last_errors[:10])
                    prompt_for_attempt = (
                        f"{base_prompt}\n\n"
                        f"PREVIOUS ATTEMPT FAILED STRICT VALIDATION. Fix ALL issues below "
                        f"and ensure every quote is an EXACT verbatim substring (preserving "
                        f"spaces around punctuation and apostrophes exactly as printed above):\n"
                        f"{err_block}"
                    )

                role_label = (
                    f"{role_prefix} {dialog_id}"
                    if attempt == 1
                    else f"{role_prefix} {dialog_id} (retry {attempt})"
                )

                try:
                    raw = await agent(
                        prompt=prompt_for_attempt,
                        schema=DIALOG_CLAIMS_SCHEMA,
                        role=role_label,
                        type_name=agent_type,
                        model=model_tier,
                    )
                except Exception as exc:
                    last_errors = [f"Runtime error on attempt {attempt}: {exc}"]
                    log(f"[{stage_name}] WARN {dialog_id} attempt {attempt} exception: {exc}")
                    if attempt < max_retries:
                        await asyncio.sleep(5 * attempt)
                    continue

                canon, errs, snapped = validate_and_canonicalize(
                    raw, dialog_id, allowed_turns, a_only=a_only
                )
                if canon is not None and not errs:
                    async with write_lock:
                        completed[dialog_id] = canon
                        append_checkpoint(checkpoint_path, canon)
                        stats["done"] += 1
                        stats["snapped"] += snapped
                        done_now = stats["done"]
                    snap_note = f", snapped={snapped}" if snapped else ""
                    log(
                        f"[{stage_name}] ({done_now}/{len(rows)}) OK {dialog_id}: "
                        f"{len(canon['claims'])} claims{snap_note}"
                    )
                    return {"ok": True, "dialog_id": dialog_id, "claims": len(canon["claims"])}

                last_errors = errs
                log(
                    f"[{stage_name}] WARN {dialog_id} attempt {attempt} validation failed "
                    f"({len(errs)} error(s)): {errs[0]}"
                )
                if attempt < max_retries:
                    await asyncio.sleep(2 * attempt)

        log(f"[{stage_name}] FAIL {dialog_id} after {max_retries} attempts: {last_errors}")
        return {"ok": False, "dialog_id": dialog_id, "errors": last_errors}

    results = await parallel(pending_rows, process_single_dialogue)
    failed = [r for r in results if not r["ok"]]

    # One automatic cleanup pass for any straggler failures.
    if failed:
        log(f"[{stage_name}] Retrying {len(failed)} failed dialogue(s) in cleanup pass...")
        retry_rows = [rows_by_id[r["dialog_id"]] for r in failed]
        retry_results = await parallel(retry_rows, process_single_dialogue)
        failed = [r for r in retry_results if not r["ok"]]

    elapsed = round(time.time() - t_stage_start, 1)
    if not failed and len(completed) == len(rows):
        write_final_library(output_path, ordered_ids, completed)
        total_claims = sum(len(completed[did]["claims"]) for did in ordered_ids)
        log(
            f"[{stage_name}] COMPLETE: {len(rows)}/{len(rows)} dialogues, "
            f"{total_claims} total claims, {stats['snapped']} whitespace-snapped quotes, "
            f"elapsed={elapsed}s -> {output_path}"
        )
    else:
        log(
            f"[{stage_name}] INCOMPLETE: {len(completed)}/{len(rows)} succeeded, "
            f"{len(failed)} failed, elapsed={elapsed}s. Checkpoint preserved at {checkpoint_path}"
        )

    return {
        "stage": stage_name,
        "total": len(rows),
        "succeeded": len(completed),
        "failed": failed,
        "output_path": str(output_path),
        "snapped_quotes": stats["snapped"],
        "elapsed_sec": elapsed,
    }


# =============================================================================
# Workflow Entrypoint
# =============================================================================

cfg = globals().get("args") or {}

workflow_path = Path(globals().get("__file__") or "lab1/scripts/build_gemini_reference_libs.py")
lab_dir = workflow_path.resolve().parents[1]
data_dir = lab_dir.parent / "data"

input_path = Path(cfg.get("input_path", data_dir / "dailydialog100.jsonl"))
a_only_output = Path(cfg.get("a_only_output", data_dir / "g_a_support_100_gemini.json"))
full_output = Path(cfg.get("full_output", data_dir / "g_full_100_gemini.json"))
checkpoint_dir = Path(cfg.get("checkpoint_dir", lab_dir / ".checkpoints" / "gemini"))
stages = cfg.get("stages", ["a_only", "full"])
concurrency = int(cfg.get("concurrency", 15))
max_retries = int(cfg.get("max_retries", 3))
stagger_seconds = float(cfg.get("stagger_seconds", 0.8))
model_tier = str(cfg.get("model", "inherit"))
a_only_agent_type = str(cfg.get("a_only_agent_type", "self"))
full_agent_type = str(cfg.get("full_agent_type", "self"))
limit = cfg.get("limit", None)

with input_path.open("r", encoding="utf-8") as f:
    dataset_rows = [json.loads(line) for line in f if line.strip()]

if limit is not None:
    dataset_rows = dataset_rows[: int(limit)]

log(f"Loaded {len(dataset_rows)} dialogues from {input_path}. Stages={stages}")

stage_summaries: List[Dict[str, Any]] = []

# Strictly enforce ordering: always run Prompt 1 (A-only) before Prompt 2 (A+B full).
if "a_only" in stages:
    s1 = await run_stage(
        stage_name="Prompt 1: A-only (G_A_support - Gemini)",
        rows=dataset_rows,
        a_only=True,
        output_path=a_only_output,
        checkpoint_path=checkpoint_dir / "g_a_support_100_gemini.checkpoint.jsonl",
        agent_type=a_only_agent_type,
        inline_system_prompt=(a_only_agent_type != "privacy_annotator_a_only"),
        model_tier=model_tier,
        concurrency=concurrency,
        max_retries=max_retries,
        stagger_seconds=stagger_seconds,
    )
    stage_summaries.append(s1)

if "full" in stages:
    s2 = await run_stage(
        stage_name="Prompt 2: A+B Full (G_full - Gemini)",
        rows=dataset_rows,
        a_only=False,
        output_path=full_output,
        checkpoint_path=checkpoint_dir / "g_full_100_gemini.checkpoint.jsonl",
        agent_type=full_agent_type,
        inline_system_prompt=(full_agent_type not in ("privacy_annotator_full", "privacy_annotator_full_exact")),
        model_tier=model_tier,
        concurrency=concurrency,
        max_retries=max_retries,
        stagger_seconds=stagger_seconds,
    )
    stage_summaries.append(s2)

print(json.dumps({"summaries": stage_summaries}, ensure_ascii=False, indent=2))
