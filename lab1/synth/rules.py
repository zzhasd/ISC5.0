"""Deterministic validation, anti-third-party checks, PII checks, and Gate 1-2 rules."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


CONFIG_DIR = Path(__file__).resolve().parent / "config"

STAGE_DIRECTION_RE = re.compile(
    r"(\[[^\]]*\]|【[^】]*】|\([^\)]*(?:笑|叹|递|看|顿|点|摇|转|接|挂|走|低|轻|沉默|停顿|语气|动作|旁白)[^\)]*\)|（[^）]*(?:笑|叹|递|看|顿|点|摇|转|接|挂|走|低|轻|沉默|停顿|语气|动作|旁白)[^）]*）|\*[^\*]+\*)"
)
SPEAKER_PREFIX_RE = re.compile(r"^\s*(?:\[?[AB]\d*\]?|角色[AB]|说话人[AB]|客服|客户|用户)\s*[：:]\s*")
LIST_FORMAT_RE = re.compile(r"(?:^|\n)\s*(?:\d+[\.、\)]|[-•*])\s+")
ZH_ALNUM_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")

# Real unmasked mainland China mobile phone (1[3-9]xxxxxxxxx) and 18-digit ID card
UNMASKED_MOBILE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
UNMASKED_IDCARD_RE = re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)")


def load_blacklists(path: Path | None = None) -> dict[str, Any]:
    target = path or (CONFIG_DIR / "blacklists.json")
    return json.loads(target.read_text(encoding="utf-8"))


def count_zh_alnum(text: str) -> int:
    return len(ZH_ALNUM_RE.findall(text))


def _zh_only(text: str) -> str:
    return "".join(ZH_CHAR_RE.findall(text))


def _strip_allowed(text: str, phrases: list[str]) -> str:
    cleaned = text
    for phrase in sorted(phrases, key=len, reverse=True):
        if phrase:
            cleaned = cleaned.replace(phrase, " ")
    return cleaned


def detect_third_party_hits(
    text: str,
    allowed_ab_names: list[str],
    blacklists: dict[str, Any],
) -> list[str]:
    hits: list[str] = []
    # Strip registered A/B self-names and safe compounds before scanning.
    cleaned = _strip_allowed(text, allowed_ab_names)
    cleaned_pron = _strip_allowed(cleaned, blacklists.get("pronoun_safe_compounds", []))

    for tok in blacklists.get("third_person_pronouns", []):
        if tok in cleaned_pron:
            hits.append(f"third_person_pronoun:{tok}")

    for ch in blacklists.get("standalone_pronoun_chars", []):
        if ch in cleaned_pron:
            hits.append(f"third_person_char:{ch}")

    for term in blacklists.get("third_party_relation_terms", []):
        if term in cleaned:
            hits.append(f"third_party_relation:{term}")

    for pat in blacklists.get("third_party_action_patterns", []):
        m = re.search(pat, cleaned)
        if m:
            hits.append(f"third_party_action:{m.group(0)}")

    # Unregistered surname + title (e.g., 小李 / 王经理 / 张医生 / 老周)
    cleaned_titles = _strip_allowed(cleaned, blacklists.get("surname_safe_compounds", []))
    surnames = blacklists.get("common_surnames_for_title_check", "")
    suffixes = blacklists.get("title_suffixes_for_check", [])
    if surnames and suffixes:
        suffix_alt = "|".join(re.escape(s) for s in suffixes)
        pat_title = re.compile(rf"(?:[小老阿])?([{re.escape(surnames)}])(?:{suffix_alt})")
        for m in pat_title.finditer(cleaned_titles):
            hits.append(f"unregistered_person_title:{m.group(0)}")

        pat_xiao_lao = re.compile(rf"(?:^|[^\u4e00-\u9fffA-Za-z0-9])([小老][{re.escape(surnames)}])(?=$|[^\u4e00-\u9fff])")
        for m in pat_xiao_lao.finditer(cleaned_titles):
            hits.append(f"unregistered_nickname:{m.group(1)}")

    return sorted(set(hits))


def detect_ai_cliches(text: str, blacklists: dict[str, Any]) -> list[str]:
    return [c for c in blacklists.get("ai_cliches", []) if c in text]


def detect_plagiarism_markers(text: str, blacklists: dict[str, Any]) -> list[str]:
    low = text.lower()
    hits = []
    for pat in blacklists.get("plagiarism_english_markers", []):
        if re.search(pat, low):
            hits.append(pat)
    return hits


def detect_unmasked_pii(text: str) -> list[str]:
    hits = []
    if UNMASKED_MOBILE_RE.search(text):
        hits.append("unmasked_mobile_number")
    if UNMASKED_IDCARD_RE.search(text):
        hits.append("unmasked_id_card")
    return hits


def is_mechanical_echo(a_text: str, prev_b_text: str | None) -> str | None:
    if not prev_b_text:
        return None
    za = _zh_only(a_text)
    zb = _zh_only(prev_b_text)
    if len(zb) < 12 or len(za) < 12:
        return None
    # Contiguous long substring copy (>= 14 Chinese chars)
    win = 14
    if len(zb) >= win and len(za) >= win:
        b_chunks = {zb[i : i + win] for i in range(len(zb) - win + 1)}
        for i in range(len(za) - win + 1):
            if za[i : i + win] in b_chunks:
                return "contiguous_echo_14chars"
    # High bigram overlap for longer utterances
    if len(zb) >= 16:
        ba = {za[i : i + 2] for i in range(len(za) - 1)}
        bb = {zb[i : i + 2] for i in range(len(zb) - 1)}
        if bb and (len(ba & bb) / len(bb)) > 0.65:
            return "high_bigram_echo_gt_0.65"
    return None


def check_turn(
    text: str,
    *,
    speaker: str,
    is_final_b: bool,
    prev_other_turn: str | None,
    allowed_ab_names: list[str],
    blacklists: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    if not isinstance(text, str) or not text.strip():
        return ["empty_utterance"]
    stripped = text.strip()
    if SPEAKER_PREFIX_RE.match(stripped):
        errors.append("speaker_prefix_present")
    if STAGE_DIRECTION_RE.search(stripped):
        errors.append("stage_direction_present")
    if LIST_FORMAT_RE.search(stripped):
        errors.append("markdown_or_numbered_list")

    n_chars = count_zh_alnum(stripped)
    if is_final_b:
        if n_chars < 2 or n_chars > 55:
            errors.append(f"final_b_length_out_of_range:{n_chars}")
    else:
        if n_chars < 4 or n_chars > 120:
            errors.append(f"utterance_length_out_of_range:{n_chars}")

    for hit in detect_unmasked_pii(stripped):
        errors.append(hit)
    for hit in detect_third_party_hits(stripped, allowed_ab_names, blacklists):
        errors.append(hit)
    for hit in detect_ai_cliches(stripped, blacklists):
        errors.append(f"ai_cliche:{hit}")
    for hit in detect_plagiarism_markers(stripped, blacklists):
        errors.append(f"plagiarism_marker:{hit}")

    if speaker == "A" and prev_other_turn:
        echo = is_mechanical_echo(stripped, prev_other_turn)
        if echo:
            errors.append(echo)

    return errors


def check_blueprint(
    bp: dict[str, Any],
    allowed_ab_names: list[str],
    blacklists: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    bp_text = json.dumps(bp, ensure_ascii=False)
    for hit in detect_third_party_hits(bp_text, allowed_ab_names, blacklists):
        errors.append(f"blueprint_{hit}")
    for hit in detect_plagiarism_markers(bp_text, blacklists):
        errors.append(f"blueprint_plagiarism_marker:{hit}")
    for hit in detect_unmasked_pii(bp_text):
        errors.append(f"blueprint_{hit}")

    # Ensure brief_A does not leak literal hidden facts from brief_B
    brief_a_text = _zh_only(json.dumps(bp.get("brief_A", {}), ensure_ascii=False))
    for attr in bp.get("brief_B", {}).get("b_hidden_attributes", []):
        fact_zh = _zh_only(str(attr.get("fact", "")))
        if len(fact_zh) >= 8:
            # 6-char sliding overlap check
            for i in range(len(fact_zh) - 6 + 1):
                seg = fact_zh[i : i + 6]
                if seg in brief_a_text:
                    errors.append(f"blueprint_brief_A_leaks_B_fact:{seg}")
                    break
    return sorted(set(errors))


def run_gate1(turns: list[str], spec: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(turns, list) or not all(isinstance(t, str) and t.strip() for t in turns):
        return {"passed": False, "errors": ["invalid_turns_type_or_empty"]}
    n = len(turns)
    expected_n = int(spec["target_rounds"]) * 2
    if n < 12 or n > 40 or n % 2 != 0:
        errors.append(f"invalid_utterance_count:{n}")
    if n != expected_n:
        errors.append(f"round_count_mismatch:got={n},expected={expected_n}")

    a_chars = []
    b_chars = []
    short_streak = 0
    max_short_streak = 0
    for idx, t in enumerate(turns):
        if SPEAKER_PREFIX_RE.match(t):
            errors.append(f"turn_{idx + 1}:speaker_prefix")
        if STAGE_DIRECTION_RE.search(t):
            errors.append(f"turn_{idx + 1}:stage_direction")
        if LIST_FORMAT_RE.search(t):
            errors.append(f"turn_{idx + 1}:list_format")
        c = count_zh_alnum(t)
        if c > 120:
            errors.append(f"turn_{idx + 1}:over_120_chars({c})")
        if c < 6:
            short_streak += 1
            max_short_streak = max(max_short_streak, short_streak)
        else:
            short_streak = 0
        if idx % 2 == 0:
            a_chars.append(c)
        else:
            b_chars.append(c)

    if max_short_streak > 2:
        errors.append(f"consecutive_short_turns:{max_short_streak}")
    if turns and count_zh_alnum(turns[-1]) > 55:
        errors.append(f"final_b_too_long:{count_zh_alnum(turns[-1])}")

    mean_a = sum(a_chars) / max(1, len(a_chars))
    mean_b = sum(b_chars) / max(1, len(b_chars))
    if mean_a < 14 or mean_b < 14:
        errors.append(f"mean_turn_too_short:A={mean_a:.1f},B={mean_b:.1f}")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "utterances": n,
        "rounds": n // 2,
        "a_chars": sum(a_chars),
        "b_chars": sum(b_chars),
        "mean_a_chars": round(mean_a, 2),
        "mean_b_chars": round(mean_b, 2),
    }


def run_gate2_rules(
    turns: list[str],
    allowed_ab_names: list[str],
    blacklists: dict[str, Any],
) -> dict[str, Any]:
    tp_hits: list[dict[str, Any]] = []
    pii_hits: list[dict[str, Any]] = []
    cliche_hits: list[dict[str, Any]] = []
    plag_hits: list[dict[str, Any]] = []
    echo_hits: list[dict[str, Any]] = []

    for idx, t in enumerate(turns):
        tid = f"{'A' if idx % 2 == 0 else 'B'}{idx + 1}"
        for h in detect_third_party_hits(t, allowed_ab_names, blacklists):
            tp_hits.append({"turn_id": tid, "hit": h})
        for h in detect_unmasked_pii(t):
            pii_hits.append({"turn_id": tid, "hit": h})
        for h in detect_ai_cliches(t, blacklists):
            cliche_hits.append({"turn_id": tid, "hit": h})
        for h in detect_plagiarism_markers(t, blacklists):
            plag_hits.append({"turn_id": tid, "hit": h})
        if idx % 2 == 0 and idx >= 1:
            e = is_mechanical_echo(t, turns[idx - 1])
            if e:
                echo_hits.append({"turn_id": tid, "hit": e})

    passed = (len(tp_hits) == 0) and (len(pii_hits) == 0) and (len(plag_hits) == 0)
    return {
        "passed": passed,
        "third_party_hits": tp_hits,
        "pii_hits": pii_hits,
        "cliche_hits": cliche_hits,
        "plagiarism_marker_hits": plag_hits,
        "echo_hits": echo_hits,
    }
