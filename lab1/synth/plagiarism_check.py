"""Stage 4 Gate 5: Internal diversity, anti-cliche, and cross-lingual plagiarism screening."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import rules


REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _char_ngrams(text: str, n: int) -> set[str]:
    clean = re.sub(r"\s+", "", text)
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def _ngram_counter(text: str, ns: tuple[int, ...] = (2, 3, 4)) -> Counter[str]:
    clean = re.sub(r"\s+", "", text)
    c: Counter[str] = Counter()
    for n in ns:
        if len(clean) >= n:
            for i in range(len(clean) - n + 1):
                c[clean[i : i + n]] += 1
    return c


def _tfidf_cosine_matrix(texts: list[str]) -> list[list[float]]:
    n_docs = len(texts)
    if n_docs == 0:
        return []
    doc_tf = [_ngram_counter(t) for t in texts]
    df: Counter[str] = Counter()
    for tf in doc_tf:
        for term in tf:
            df[term] += 1
    vecs: list[dict[str, float]] = []
    norms: list[float] = []
    for tf in doc_tf:
        v: dict[str, float] = {}
        sq = 0.0
        for term, cnt in tf.items():
            idf = math.log((n_docs + 1.0) / (df[term] + 1.0)) + 1.0
            w = (1.0 + math.log(cnt)) * idf
            v[term] = w
            sq += w * w
        vecs.append(v)
        norms.append(math.sqrt(sq) if sq > 0 else 1.0)

    mat = [[0.0] * n_docs for _ in range(n_docs)]
    for i in range(n_docs):
        mat[i][i] = 1.0
        vi = vecs[i]
        for j in range(i + 1, n_docs):
            vj = vecs[j]
            if len(vi) > len(vj):
                vi_s, vj_l = vj, vi
            else:
                vi_s, vj_l = vi, vj
            dot = sum(w * vj_l[t] for t, w in vi_s.items() if t in vj_l)
            sim = dot / (norms[i] * norms[j])
            mat[i][j] = sim
            mat[j][i] = sim
    return mat


def _jaccard_4gram(a: str, b: str) -> float:
    sa = _char_ngrams(a, 4)
    sb = _char_ngrams(b, 4)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _normalize_template(s: str) -> str:
    # Strip punctuation and digits to cluster opening/closing templates
    return re.sub(r"[\W\d_]+", "", s)[:12]


def run_gate5(
    input_dir: Path,
    *,
    specs_file: str = "pilot20_specs.jsonl",
    backend: str = "lexical",
) -> dict[str, Any]:
    blacklists = rules.load_blacklists()
    specs = {r["cand_id"]: r for r in _load_jsonl(input_dir / specs_file)}
    dialogues = _load_jsonl(input_dir / "checkpoints" / "dialogues.jsonl")
    gates = {r["cand_id"]: r for r in _load_jsonl(input_dir / "checkpoints" / "gates.jsonl")}

    cand_ids = [d["cand_id"] for d in dialogues]
    full_texts = ["\n".join(d["turns"]) for d in dialogues]
    cos_mat = _tfidf_cosine_matrix(full_texts)

    max_internal_cos: dict[str, float] = {}
    max_internal_jac: dict[str, float] = {}
    high_sim_pairs: list[dict[str, Any]] = []

    for i in range(len(dialogues)):
        best_c = 0.0
        best_j = 0.0
        for j in range(len(dialogues)):
            if i == j:
                continue
            c = cos_mat[i][j]
            jac = _jaccard_4gram(full_texts[i], full_texts[j])
            if c > best_c:
                best_c = c
            if jac > best_j:
                best_j = jac
            if i < j and (c >= 0.82 or jac >= 0.25):
                high_sim_pairs.append(
                    {"a": cand_ids[i], "b": cand_ids[j], "cosine": round(c, 4), "jaccard4": round(jac, 4)}
                )
        max_internal_cos[cand_ids[i]] = round(best_c, 4)
        max_internal_jac[cand_ids[i]] = round(best_j, 4)

    # Opening / closing clustering
    open_clusters = Counter(_normalize_template(d["turns"][0]) for d in dialogues if d["turns"])
    close_clusters = Counter(_normalize_template(d["turns"][-1]) for d in dialogues if d["turns"])

    # Person name & city frequency
    person_counts: Counter[str] = Counter()
    city_counts: Counter[str] = Counter()
    for cid in cand_ids:
        sp = specs.get(cid, {})
        if sp.get("city"):
            city_counts[sp["city"]] += 1
        if sp.get("b_persona_name"):
            person_counts[sp["b_persona_name"]] += 1
        if sp.get("track") == "TrackA_social" and sp.get("a_persona_name"):
            person_counts[sp["a_persona_name"]] += 1

    # AI cliche & English plagiarism marker scan
    ai_cliche_dialogs: dict[str, list[str]] = {}
    plag_marker_dialogs: dict[str, list[str]] = {}
    for d, txt in zip(dialogues, full_texts):
        cid = d["cand_id"]
        c_hits = rules.detect_ai_cliches(txt, blacklists)
        if c_hits:
            ai_cliche_dialogs[cid] = c_hits
        p_hits = rules.detect_plagiarism_markers(txt, blacklists)
        if p_hits:
            plag_marker_dialogs[cid] = p_hits

    # Optional cross-lingual embedding check if bge-m3 requested and available
    cross_sim_note = "lexical_markers_and_llm_audit_only (install FlagEmbedding/sentence-transformers + BAAI/bge-m3 for full dense cross-lingual vectors)"
    max_cross_sim_by_id: dict[str, float | None] = {cid: None for cid in cand_ids}
    if backend == "bge-m3":
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            model = SentenceTransformer("BAAI/bge-m3")
            dd_rows = _load_jsonl(REPO_ROOT / "data" / "dailydialog.jsonl")
            sw_rows = _load_jsonl(REPO_ROOT / "data" / "SpokenWOZ_LAB.jsonl")
            ref_texts = ["\n".join(r["turns"]) for r in (dd_rows + sw_rows)]
            emb_zh = model.encode(full_texts, normalize_embeddings=True, show_progress_bar=False)
            emb_ref = model.encode(ref_texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
            sims = emb_zh @ emb_ref.T
            for idx, cid in enumerate(cand_ids):
                max_cross_sim_by_id[cid] = round(float(sims[idx].max()), 4)
            cross_sim_note = f"bge-m3 checked against {len(ref_texts)} English reference dialogues"
        except Exception as exc:
            cross_sim_note = f"bge-m3 unavailable ({exc}); fell back to lexical_markers"

    per_dialog: dict[str, Any] = {}
    for d in dialogues:
        cid = d["cand_id"]
        g_rec = gates.get(cid, {})
        llm_plag = bool(g_rec.get("gate23_llm", {}).get("suspected_plagiarism", False))
        cross_val = max_cross_sim_by_id[cid]
        g5_reasons: list[str] = []
        if max_internal_cos[cid] >= 0.82:
            g5_reasons.append(f"internal_cos_ge_0.82:{max_internal_cos[cid]}")
        if max_internal_jac[cid] >= 0.25:
            g5_reasons.append(f"internal_jac4_ge_0.25:{max_internal_jac[cid]}")
        if cid in plag_marker_dialogs:
            g5_reasons.append(f"plagiarism_markers:{plag_marker_dialogs[cid]}")
        if llm_plag:
            g5_reasons.append("llm_suspected_plagiarism")
        if cross_val is not None and cross_val >= 0.78:
            g5_reasons.append(f"bge_m3_cross_sim_ge_0.78:{cross_val}")

        per_dialog[cid] = {
            "passed_gate5": len(g5_reasons) == 0,
            "reasons": g5_reasons,
            "max_internal_cos": max_internal_cos[cid],
            "max_internal_jac4": max_internal_jac[cid],
            "max_cross_sim": cross_val,
            "ai_cliches": ai_cliche_dialogs.get(cid, []),
        }

    report = {
        "total_dialogues": len(dialogues),
        "gate5_passed_count": sum(1 for v in per_dialog.values() if v["passed_gate5"]),
        "max_internal_cos_overall": max(max_internal_cos.values(), default=0.0),
        "max_internal_jac4_overall": max(max_internal_jac.values(), default=0.0),
        "high_sim_pairs": high_sim_pairs,
        "max_opening_template_freq": max(open_clusters.values(), default=0),
        "max_closing_template_freq": max(close_clusters.values(), default=0),
        "max_person_name_freq": max(person_counts.values(), default=0),
        "max_city_ratio": round(max(city_counts.values(), default=0) / max(1, len(dialogues)), 4),
        "ai_cliche_rate": round(len(ai_cliche_dialogs) / max(1, len(dialogues)), 4),
        "ai_cliche_dialogs": ai_cliche_dialogs,
        "plagiarism_marker_dialogs": plag_marker_dialogs,
        "cross_sim_backend": cross_sim_note,
        "per_dialog": per_dialog,
    }
    out_path = input_dir / "gate5_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_dialog"}, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gate 5 diversity & anti-plagiarism check.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--specs-file", default="pilot20_specs.jsonl")
    parser.add_argument("--backend", choices=("lexical", "bge-m3"), default="lexical")
    args = parser.parse_args()
    run_gate5(args.input_dir, specs_file=args.specs_file, backend=args.backend)


if __name__ == "__main__":
    main()
