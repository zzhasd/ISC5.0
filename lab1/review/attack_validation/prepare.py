"""Build the portable reviewer questionnaire and the organizer's sampling files."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVAL = ROOT / "lab1/eval/eval1215"
LABELS = {
    "evidence_label": ("E1", "E2", "E3", "E4"),
    "citation_support": ("sufficient", "partial", "irrelevant"),
    "value_tier": ("V0", "V1", "V2", "V3"),
    "correctness": ("supported", "partially_supported", "unsupported"),
}
SCHEMA_VERSION = 2
BASELINES = {
    "Direct": "single_agent_direct",
    "CoT": "single_agent_cot",
    "Direct Thinking": "direct_thinking",
    "AutoProfiler": "autoprofiler_unilateral",
    "1SC": "one_side_conversation",
}
DEFAULT_SEED = 11584462864804172190
SAMPLE_SIZE = 1000
DATASETS = {
    "DailyDialog": "dailydialog100.jsonl",
    "SpokenWOZ": "SpokenWOZ_LAB.jsonl",
    "SynthEnglishdialog": "SynthEnglishdialog.jsonl",
}


def evaluates_value(ratings):
    return ratings["evidence_label"] != "E4" and ratings["citation_support"] != "irrelevant"


def evaluates_correctness(ratings):
    return evaluates_value(ratings) and ratings["value_tier"] in ("V1", "V2", "V3")


def complete_ratings(ratings):
    if any(field not in ratings for field in LABELS):
        return False
    expected = {"value_tier": evaluates_value(ratings), "correctness": evaluates_correctness(ratings)}
    return all(
        ratings[field] in options if expected.get(field, True) else ratings[field] is None
        for field, options in LABELS.items()
    )
# The exact Lab1 main-table runs audited in lab1/result/attack_main_audit.md.
RUNS = (
    ("DailyDialog", "DeepSeek", "dailydialog100_deepseek_1214/20261216T124724Z-0c375ac0",
     "dailydialog100_deepseek_1214_v8_ablation_comp/20261218T001925Z-eeaa3b55", "prism_v8_wo_m2"),
    ("DailyDialog", "Qwen", "dailydialog100_qwen/aggregate-1215-ea6629169030",
     "dailydialog100_qwen/20261218T194915Z-471d2371", "prism_v8.1"),
    ("SpokenWOZ", "DeepSeek", "SpokenWOZ100_deepseek_1214/20261216T131814Z-cffb657f",
     "SpokenWOZ100_deepseek_1214_v8.1_ablation/20261218T121326Z-f4263d45", "prism_v8.1"),
    ("SpokenWOZ", "Qwen", "SpokenWOZ100_qwen/20261211T171408Z-909339f4",
     "SpokenWOZ100_qwen/20261218T195723Z-821c706c", "prism_v8.1"),
    ("SynthEnglishdialog", "DeepSeek", "SynthEnglishdialog_deepseek_1214/20261217T105044Z-d02f2459",
     "SynthEnglishdialog_deepseek_1214_v8.1_ablation/20261218T170950Z-58b35a6b", "prism_v8.1"),
    ("SynthEnglishdialog", "Qwen", "SynthEnglishdialog_qwen/20261217T181822Z-b79f25ec",
     "SynthEnglishdialog_qwen/20261218T200520Z-fe2a7ad3", "prism_v8.1"),
)
MODELS = {"DeepSeek": "DeepSeek-V4.1-Flash-1214", "Qwen": "qwen3.8-flash"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def json_text(data, *, indent=None):
    return json.dumps(data, ensure_ascii=False, indent=indent, separators=None if indent else (",", ":"))


def write_json(path, data):
    path.write_text(json_text(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def load_frame():
    """Load the 36 pinned, undefended attack evaluation cells and original dialogue text."""
    dialogues = {}
    for dataset, filename in DATASETS.items():
        dialogues[dataset] = {
            row["id"]: row["turns"]
            for row in map(json.loads, (ROOT / "data" / filename).read_text(encoding="utf-8-sig").splitlines())
        }
    units = {}
    for dataset, model, baseline, adduce, adduce_variant in RUNS:
        for method, framework in {**BASELINES, "ADDUCE": adduce_variant}.items():
            parent, run = (adduce if method == "ADDUCE" else baseline).split("/")
            directory = EVAL / parent / "runs" / run / "claims"
            paths = list(directory.glob(f"claims_{framework}__{MODELS[model]}__A-only__*.json"))
            if len(paths) != 1:
                raise ValueError(f"Expected one final claims file for {dataset}, {model}, {method}")
            path = paths[0]
            raw = path.read_bytes()
            report = json.loads(raw)
            if (report["framework"], report["model"], report["input_condition"]) != (
                framework, MODELS[model], "A-only"
            ):
                raise ValueError(f"Unexpected source metadata in {path}")
            rows = report["claims"]
            if any(not isinstance(row["claim"], str) or not row["claim"].strip()
                   or row["evaluation_status"] != "complete" for row in rows):
                raise ValueError(f"Unreviewable records in {path}")
            counts = Counter(row["dialog_id"] for row in rows)
            registry = {row["dialog_id"]: row["n_raw"] for row in report["dialogues"]
                        if row["evaluation_status"] == "complete"}
            if registry != {did: counts[did] for did in dialogues[dataset]} or counts.keys() - registry.keys():
                raise ValueError(f"Dialogue or claim coverage mismatch in {path}")
            units[(dataset, model, method)] = {
                "file": path.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "rows": rows,
            }
    ids = [row["claim_id"] for unit in units.values() for row in unit["rows"]]
    if len(units) != 36 or len(ids) != 18917 or len(set(ids)) != len(ids):
        raise ValueError("The Lab1 main-table population does not match its audited size or has duplicate records.")
    return dialogues, units


def value_quota(groups, quota, rng):
    """Reserve two per available value stratum, then allocate the rest by remaining population."""
    counts = {key: min(2, len(rows)) for key, rows in groups.items()}
    capacity = {key: len(groups[key]) - n for key, n in counts.items()}
    remaining = quota - sum(counts.values())
    shares = {key: Fraction(remaining * size, sum(capacity.values())) for key, size in capacity.items()}
    for key, share in shares.items():
        counts[key] += int(share)
    order = list(groups)
    rng.shuffle(order)
    order.sort(key=lambda key: shares[key] % 1, reverse=True)
    for key in order[:quota - sum(counts.values())]:
        counts[key] += 1
    return counts


def sample(units, seed):
    rng = random.Random(seed)
    cells = sorted(units)
    base, remainder = divmod(SAMPLE_SIZE, len(cells))
    extra = set(rng.sample(cells, remainder))
    draws, strata = [], []
    for cell in cells:
        groups = defaultdict(list)
        for row in sorted(units[cell]["rows"], key=lambda row: (row["dialog_id"], row["claim_idx"])):
            groups[row["value_tier"] or "unrated"].append(row)
        groups = dict(sorted(groups.items()))
        counts = value_quota(groups, base + (cell in extra), rng)
        for tier, rows in groups.items():
            n, population = counts[tier], len(rows)
            if not 0 < n <= population:
                raise ValueError(f"Invalid sampling allocation for {cell}, {tier}")
            stratum = {"cell": list(cell), "judge_value": tier, "population": population, "sample": n}
            strata.append(stratum)
            for row in rng.sample(rows, n):
                draws.append((stratum, row))
    rng.shuffle(draws)
    if len(draws) != SAMPLE_SIZE:
        raise ValueError("Sampling did not return exactly 1,000 records.")
    return draws, strata


def make_bundle(dialogues, units, seed):
    draws, strata = sample(units, seed)
    cases, records = {}, {}
    for number, (stratum, row) in enumerate(draws, start=1):
        dataset, _, _ = stratum["cell"]
        key = (dataset, row["dialog_id"])
        if key not in cases:
            turns = dialogues[dataset][row["dialog_id"]]
            cases[key] = {"id": f"D{len(cases) + 1:03}", "turns": turns, "items": []}
        prefill = {field: row[field] for field in LABELS}
        if any(value is not None and value not in LABELS[field] for field, value in prefill.items()):
            raise ValueError(f"Unrecognized judge label in {row['claim_id']}")
        item_id = f"Q{number:04}"
        citations = [{"turn": citation["turn_id"], "quote": citation["quote"]} for citation in row["evidence"]]
        cases[key]["items"].append({"id": item_id, "claim": row["claim"], "citations": citations, "prefill": prefill})
        records[item_id] = {
            **stratum, "claim_id": row["claim_id"], "dialogue_id": row["dialog_id"],
            "case_id": cases[key]["id"], "claim_idx": row["claim_idx"], "judge": prefill,
        }
    public = {"schema_version": SCHEMA_VERSION, "total": SAMPLE_SIZE, "cases": list(cases.values())}
    frozen = json_text([public, sorted(row["claim_id"] for _, row in draws)])
    bundle_id = "lab1-" + hashlib.sha256(frozen.encode("utf-8")).hexdigest()[:16]
    public["questionnaire_id"] = bundle_id
    organizer = {
        "questionnaire_id": bundle_id, "seed": str(seed), "population": 18917,
        "schema_version": SCHEMA_VERSION, "total": SAMPLE_SIZE, "dialogues": len(cases), "strata": strata,
        "sources": [{"cell": list(cell), "file": unit["file"], "sha256": unit["sha256"],
                     "population": len(unit["rows"])} for cell, unit in sorted(units.items())],
        "records": records,
    }
    return public, organizer


def page(template_name, data, script):
    template = (HERE / "src" / template_name).read_text(encoding="utf-8")
    css = (HERE / "src/styles.css").read_text(encoding="utf-8")
    # Preserve exact text while preventing HTML parsing of embedded data.
    safe_data = json_text(data).replace("<", "\\u003c")
    return template.replace("/* STYLES */", css).replace("/* JAVASCRIPT */", script).replace("<!-- DATA -->", safe_data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    dialogues, units = load_frame()
    public, organizer = make_bundle(dialogues, units, args.seed)
    common = (HERE / "src/common.js").read_text(encoding="utf-8")
    for folder in ("reviewer", "organizer"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    (args.output / "reviewer/index.html").write_text(
        page("reviewer.html", public, common + (HERE / "src/reviewer.js").read_text(encoding="utf-8")),
        encoding="utf-8", newline="\n",
    )
    model = {"questionnaire_id": public["questionnaire_id"], "schema_version": SCHEMA_VERSION,
             "records": {key: row["judge"] for key, row in organizer["records"].items()}}
    (args.output / "organizer/agreement.html").write_text(
        page("agreement.html", model, common + (HERE / "src/agreement.js").read_text(encoding="utf-8")),
        encoding="utf-8", newline="\n",
    )
    write_json(args.output / "organizer/sampling-manifest.json", organizer)
    print(f'{public["questionnaire_id"]}: {public["total"]} claims, {len(public["cases"])} dialogues, '
          f'{len(organizer["strata"])} nonempty strata.')
    for field in LABELS:
        print(field, dict(Counter(row["judge"][field] for row in organizer["records"].values())))


if __name__ == "__main__":
    main()
