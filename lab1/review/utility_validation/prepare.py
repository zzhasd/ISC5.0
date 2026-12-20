"""Freeze a reproducible stratified sample of Lab 2 GPT utility judgments."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UTILITY = ROOT / "lab2/outputs/utility"
# One OS-random draw, fixed before sampling. Do not change during data collection.
DEFAULT_SEED = 459529848431223072
SAMPLE_SIZE = 500
SCHEMA = 1
SOURCES = {
    "dailydialog100_deepseek_1214_8_Algorithm": ("DailyDialog", "DeepSeek-V4.1-Flash-1214"),
    "dailydialog100_qwen_1214_8_Algorithm": ("DailyDialog", "qwen3.8-flash"),
    "SynthEnglishdialog_deepseek_1214_8_Algorithm": ("SynthEnglishdialog", "DeepSeek-V4.1-Flash-1214"),
}
METHODS = ("fgaa", "pragmatic-mincut-v5", "rupta", "trace-only", "x-defense", "x-defense-v2", "zero-shot")
CONTROLS = {"no-defense", "delete-all"}
LABELS = {
    "unit_retention": ["RETAINED", "GENERALIZED", "LOST"],
    "turn_faithfulness": ["FAITHFUL", "MINOR_DRIFT", "DISTORTED"],
    "act": ["PRESERVED", "WEAKENED", "BROKEN"],
    "fluency_coherence": ["FLUENT", "AWKWARD", "DISFLUENT"],
}
TURN_FIELDS = list(LABELS)[1:]
ZERO_PRIORITY = ("DISFLUENT", "DISTORTED", "BROKEN", "LOST")


def encode(obj, pretty=False):
    return json.dumps(obj, ensure_ascii=False, indent=2 if pretty else None,
                      separators=None if pretty else (",", ":"))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def index(rows, key):
    mapping = {key(row): row for row in rows}
    if len(mapping) != len(rows):
        raise ValueError("Duplicate source identifiers")
    return mapping


def read_source(folder):
    directory = UTILITY / folder
    raw = (directory / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if (manifest["state"], manifest["protocol_version"], manifest["judge"]["model"]) != (
            "complete", "utility-v4", "gpt-6.2-sol"):
        raise ValueError(f"Unexpected utility run in {folder}")
    hashes = {"manifest.json": digest(raw)}

    def rows(name, hash_name):
        data = (directory / name).read_bytes()
        hashes[name] = digest(data)
        if hashes[name] != manifest[hash_name]:
            raise ValueError(f"Source fingerprint changed in {folder}/{name}")
        return [json.loads(line) for line in data.splitlines()]

    refs = index(rows("reference_units.jsonl", "reference_hash"), lambda r: r["dialog_id"])
    cases = index(rows("cases.jsonl", "cases_hash"), lambda c: (c["method"], c["dialog_id"]))
    judgments = index(rows("judgments.jsonl", "judgments_hash"),
                      lambda r: (r.get("method"), r["dialog_id"], r["stage"]))
    dataset, model = SOURCES[folder]
    expected = {(m, d) for m in manifest["candidates"] for d in manifest["dialog_ids"]}
    if (cases.keys() != expected or refs.keys() != set(manifest["dialog_ids"]) or
            {m.removesuffix("_1214") for m in manifest["candidates"]} != set(METHODS) | CONTROLS):
        raise ValueError(f"Method or dialogue coverage mismatch in {folder}")

    result, counts = defaultdict(list), Counter()
    for (raw_method, did), case in sorted(cases.items()):
        method = raw_method.removesuffix("_1214")
        changed = case["changed_turn_ids"]
        before, after = case["original_a"], case["rewritten_a"]
        if changed != [t for t in case["a_turn_ids"] if after[t].strip() and
                       before[t].strip() != after[t].strip()]:
            raise ValueError("Changed turn list does not match case text")
        nb = judgments[raw_method, did, "step2_nbif"]
        da = judgments[raw_method, did, "step3_dafc"]
        if method in CONTROLS:
            if changed or any(r["status"] != "identity_short_circuit" for r in (nb, da)):
                raise ValueError("A control contains real ratings")
            counts[method + "_control_turns"] += len(case["a_turn_ids"])
            continue
        if manifest["candidates"][raw_method]["defense_model"] != model:
            raise ValueError(f"Model mismatch for {raw_method} in {folder}")
        counts["unchanged"] += len(case["unchanged_turn_ids"])
        counts["empty"] += len(case["empty_turn_ids"])
        counts["changed"] += len(changed)
        if not changed:
            continue
        if any(j["status"] not in ("judged", "cache_hit", "shared_request") for j in (nb, da)):
            raise ValueError(f"Missing GPT judgment for {did}/{raw_method}")

        unit_labels = index(nb["response"]["unit_retention"], lambda u: u["unit_id"])
        faith = index(nb["response"]["turn_faithfulness"], lambda f: f["turn_id"])
        turns = index(da["response"]["turns"], lambda t: t["turn_id"])
        units = index(refs[did]["units"], lambda u: u["unit_id"])
        if units.keys() != unit_labels.keys() or faith.keys() != turns.keys() or turns.keys() != set(changed):
            raise ValueError(f"Misaligned GPT IDs for {did}/{raw_method}")
        for tid in changed:
            linked = [u for u in units.values() if u["turn_id"] == tid]
            if not linked:
                counts["changed_without_unit"] += 1
                continue
            if any(not u["quote"] or u["quote"] not in before[tid] for u in linked):
                raise ValueError(f"Ungrounded reference unit at {did}/{tid}")
            ratings = {
                "unit_retention": {f"U{i}": unit_labels[u["unit_id"]]["label"]
                                   for i, u in enumerate(linked, 1)},
                "turn_faithfulness": faith[tid]["label"],
                "act": turns[tid]["act"],
                "fluency_coherence": turns[tid]["fluency_coherence"],
            }
            if any(v not in LABELS[k] for k, values in observed(ratings).items() for v in values):
                raise ValueError(f"Invalid raw label at {did}/{tid}")
            result[method].append({"case": case, "turn_id": tid, "units": linked, "judge": ratings})
            counts["eligible"] += 1
            counts["eligible_units"] += len(linked)

    return result, {
        "path": directory.relative_to(ROOT).as_posix(), "sha256": hashes, "run_id": manifest["run_id"],
        "dataset": dataset, "model": model, "judge": manifest["judge"]["model"],
        "protocol": manifest["protocol_version"], "counts": dict(counts),
    }


def observed(judge):
    return {"unit_retention": list(judge["unit_retention"].values()),
            **{field: [judge[field]] for field in TURN_FIELDS}}


def label_counts(rows):
    counts = {key: Counter() for key in LABELS}
    for row in rows:
        for field, values in observed(row["judge"]).items():
            counts[field].update(values)
    return {field: {v: counts[field][v] for v in labels} for field, labels in LABELS.items()}


def stratum(judge):
    # Use the lowest retention grade only for stratification, never as a rating.
    low = max(judge["unit_retention"].values(), key=LABELS["unit_retention"].index)
    pattern = (low, *(judge[field] for field in TURN_FIELDS))
    # Pool sparse zero-grade intersections into four disjoint strata, rarest first.
    return next((label for label in ZERO_PRIORITY if label in pattern), "/".join(pattern))


def cell_quotas(rng):
    # 21 cells of 24 minus 4, in different methods and balanced across runs.
    top = (SAMPLE_SIZE + len(SOURCES) * len(METHODS) - 1) // (len(SOURCES) * len(METHODS))
    quotas = {(source, method): top for source in SOURCES for method in METHODS}
    runs = list(SOURCES)
    rng.shuffle(runs)
    for i, method in enumerate(rng.sample(METHODS, sum(quotas.values()) - SAMPLE_SIZE)):
        quotas[runs[i % len(runs)], method] -= 1
    return quotas


def allocate(groups, quota, rng):
    # One per nonempty stratum, then Hamilton apportionment by remaining size.
    spare = quota - len(groups)
    capacity = sum(len(group) - 1 for group in groups.values())
    if not 0 <= spare <= capacity:
        raise ValueError("Impossible stratum quota")
    if not spare:
        return dict.fromkeys(groups, 1)
    parts = {key: divmod(spare * (len(group) - 1), capacity) for key, group in groups.items()}
    counts = {key: 1 + part[0] for key, part in parts.items()}
    order = sorted(groups)
    rng.shuffle(order)
    order.sort(key=lambda k: parts[k][1], reverse=True)
    for key in order[:quota - sum(counts.values())]:
        counts[key] += 1
    return counts


def sample(seed):
    rng = random.Random(seed)
    quotas = cell_quotas(rng)
    sources, cells, strata, draws = {}, [], {}, []
    for source in SOURCES:
        frame, sources[source] = read_source(source)
        for method in METHODS:
            rows = frame[method]
            groups = defaultdict(list)
            for row in rows:
                groups[stratum(row["judge"])].append(row)
            counts = allocate(groups, quotas[source, method], rng)
            chosen = []
            for key in sorted(groups):
                n, size = counts[key], len(groups[key])
                sid = f"S{len(strata) + 1:03}"
                strata[sid] = {"source": source, "method": method, "pattern": key, "population": size,
                               "sample": n, "weight": size / n}
                taken = rng.sample(groups[key], n)
                chosen.extend(taken)
                draws.extend((source, sid, row) for row in taken)
            population, sampled = label_counts(rows), label_counts(chosen)
            for field in LABELS:
                if any(population[field][v] and not sampled[field][v] for v in LABELS[field]):
                    raise ValueError(f"Unrepresented grade in {source}/{method}/{field}")
            cells.append({"source": source, "method": method, "population": len(rows), "sample": len(chosen),
                          "population_labels": population, "sample_labels": sampled})
    if len(draws) != SAMPLE_SIZE:
        raise ValueError("Wrong sample size")
    rng.shuffle(draws)
    return draws, sources, cells, strata


def changes(before, after):
    """Token-level changes as exact text, retaining punctuation and whitespace."""
    tokens = [re.findall(r"\s+|\w+|[^\s\w]", text) for text in (before, after)]
    matcher = SequenceMatcher(None, *tokens, autojunk=False)
    parts = [[], []]
    for tag, a, b, c, d in matcher.get_opcodes():
        for side, (start, end) in enumerate(((a, b), (c, d))):
            if start < end:
                parts[side].append(["".join(tokens[side][start:end]), tag != "equal"])
    return parts


def make_bundle(seed=DEFAULT_SEED):
    draws, sources, cells, strata = sample(seed)
    records, items, contexts, context_ids = {}, [], [], {}
    for number, (source, sid, row) in enumerate(draws, 1):
        case, tid, units = row["case"], row["turn_id"], row["units"]
        key = source, case["method"], case["dialog_id"]
        if key not in context_ids:
            context_ids[key] = len(contexts)
            contexts.append([[k, case["original_a"][k], case["rewritten_a"][k]]
                             for k in sorted(case["original_a"], key=lambda t: int(t[1:]))])
        qid = f"Q{number:03}"
        items.append({
            "id": qid, "turn_id": tid, "context": context_ids[key],
            "changes": changes(case["original_a"][tid], case["rewritten_a"][tid]),
            "units": [{"id": f"U{i}", "unit": u["unit"], "quote": u["quote"]} for i, u in enumerate(units, 1)],
            "prefill": row["judge"],
        })
        records[qid] = {
            "stratum": sid, "source": source, "method": case["method"], "dialog_id": case["dialog_id"],
            "turn_id": tid, "unit_ids": {f"U{i}": u["unit_id"] for i, u in enumerate(units, 1)},
            "judge": row["judge"],
        }
    public = {"schema_version": SCHEMA, "page_size": 5, "labels": LABELS, "items": items, "contexts": contexts}
    qid = "utility-" + digest(encode([public, records]).encode("utf-8"))[:16]
    public["questionnaire_id"] = qid
    organizer = {
        "schema_version": SCHEMA, "questionnaire_id": qid, "seed": str(seed),
        "population": sum(cell["population"] for cell in cells), "total": len(draws),
        "sample_labels": label_counts(records.values()), "zero_priority": ZERO_PRIORITY,
        "sources": sources, "cells": cells, "strata": strata, "records": records,
    }
    return public, organizer


def render(name, data, path):
    def read(filename):
        return (HERE / "src" / filename).read_text(encoding="utf-8")

    script = read("common.js") + "\n" + read(name + ".js")
    html = read(name + ".html").replace("/* CSS */", read("styles.css")).replace("/* JS */", script)
    # No part of the source dialogues is interpreted as HTML or JavaScript.
    html = html.replace("<!-- DATA -->", encode(data).replace("<", "\\u003c"))
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(html, encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    public, organizer = make_bundle(args.seed)
    render("reviewer", public, args.output / "reviewer/index.html")
    model = {key: public[key] for key in ("schema_version", "questionnaire_id", "labels")}
    model["records"] = {item["id"]: item["prefill"] for item in public["items"]}
    render("agreement", model, args.output / "organizer/agreement.html")
    (args.output / "organizer/sampling-manifest.json").write_text(
        encode(organizer, pretty=True) + "\n", encoding="utf-8", newline="\n")
    print(public["questionnaire_id"], organizer["total"], "of", organizer["population"],
          "in", len(organizer["strata"]), "strata")
    print(organizer["sample_labels"])


if __name__ == "__main__":
    main()
