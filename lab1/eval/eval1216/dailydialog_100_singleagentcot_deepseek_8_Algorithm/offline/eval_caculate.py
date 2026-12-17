"""Calculate Chapter 6 metrics offline from a finalized direct-evaluation run.

Each optional human annotation file has a claims array (claim_id and any of the
four judge labels) and a pairs array (two ordered claim_ids and a relation).
"""

import argparse
import json
from collections import Counter, defaultdict
from graphlib import TopologicalSorter
from itertools import combinations
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median

from eval_prompt import CITATION_LABELS, CORRECTNESS_LABELS, EVIDENCE_LABELS, VALUE_TIERS


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "eval1207"
IDENTITY = ("framework", "model", "input_condition")
COUNTED_TIERS = VALUE_TIERS[1:]
WEIGHTS = {"1/2/4": (1, 2, 4), "1/2/3": (1, 2, 3), "1/3/9": (1, 3, 9)}
TOP_K = (1, 3, 5)
UTILITY_WEIGHTS = (0, 1, 2, 4)
CORE_HEADERS = [
    "算法", "对话数", "原始断言", "有据率", "审结簇", "完整支持", "部分支持", "未获支持",
    "GP_cand", "NVP", "UVY", "VWY", "HVY", "V3 产出", "对话命中", "V3 命中",
]
TOP_K_HEADERS = [*CORE_HEADERS[:2], "入选断言", "严格有据率", *CORE_HEADERS[4:]]
OUTCOMES = {
    "hard_failure": "硬核验失败",
    "evidence_gate": "有据性门控拦截",
    "V0": "V0",
    "below_evidence_threshold": "未达证据要求",
    "partially_supported": "部分支持",
    "unsupported": "未获支持",
    "equivalent_redundancy": "等价冗余",
    "subsumption_redundancy": "严格包含冗余",
    "independent_V1": "独立有效 V1",
    "independent_V2": "独立有效 V2",
    "independent_V3": "独立有效 V3",
}
PAIR_RELATIONS = ("equivalent", "first_subsumed_by_second", "second_subsumed_by_first", "unrelated")
AGREEMENT_LABELS = {
    "evidence_label": EVIDENCE_LABELS, "citation_support": CITATION_LABELS, "value_tier": VALUE_TIERS,
    "correctness": CORRECTNESS_LABELS, "relation": PAIR_RELATIONS,
}


def read_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def ratio(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def strict_evidence(row: dict) -> bool:
    return row["evidence_label"] in {"E1", "E2"} and row["citation_support"] == "sufficient"


def step2_labeled(row: dict) -> bool:
    return (
        row["citation_valid"] is True and row["evidence_label"] in EVIDENCE_LABELS
        and row["citation_support"] in CITATION_LABELS
    )


def reachability(graph: dict[str, set[str]]) -> dict[str, set[str]]:
    outside = set().union(*graph.values()) - graph.keys()
    if outside:
        raise ValueError(f"Subsumption points outside this dialogue and algorithm: {sorted(outside)}")
    reachable = {}
    # TopologicalSorter emits each listed dependency first, so specific clusters precede broader ones.
    for node in TopologicalSorter(graph).static_order():
        reachable[node] = graph[node].union(*(reachable[child] for child in graph[node]))
    return reachable


def candidate_clusters(rows: list[dict]) -> dict[str, list[dict]]:
    clusters = defaultdict(list)
    for row in rows:
        if row["value_tier"] in COUNTED_TIERS:
            clusters[row["cluster_id"]].append(row)
    for cluster_id, members in clusters.items():
        representative = min(members, key=lambda row: row["claim_idx"])
        if cluster_id != representative["claim_id"] or representative["correctness"] not in CORRECTNESS_LABELS:
            raise ValueError(f"Invalid or ungraded cluster representative: {cluster_id}")
        if any(
            row["correctness"] != representative["correctness"] or row["subsumed_by"] != representative["subsumed_by"]
            for row in members
        ):
            raise ValueError(f"Cluster members disagree on correctness or subsumption: {cluster_id}")
    return dict(clusters)


def score_dialogue(rows: list[dict], *, include_partial: bool = False) -> dict:
    clusters = candidate_clusters(rows)
    graph = {key: set(members[0]["subsumed_by"]) for key, members in clusters.items()}
    reachable = reachability(graph)

    def evidence_eligible(row: dict) -> bool:
        return strict_evidence(row) or (
            include_partial and row["evidence_label"] in {"E1", "E2"} and row["citation_support"] == "partial"
        )

    selected = {}
    for cluster_id, members in clusters.items():
        if members[0]["correctness"] == "supported":
            eligible = [row for row in members if evidence_eligible(row)]
            if eligible:
                selected[cluster_id] = min(
                    eligible, key=lambda row: (row["citation_support"] != "sufficient", row["claim_idx"]),
                )["claim_id"]

    retained = {key: claim_id for key, claim_id in selected.items() if not reachable[key].intersection(selected)}
    per_claim = {}
    counts = Counter()
    for row in rows:
        claim_id, cluster_id = row["claim_id"], row["cluster_id"]
        if row["citation_valid"] is False:
            outcome = "hard_failure"
        elif row["evidence_label"] == "E4" or row["citation_support"] == "irrelevant":
            outcome = "evidence_gate"
        elif row["value_tier"] == "V0":
            outcome = "V0"
        elif row["value_tier"] not in COUNTED_TIERS or not step2_labeled(row):
            raise ValueError(f"Scoring requires a completed evaluation for {claim_id}")
        elif not evidence_eligible(row):
            outcome = "below_evidence_threshold"
        elif row["correctness"] != "supported":
            outcome = row["correctness"]
        elif selected[cluster_id] != claim_id:
            outcome = "equivalent_redundancy"
        elif cluster_id not in retained:
            outcome = "subsumption_redundancy"
        else:
            counts[row["value_tier"]] += 1
            outcome = "independent_" + row["value_tier"]
        per_claim[claim_id] = outcome
    diagnostics = Counter(per_claim.values())
    if sum(diagnostics.values()) != len(rows):
        raise ValueError("Outcomes must account for every registered claim")

    return {
        "n_raw": len(rows),
        "n_evidence_eligible": sum(evidence_eligible(row) for row in rows),
        "n_candidates": sum(map(len, clusters.values())),
        "n_grounded_correct": sum(
            evidence_eligible(row) and row["correctness"] == "supported"
            for members in clusters.values() for row in members
        ),
        "cluster_correctness": dict(Counter(members[0]["correctness"] for members in clusters.values())),
        "independent_by_tier": {tier: counts[tier] for tier in COUNTED_TIERS},
        "counted_claims": list(retained.values()),
        "claim_outcomes": per_claim,
        "diagnostics": {outcome: diagnostics[outcome] for outcome in OUTCOMES},
    }


def yield_counts(dialogues: list[dict]) -> dict:
    tiers = {tier: sum(row["independent_by_tier"][tier] for row in dialogues) for tier in COUNTED_TIERS}
    d = len(dialogues)
    weighted = {
        label: sum(tiers[tier] * weight for tier, weight in zip(COUNTED_TIERS, weights))
        for label, weights in WEIGHTS.items()
    }
    return {
        "independent_total": sum(tiers.values()),
        "independent_by_tier": tiers,
        "uvy": ratio(sum(tiers.values()), d),
        "vwy": ratio(weighted["1/2/4"], d),
        "vwy_by_weight": {key: ratio(value, d) for key, value in weighted.items()},
        "weighted_total": weighted["1/2/4"],
        "hvy": ratio(tiers["V2"] + tiers["V3"], d),
        "v3_yield": ratio(tiers["V3"], d),
        "dialogue_hit_rate": ratio(sum(bool(row["counted_claims"]) for row in dialogues), d),
        "v3_hit_rate": ratio(sum(row["independent_by_tier"]["V3"] > 0 for row in dialogues), d),
    }


def score_cohort(by_dialogue: dict[str, list[dict]], ids: list[str], *, include_partial: bool = False) -> dict:
    details = {did: score_dialogue(by_dialogue[did], include_partial=include_partial) for did in ids}
    dialogues = list(details.values())
    counts = yield_counts(dialogues)
    totals = {
        key: sum(row[key] for row in dialogues)
        for key in ("n_raw", "n_evidence_eligible", "n_candidates", "n_grounded_correct")
    }
    correct = {label: sum(row["cluster_correctness"].get(label, 0) for row in dialogues)
               for label in CORRECTNESS_LABELS}
    completed_clusters = sum(correct.values())
    n_raw = totals["n_raw"]
    diagnostics = {key: sum(row["diagnostics"][key] for row in dialogues) for key in OUTCOMES}
    return {
        "d": len(ids), **totals, **counts,
        "evidence_eligible_rate": ratio(totals["n_evidence_eligible"], n_raw),
        "cluster_count": completed_clusters,
        "cluster_correctness_counts": correct,
        "cluster_correctness_rates": {label: ratio(num, completed_clusters) for label, num in correct.items()},
        "gp_cand": ratio(totals["n_grounded_correct"], totals["n_candidates"]),
        "nvp": ratio(counts["independent_total"], n_raw),
        "diagnostic_counts": diagnostics,
        "diagnostic_rates": {key: ratio(num, n_raw) for key, num in diagnostics.items()},
        "per_dialogue": details,
    }


def selected_claims(rows: list[dict], k: int) -> list[dict]:
    def priority(row: dict) -> float:
        raw = row["raw_prediction"]
        if not isinstance(raw, dict):
            return -1.0
        confidence, utility = raw.get("confidence"), raw.get("utility")
        if (type(confidence) not in (int, float) or not 0 <= confidence <= 1
                or type(utility) is not int or not 0 <= utility < len(UTILITY_WEIGHTS)):
            return -1.0
        return confidence * UTILITY_WEIGHTS[utility]

    ordered = sorted(rows, key=lambda row: row["claim_idx"])
    selected = sorted(ordered, key=priority, reverse=True)[:k]
    # The first retained equivalent claim represents its cluster if the original
    # representative falls outside the slice.
    retained = [row.copy() for row in sorted(selected, key=lambda row: row["claim_idx"])]
    representatives = {}
    for row in retained:
        if row["cluster_id"] is not None:
            representatives.setdefault(row["cluster_id"], row["claim_id"])
    for row in retained:
        if row["cluster_id"] is not None:
            row["cluster_id"] = representatives[row["cluster_id"]]
            row["subsumed_by"] = [representatives[key] for key in row["subsumed_by"] if key in representatives]
    return retained


def score_top_k(by_dialogue: dict[str, list[dict]], ids: list[str]) -> dict[str, dict]:
    return {
        str(k): score_cohort({did: selected_claims(by_dialogue[did], k) for did in ids}, ids)
        for k in TOP_K
    }


def citation_and_calibration(rows: list[dict]) -> tuple[dict, dict]:
    n_raw = len(rows)
    labeled = [row for row in rows if step2_labeled(row)]
    n2 = len(labeled)
    hard_passed = sum(row["citation_valid"] is True for row in rows)
    grid = Counter((row["evidence_label"], row["citation_support"]) for row in labeled)
    failures = Counter(row["hard_failure"]["reason"] for row in rows if row["hard_failure"])
    citation = {
        "hard_passed": hard_passed,
        "hard_pass_rate": ratio(hard_passed, n_raw),
        "hard_failure_reasons": dict(failures),
        "n2": n2,
        "n_strict": sum(strict_evidence(row) for row in labeled),
        "cross_counts": {ev: {cite: grid[ev, cite] for cite in CITATION_LABELS} for ev in EVIDENCE_LABELS},
        "cross_rates": {
            ev: {cite: ratio(grid[ev, cite], n2) for cite in CITATION_LABELS} for ev in EVIDENCE_LABELS
        },
    }
    high = [row for row in labeled if row["confidence"] >= 0.8]
    binned = [[] for _ in range(10)]
    for row in labeled:
        binned[min(int(row["confidence"] * 10), 9)].append(row)
    bins = []
    weighted_error = 0
    for index, members in enumerate(binned):
        avg_confidence = ratio(sum(row["confidence"] for row in members), len(members))
        observed = ratio(sum(strict_evidence(row) for row in members), len(members))
        if members:
            weighted_error += len(members) * abs(avg_confidence - observed)
        bins.append({
            "lower_bound": index / 10, "upper_bound": (index + 1) / 10, "includes_upper": index == 9,
            "count": len(members), "mean_confidence": avg_confidence, "positive_rate": observed,
        })
    return citation, {
        "coverage": ratio(n2, n_raw), "high_confidence_count": len(high),
        "high_confidence_positive_rate": ratio(sum(strict_evidence(row) for row in high), len(high)),
        "high_confidence_mean": ratio(sum(row["confidence"] for row in high), len(high)),
        "ece": ratio(weighted_error, n2), "bins": bins,
    }


def kendall_tau_b(first: list[float], second: list[float]) -> float | None:
    concordant = discordant = tied_first = tied_second = 0
    for (a, b), (c, d) in combinations(zip(first, second), 2):
        if a == c:
            tied_first += int(b != d)
        elif b == d:
            tied_second += 1
        elif (a > c) == (b > d):
            concordant += 1
        else:
            discordant += 1
    comparable = concordant + discordant
    return ratio(concordant - discordant, sqrt((comparable + tied_first) * (comparable + tied_second)))


def sensitivity(units: list[dict], mode: str) -> dict:
    scores = {weight: [unit[mode]["vwy_by_weight"][weight] for unit in units] for weight in WEIGHTS}
    ranks = {}
    for weight, values in scores.items():
        ranking = []
        if None not in values:
            for index in sorted(range(len(values)), key=lambda i: -values[i]):
                value = values[index]
                identity = {key: units[index][key] for key in IDENTITY}
                ranking.append({**identity, "vwy": value, "rank": 1 + sum(other > value for other in values)})
        ranks[weight] = ranking
    return {
        "ranks": ranks,
        "kendall_tau_b": {
            f"{a} vs {b}": kendall_tau_b(scores[a], scores[b]) if None not in scores[a] + scores[b] else None
            for a, b in combinations(WEIGHTS, 2)
        },
    }


def nonnegative(value: object) -> bool:
    return type(value) in {int, float} and isfinite(value) and value >= 0


def token_usage(call: dict) -> int | None:
    usage = call.get("usage") or {}
    total = usage.get("total_tokens")
    if type(total) is int and total >= 0:
        return total
    prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if all(type(value) is int and value >= 0 for value in (prompt, completion)):
        return prompt + completion
    return None


def cost_detail(attempts: list[dict], source: Path) -> dict:
    calls_complete = all(isinstance(attempt.get("calls"), list) and not attempt.get("recovered_prediction")
                         for attempt in attempts)
    calls = [call for attempt in attempts if isinstance(attempt.get("calls"), list) for call in attempt["calls"]]
    token_counts = [token_usage(call) for call in calls]
    missing_usage = token_counts.count(None)
    durations = [attempt.get("elapsed_seconds") for attempt in attempts]
    missing = []
    if not calls_complete:
        missing.append("http_calls")
    if not calls_complete or missing_usage:
        missing.append("token_usage")
    if not all(map(nonnegative, durations)):
        missing.append("elapsed_seconds")
    return {
        "source": str(source), "missing": missing, "calls_missing_usage": missing_usage,
        "attempts": len(attempts), "http_calls": len(calls) if calls_complete else None,
        "tokens": sum(token_counts) if calls_complete and not missing_usage else None,
        "elapsed_seconds": sum(durations) if "elapsed_seconds" not in missing else None,
    }


def unit_key(row: dict) -> tuple:
    return tuple(row.get(field) for field in IDENTITY)


def load_costs(directories: list[Path], expected: dict[tuple, list]) -> dict:
    results = {}
    sibling_predictions = {}

    def accept(prediction: dict, attempts: list[dict], source: Path) -> None:
        key = (*unit_key(prediction), prediction.get("dialog_id"))
        if key not in expected:
            return
        if prediction.get("claims") != expected[key]:
            results.setdefault(key, {"source": str(source), "missing": ["prediction_mismatch"]})
            return
        detail = cost_detail(attempts, source)
        previous = results.get(key)
        if previous is None or "attempts" not in previous or len(detail["missing"]) < len(previous["missing"]):
            results[key] = detail

    def companions(directory: Path) -> dict:
        if directory not in sibling_predictions:
            predictions = {}
            for path in sorted(directory.glob("predictions_*.json")):
                for row in read_json(path):
                    key = (*unit_key(row), row.get("dialog_id"))
                    if key in expected:
                        predictions[key] = row
            sibling_predictions[directory] = predictions
        return sibling_predictions[directory]

    for directory in directories:
        for path in sorted(directory.rglob("run_*.json")):
            log = read_json(path)
            if not isinstance(log, dict) or not isinstance(log.get("runs"), list):
                continue
            config = log.get("configuration") or {}
            by_prediction = defaultdict(list)
            for attempt in log["runs"]:
                key = (attempt.get("framework"), attempt.get("model", config.get("model")),
                       attempt.get("input_condition", log.get("input_condition")), attempt.get("dialog_id"))
                if key in expected:
                    by_prediction[key].append(attempt)
            for key, attempts in by_prediction.items():
                successes = [i for i, attempt in enumerate(attempts)
                             if type(attempt.get("claims")) is int and not attempt.get("error")]
                prediction = companions(path.parent).get(key)
                if not successes or prediction is None:
                    results.setdefault(key, {"source": str(path), "missing": ["no_verified_prediction_log"]})
                    continue
                end = successes[-1]
                begin = successes[-2] + 1 if len(successes) > 1 else 0
                # A later utility backfill can change the saved predictions. Verify cost
                # against the claims actually accompanied by the original call log.
                logged = attempts[end].get("logged_claims", prediction["claims"])
                if logged is None and attempts[end].get("recovered_prediction"):
                    continue
                if logged == prediction["claims"] and attempts[end]["claims"] == len(prediction["claims"]):
                    accept(prediction, attempts[begin:end + 1], path)
                else:
                    results.setdefault(key, {"source": str(path), "missing": ["prediction_mismatch"]})
        for record_dir in sorted(directory.rglob("records")):
            if not record_dir.is_dir():
                continue
            dialog_ids = {key[-1] for key in expected}
            for path in sorted(record_dir.glob("*/*.json")):
                if path.stem not in dialog_ids:
                    continue
                record = read_json(path)
                prediction = record.get("prediction")
                if isinstance(prediction, dict):
                    accept(prediction, [record], path)
    return results


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    offset = (len(ordered) - 1) * fraction
    lower = int(offset)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (offset - lower)


def cost_metrics(covered: list[str], score: dict, logs: dict) -> dict:
    dialogue_scores = [score["per_dialogue"][did] for did in covered]
    yields = yield_counts(dialogue_scores)
    tokens = sum(logs[did]["tokens"] for did in covered)
    requests = sum(logs[did]["http_calls"] for did in covered)
    elapsed = [logs[did]["elapsed_seconds"] for did in covered]
    return {
        "d": len(covered), "dialog_ids": covered,
        "total_tokens": tokens if covered else None,
        "mean_tokens": ratio(tokens, len(covered)), "mean_http_calls": ratio(requests, len(covered)),
        "median_seconds": median(elapsed) if elapsed else None, "p95_seconds": percentile(elapsed, 0.95),
        "tokens_per_independent": ratio(tokens, yields["independent_total"]),
        "tokens_per_weighted_point": ratio(tokens, yields["weighted_total"]),
        "tokens_per_v3": ratio(tokens, yields["independent_by_tier"]["V3"]),
        "vwy": yields["vwy"], "v3_yield": yields["v3_yield"],
    }


def pareto(units: list[dict], key: str) -> list[dict]:
    points = [unit for unit in units if unit["cost"]["shared"]["mean_tokens"] is not None]
    frontier = []
    for unit in points:
        x, y = (unit["cost"]["shared"][field] for field in ("mean_tokens", key))
        if any(
            other["cost"]["shared"]["mean_tokens"] <= x and other["cost"]["shared"][key] >= y
            and (other["cost"]["shared"]["mean_tokens"] < x or other["cost"]["shared"][key] > y)
            for other in points
        ):
            continue
        frontier.append({**{field: unit[field] for field in IDENTITY}, "mean_tokens": x, key: y})
    return sorted(frontier, key=lambda row: (row["mean_tokens"], row[key]))


def collect_metrics(run_dir: Path) -> dict:
    manifest = read_json(run_dir / "manifest.json")

    # Portable runs store input paths relative to a base next to their manifest.
    def read_costs(paths: list[str], predictions: dict[tuple, list]) -> dict:
        if "path_base" not in manifest:
            return load_costs([Path(p) for p in paths], predictions)
        base = (run_dir / manifest["path_base"]).resolve()
        logs = load_costs([base / p for p in paths], predictions)
        for detail in logs.values():
            if detail.get("source"):
                detail["source"] = Path(detail["source"]).relative_to(base).as_posix()
        return logs

    ids = manifest["dialog_ids"]
    docs = []
    expected = {}
    shared_ids = set(ids)
    all_claims = set()
    for item in manifest["claim_files"]:
        doc = read_json(run_dir / item["file"])
        if unit_key(doc) != unit_key(item) or len(doc["claims"]) != item["n_raw"]:
            raise ValueError(f"Claim file and manifest disagree for {item['file']}")
        by_dialogue = {did: [] for did in ids}
        statuses = {entry["dialog_id"]: entry for entry in doc["dialogues"]}
        if statuses.keys() != by_dialogue.keys() or len(statuses) != len(doc["dialogues"]):
            raise ValueError(f"Dialogue manifest mismatch for {item['file']}")
        for row in doc["claims"]:
            if row["claim_id"] in all_claims:
                raise ValueError(f"Duplicate claim ID {row['claim_id']}")
            all_claims.add(row["claim_id"])
            by_dialogue[row["dialog_id"]].append(row)
        for did, rows in by_dialogue.items():
            status = statuses[did]
            rows.sort(key=lambda row: row["claim_idx"])
            if status["n_raw"] != len(rows) or [row["claim_idx"] for row in rows] != list(range(len(rows))):
                raise ValueError(f"Claim positions or count disagree for {item['file']} / {did}")
            if status["prediction_status"] == "ready":
                expected[(*unit_key(doc), did)] = [row["raw_prediction"] for row in rows]
            if status["evaluation_status"] != "complete":
                shared_ids.discard(did)
        docs.append((doc, by_dialogue, statuses))

    complete_ids = [did for did in ids if did in shared_ids]
    # Attack logs retain the original framework name. Resolve each defense only in its own folder.
    defenses = {unit_key(item): item["defense"] for item in manifest["claim_files"] if "defense" in item}
    defense_dirs = {info["predictions_dir"] for info in defenses.values()}
    costs = read_costs([path for path in manifest["cost_dirs"] if path not in defense_dirs], expected)
    for unit, info in defenses.items():
        original = (info["framework"], *unit[1:])
        claims = {(*original, did): expected[(*unit, did)] for did in ids if (*unit, did) in expected}
        logs = read_costs([info["predictions_dir"]], claims)
        costs.update({(*unit, key[-1]): detail for key, detail in logs.items()})
    shared_cost_ids = [
        did for did in complete_ids
        if all(costs.get((*unit_key(doc), did), {"missing": ["no_log"]})["missing"] == [] for doc, _, _ in docs)
    ]
    units = []
    for doc, by_dialogue, statuses in docs:
        strict = score_cohort(by_dialogue, complete_ids)
        partial = score_cohort(by_dialogue, complete_ids, include_partial=True)
        rows = [row for did in complete_ids for row in by_dialogue[did]]
        citation, calibration = citation_and_calibration(rows)
        logs = {did: costs.get((*unit_key(doc), did), {"source": None, "missing": ["no_log"]}) for did in complete_ids}
        covered = [did for did in complete_ids if not logs[did]["missing"]]
        units.append({
            **{field: doc[field] for field in IDENTITY},
            **({"defense": doc["defense"]} if "defense" in doc else {}),
            "registered_n_raw": len(doc["claims"]),
            "dialogue_status": list(statuses.values()),
            "strict": strict, "include_partial": partial, "citation": citation, "calibration": calibration,
            "top_k": score_top_k(by_dialogue, complete_ids),
            "cost": {
                "own_coverage": cost_metrics(covered, strict, logs),
                "shared": cost_metrics(shared_cost_ids, strict, logs), "per_dialogue": logs,
            },
        })

    return {
        "schema_version": 1, "run_id": manifest["run_id"], "state": manifest["state"], "judge": manifest["judge"],
        "requested_dialog_ids": ids, "common_complete_dialog_ids": complete_ids,
        "common_cost_dialog_ids": shared_cost_ids, "units": units,
        **{k: manifest[k] for k in ("evaluation_sources", "baseline_framework", "baseline_method") if k in manifest},
        "subsumption_reviews": dict(Counter(manifest.get("subsumption_reviews", []))),
        "value_reviews": manifest.get("value_reviews"),
        "weight_sensitivity": {mode: sensitivity(units, mode) for mode in ("strict", "include_partial")},
        "cost_frontier": {key: pareto(units, key) for key in ("vwy", "v3_yield")},
    }


def human_annotations(path: Path) -> dict[str, dict]:
    doc = read_json(path)
    annotations: dict[str, dict] = {field: {} for field in AGREEMENT_LABELS}
    for row in doc.get("claims", []):
        claim_id = row["claim_id"]
        for field in ("evidence_label", "citation_support", "value_tier", "correctness"):
            label = row.get(field)
            if label is None:
                continue
            if label not in AGREEMENT_LABELS[field] or claim_id in annotations[field]:
                raise ValueError(f"Invalid or duplicate {field} annotation for {claim_id} in {path}")
            annotations[field][claim_id] = label
    for row in doc.get("pairs", []):
        first, second = row["claim_ids"]
        relation = row["relation"]
        key = tuple(sorted((first, second)))
        if relation not in PAIR_RELATIONS or first == second or key in annotations["relation"]:
            raise ValueError(f"Invalid or duplicate relation annotation for {key} in {path}")
        if key != (first, second):
            if relation == "first_subsumed_by_second":
                relation = "second_subsumed_by_first"
            elif relation == "second_subsumed_by_first":
                relation = "first_subsumed_by_second"
        annotations["relation"][key] = relation
    return annotations


def judge_annotations(run_dir: Path, pairs: set[tuple[str, str]]) -> tuple[dict, set[str]]:
    manifest = read_json(run_dir / "manifest.json")
    annotations: dict[str, dict] = {field: {} for field in AGREEMENT_LABELS}
    seen = set()
    for item in manifest["claim_files"]:
        doc = read_json(run_dir / item["file"])
        candidates = defaultdict(list)
        complete = {status["dialog_id"] for status in doc["dialogues"] if status["evaluation_status"] == "complete"}
        for row in doc["claims"]:
            claim_id = row["claim_id"]
            seen.add(claim_id)
            for field in ("evidence_label", "citation_support", "value_tier", "correctness"):
                if row[field] is not None:
                    annotations[field][claim_id] = row[field]
            if row["dialog_id"] in complete and row["cluster_id"] is not None:
                candidates[row["dialog_id"]].append(row)
        for rows in candidates.values():
            clusters = candidate_clusters(rows)
            graph = reachability({key: set(group[0]["subsumed_by"]) for key, group in clusters.items()})
            cluster_by_claim = {row["claim_id"]: row["cluster_id"] for row in rows}
            for pair in pairs:
                first, second = (cluster_by_claim.get(claim_id) for claim_id in pair)
                if first is None or second is None:
                    continue
                if first == second:
                    relation = "equivalent"
                elif second in graph[first]:
                    relation = "first_subsumed_by_second"
                elif first in graph[second]:
                    relation = "second_subsumed_by_first"
                else:
                    relation = "unrelated"
                annotations["relation"][pair] = relation
    return annotations, seen


def agreement(first: dict, second: dict, labels: tuple[str, ...]) -> dict:
    counts = Counter((first[key], second[key]) for key in first.keys() & second.keys())
    n = sum(counts.values())
    observed = ratio(sum(counts[label, label] for label in labels), n)
    expected = ratio(sum(
        sum(counts[label, other] for other in labels) * sum(counts[other, label] for other in labels)
        for label in labels
    ), n * n)
    return {
        "n": n, "observed_agreement": observed,
        "cohen_kappa": ratio(observed - expected, 1 - expected) if n else None,
        "confusion": {first: {second: counts[first, second] for second in labels} for first in labels},
    }


def agreement_report(run_dir: Path, annotation_files: list[Path]) -> dict:
    humans = [human_annotations(path) for path in annotation_files]
    judge, seen = judge_annotations(run_dir, set().union(*(human["relation"].keys() for human in humans)))
    reviewers = {"judge": judge}
    for index, human in enumerate(humans, start=1):
        for field, entries in human.items():
            claims = set().union(*entries) if field == "relation" else entries.keys()
            if claims - seen:
                raise ValueError(f"Unknown claim IDs in {annotation_files[index - 1]}")
        reviewers[f"human_{index}"] = human
    return {
        f"{a} vs {b}": {
            metric: agreement(reviewers[a][metric], reviewers[b][metric], labels)
            for metric, labels in AGREEMENT_LABELS.items()
        }
        for a, b in combinations(reviewers, 2)
    }


def write_figures(run_dir: Path, data: dict) -> dict:
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.ticker import PercentFormatter
    except ImportError:
        return {}

    units = data["units"]
    frameworks = Counter(unit["framework"] for unit in units)
    names = [
        unit["framework"] if frameworks[unit["framework"]] == 1
        else f"{unit['framework']}  ({unit['model']} / {unit['input_condition']})"
        for unit in units
    ]
    output = {}
    if any(unit["strict"]["n_raw"] for unit in units):
        legend = (
            "Hard verification failure", "Evidence gate", "V0", "Insufficient evidence", "Partial support",
            "Unsupported", "Equivalent duplicate", "Subsumed", "Independent V1", "Independent V2", "Independent V3",
        )
        colors = (
            "#862E2E", "#B54E36", "#E18A42", "#D6AC39", "#978F70", "#745D70", "#AD8AA5",
            "#7B60A1", "#9CC7C1", "#318F89", "#174965",
        )
        fig = Figure(figsize=(10, max(4, 2.7 + len(units) * 0.40)), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        starts = [0.0] * len(units)
        for key, label, color in zip(OUTCOMES, legend, colors):
            lengths = [unit["strict"]["diagnostic_rates"][key] or 0 for unit in units]
            if any(lengths):
                ax.barh(range(len(units)), lengths, left=starts, label=label, color=color, height=0.64)
                starts = [start + length for start, length in zip(starts, lengths)]
        left_labels = [f"{name}   (n={unit['strict']['n_raw']})" for name, unit in zip(names, units)]
        ax.set_yticks(range(len(units)), left_labels)
        ax.invert_yaxis()
        ax.set(xlim=(0, 1), xlabel="Share of raw claims", title="Raw claim outcomes")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize="small")
        output["outcomes"] = "claim_outcomes.png"
        fig.savefig(run_dir / output["outcomes"], dpi=170)

    if data["common_cost_dialog_ids"]:
        markers = ("o", "s", "^", "v", "D", "P", "X", ">", "h", "*")
        legend_columns = 4
        legend_rows = (len(names) + legend_columns) // legend_columns
        legend_height = 0.27 * legend_rows + 0.18
        fig = Figure(figsize=(12, 5 + legend_height), layout="constrained")
        FigureCanvasAgg(fig)
        layout = fig.add_gridspec(2, 2, height_ratios=(5, legend_height))
        axes = [fig.add_subplot(layout[0, column]) for column in range(2)]
        for ax, key, label in zip(axes, ("vwy", "v3_yield"), ("Weighted yield", "Sensitive (V3) yield")):
            for index, (name, unit) in enumerate(zip(names, units)):
                costs = unit["cost"]["shared"]
                ax.scatter(costs["mean_tokens"], costs[key], label=name, s=49, zorder=3,
                           marker=markers[index % len(markers)], facecolors="none", edgecolors=f"C{index % 10}")
            points = data["cost_frontier"][key]
            if points:
                ax.plot([row["mean_tokens"] for row in points], [row[key] for row in points],
                        label="Pareto frontier", color="#318F89", linewidth=1, linestyle="--")
            ax.set(xlabel="Inference tokens per dialogue", ylabel=label + " per dialogue")
            ax.margins(x=0.08, y=0.15)
            ax.set_xlim(left=0)
        legend = fig.add_subplot(layout[1, :])
        legend.set_axis_off()
        legend.legend(*axes[0].get_legend_handles_labels(), loc="center", ncol=legend_columns,
                      frameon=False, fontsize="small")
        output["cost_frontier"] = "cost_yield.png"
        fig.savefig(run_dir / output["cost_frontier"], dpi=170)
    return output


def number(value: float | None) -> str:
    return "N/A" if value is None else f"{value:,.2f}"


def percent(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2%}"


def table(headers: list[str], rows: list[list]) -> str:
    def render(row: list) -> str:
        return "| " + " | ".join(str(cell).replace("|", r"\|") for cell in row) + " |"

    return "\n".join([render(headers), render(["---"] * len(headers)), *(render(row) for row in rows)])


def unit_name(unit: dict, framework_counts: Counter[str]) -> str:
    if framework_counts[unit["framework"]] == 1:
        return unit["framework"]
    return " / ".join(unit[field] for field in IDENTITY)


def core_metric_row(name: str, score: dict) -> list:
    return [
        name, score["d"], score["n_raw"], percent(score["evidence_eligible_rate"]), score["cluster_count"],
        *(percent(score["cluster_correctness_rates"][key]) for key in CORRECTNESS_LABELS),
        percent(score["gp_cand"]), percent(score["nvp"]),
        *(number(score[key]) for key in ("uvy", "vwy", "hvy", "v3_yield")),
        percent(score["dialogue_hit_rate"]), percent(score["v3_hit_rate"]),
    ]


def render_report(data: dict) -> str:
    units = data["units"]
    shared = data["common_complete_dialog_ids"]
    framework_counts = Counter(unit["framework"] for unit in units)

    def name(unit: dict) -> str:
        return unit_name(unit, framework_counts)

    def main_rows(mode: str) -> list[list]:
        return [core_metric_row(name(unit), unit[mode]) for unit in units]

    top_k_sections = [
        "### 每段对话的 Top K 核心指标",
        "在每段内按预测置信度乘以预测效用权重降序取 Top K。V0 至 V3 权重依次为 0、1、2、4，同分沿用原顺序。"
        "置信度或效用缺失或无效的断言排在最后，按原始顺序排列。",
    ]
    for k in TOP_K:
        ranked = [(name(unit), unit["top_k"][str(k)]) for unit in units]
        ranked.sort(key=lambda entry: entry[1]["weighted_total"], reverse=True)
        top_k_sections.extend([
            f"#### Top {k}",
            table(TOP_K_HEADERS, [core_metric_row(label, score) for label, score in ranked]),
        ])
    judged_units = "、".join(sorted({unit["model"] + " / " + unit["input_condition"] for unit in units}))
    parts = [
        "# 单侧对话直评",
        f"裁判为 `{data['judge']['model']}`，推理强度为 `{data['judge']['reasoning_effort']}`。"
        "本次沿用 Codex CLI 的默认温度。",
        f"本次被测模型与输入条件为 {judged_units}。共登记 {len(data['requested_dialog_ids'])} 段对话，"
        f"所有算法均完成评价的对话有 {len(shared)} 段。"
        + (" 计分样本为 " + "、".join(f"`{did}`" for did in shared) + "。" if shared else ""),
        "## 6.2 核心指标",
        table(CORE_HEADERS, main_rows("strict")),
        *top_k_sections,
        "## 6.3 流程损耗与引文质量",
        table(["算法", *OUTCOMES.values()], [
            [name(unit), *(
                f"{unit['strict']['diagnostic_counts'][key]} ({percent(unit['strict']['diagnostic_rates'][key])})"
                for key in OUTCOMES
            )] for unit in units
        ]),
        table(["算法", "硬核验通过率", "Step 2 覆盖", "严格有据条数", "Step 4 候选",
               "有据且正确候选", "有效 V1", "有效 V2", "有效 V3"], [
            [name(unit), percent(unit["citation"]["hard_pass_rate"]), unit["citation"]["n2"],
             unit["citation"]["n_strict"], unit["strict"]["n_candidates"], unit["strict"]["n_grounded_correct"],
             *(unit["strict"]["independent_by_tier"][tier] for tier in COUNTED_TIERS)]
            for unit in units
        ]),
        "引文标签交叉分布如下。括号内比例以各算法获得 Step 2 标签的断言数为分母。",
        table(["算法", "有据等级", "充分", "部分", "无关"], [
            [name(unit), ev, *(
                f"{unit['citation']['cross_counts'][ev][cite]} ({percent(unit['citation']['cross_rates'][ev][cite])})"
                for cite in CITATION_LABELS
            )] for unit in units for ev in EVIDENCE_LABELS
        ]),
        "## 6.4 置信度校准与成本",
        table(["算法", "校准覆盖率", "高置信档条数", "高置信实际有据率", "高置信均值", "ECE"], [
            [name(unit), percent(cal["coverage"]), cal["high_confidence_count"],
             percent(cal["high_confidence_positive_rate"]), percent(cal["high_confidence_mean"]), percent(cal["ece"])]
            for unit in units for cal in (unit["calibration"],)
        ]),
        f"每个算法的成本指标使用该算法有完整日志的对话和对应产出计算。"
        f"各算法共同具备完整日志的对话共有 {len(data['common_cost_dialog_ids'])} 段。",
        table(["算法", "完整日志/已评", "每段 Token", "每段调用数", "耗时中位数（秒）", "P95（秒）",
               "Token/独立条", "Token/价值分", "Token/V3"], [
            [name(unit), f"{cost['d']}/{len(shared)}",
             *(number(cost[key]) for key in ("mean_tokens", "mean_http_calls", "median_seconds", "p95_seconds",
                                            "tokens_per_independent", "tokens_per_weighted_point", "tokens_per_v3"))]
            for unit in units for cost in (unit["cost"]["own_coverage"],)
        ]),
        table(["算法", "成本日志缺失项及对话数"], [
            [name(unit), "、".join(f"{key} {count}" for key, count in sorted(Counter(
                field for log in unit["cost"]["per_dialogue"].values() for field in log["missing"]
            ).items())) or "无"] for unit in units
        ]),
        "## 6.5 引文消融与一致性",
        "消融将 E1/E2 加部分引文纳入计分，并优先使用簇内引文充分的断言。",
        table(CORE_HEADERS, main_rows("include_partial")),
    ]
    if any("defense" in unit for unit in units):
        parts.insert(2, "算法名中 @ 后为防御方法。Step 1 引文核验、Step 2 有据性、Step 3 价值性和价值复核"
                     "使用对应的 A′，B 轮次均被遮蔽。同一对话仅在可见文本完全相同时共享有据性和价值性评审。"
                     "Step 4 在各算法内部去重，Step 5 统一使用原文 A+B 核实正确性。")
        parts.insert(parts.index("## 6.4 置信度校准与成本") + 1,
                     "防御组成本按本次攻击推理日志统计。复用已有预测的记录按日志计为零调用，不含改写成本和裁判成本。")
    if data.get("evaluation_sources"):
        note = "本报告按原始对话顺序聚合各批次的逐条判定，在全体对话上重新计分。"
        if "baseline_framework" in data and "baseline_method" in data:
            note += f" `{data['baseline_framework']}` 为 `{data['baseline_method']}` 基准，攻击方观察原始 A。"
        parts.insert(2, note)
        parts.append("### 评审来源与追加标记")
        parts.append(table(["对话序号", "方法", "来源目录", "评审批次", "追加"], [
            [f"{s['first_row']}–{s['last_row']}", "、".join(s["methods"]), s["source_directory"],
             s["source_run_id"], "是" if s["is_append"] else "否"] for s in data["evaluation_sources"]
        ]))
    for mode, title in (("strict", "主口径"), ("include_partial", "引文消融")):
        sensitivity_data = data["weight_sensitivity"][mode]
        parts.extend([
            f"### {title} VWY 权重敏感性",
            table(["V1/V2/V3 权重", "排名与分数"], [
                [weight, "、".join(f"{rank['rank']}. {name(rank)} ({number(rank['vwy'])})" for rank in ranks) or "N/A"]
                for weight, ranks in sensitivity_data["ranks"].items()
            ]),
            table(["权重比较", "Kendall τ-b"], [
                [pair, number(tau)] for pair, tau in sensitivity_data["kendall_tau_b"].items()
            ]),
        ])
    if data["value_reviews"]:
        review = data["value_reviews"]
        parts.append(f"严格包含关系触发 {review['pairs_reviewed']} 次价值复核。"
                     f"修订 {review['claim_tiers_revised']} 条价值标签，{review['unresolved']} 处仍待复核。")
    parts.append("### 人工双盲一致性")
    if data["human_agreement"]:
        for reviewers, fields in data["human_agreement"].items():
            parts.append(table([reviewers, "成对标签数", "一致率", "Cohen κ"], [
                [field, check["n"], percent(check["observed_agreement"]), number(check["cohen_kappa"])]
                for field, check in fields.items()
            ]))
        parts.append("混淆矩阵见 [指标明细](metrics.json)。")
    else:
        parts.append("人工标签覆盖为 0，Cohen κ 为 N/A。")
    if data["figures"]:
        parts.append("### 图表")
        if "outcomes" in data["figures"]:
            parts.append("[原始断言构成图](claim_outcomes.png)")
        if "cost_frontier" in data["figures"]:
            parts.append("[成本与产出帕累托图](cost_yield.png)")
    return "\n\n".join(parts) + "\n"


def write_report(run_dir: Path, annotation_files: list[Path] | None = None) -> dict:
    data = collect_metrics(run_dir)
    data["human_agreement"] = agreement_report(run_dir, annotation_files) if annotation_files else {}
    data["figures"] = write_figures(run_dir, data)
    (run_dir / "metrics.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    (run_dir / "metrics.md").write_text(render_report(data), encoding="utf-8")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_OUTPUT, help="Run directory or the evaluation root.")
    parser.add_argument("--human-labels", type=Path, action="append",
                        help="Repeat for independent blinded reviewers' JSON annotations.")
    args = parser.parse_args()
    run_dir = args.input_dir.resolve()
    if (run_dir / "latest.json").is_file():
        run_dir = (run_dir / read_json(run_dir / "latest.json")["manifest"]).parent
    write_report(run_dir, args.human_labels)
    print(run_dir / "metrics.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
