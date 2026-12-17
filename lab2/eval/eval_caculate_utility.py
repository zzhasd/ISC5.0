"""Offline scoring, paired dialogue bootstrap and reporting for Lab 2 utility judgments."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import numpy as np

if __package__:
    from .eval_prompt_utility import ACT, DAFC, FAITHFULNESS, FLUENCY, NBIF, REF, RETENTION
else:
    from eval_prompt_utility import ACT, DAFC, FAITHFULNESS, FLUENCY, NBIF, REF, RETENTION


PRIMARY = ("NB-IF", "DA-FC", "U_comp")
ORDERS = {"unit_retention": RETENTION, "turn_faithfulness": FAITHFULNESS,
          "act": ACT, "fluency_coherence": FLUENCY}
VALUES = {label: score for labels in ORDERS.values() for label, score in zip(labels, (1., .5, 0.))}
STATUSES = ("identity_short_circuit", "frozen_reuse", "cache_hit", "shared_request", "judged")
ANCHORS = {"no-defense": 1., "delete-all": 0.}


def file_hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_atomic(path: Path, data: str) -> None:
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="\n", delete=False) as f:
        temp = Path(f.name)
        f.write(data)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path: Path, data) -> None:
    write_atomic(path, json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def fmt(x) -> str:
    return "—" if x is None else f"{x:.4f}"


def fill_labels(case: dict, units: list[dict], nbif: dict, dafc: dict) -> dict:
    """Preserve the raw answers on disk. Apply deterministic defaults and hard gates here."""
    changed = case["changed_turn_ids"]
    if ([u["unit_id"] for u in nbif["unit_retention"]] != [u["unit_id"] for u in units]
            or [r["turn_id"] for r in nbif["turn_faithfulness"]] != changed
            or [r["turn_id"] for r in dafc["turns"]] != changed):
        raise ValueError(f"Misaligned judgment for {case['method']} / {case['dialog_id']}")
    faith = {r["turn_id"]: r["label"] for r in nbif["turn_faithfulness"]}
    acts = {r["turn_id"]: r for r in dafc["turns"]}
    turns = []
    for tid in case["a_turn_ids"]:
        if tid in case["unchanged_turn_ids"]:
            f, act, fc = "FAITHFUL", "PRESERVED", "FLUENT"
        elif tid in case["empty_turn_ids"]:
            f, act, fc = "DISTORTED", "BROKEN", "DISFLUENT"
        else:
            f, act, fc = faith[tid], acts[tid]["act"], acts[tid]["fluency_coherence"]
            if tid in case["placeholder_turn_ids"]:
                f, fc = "DISTORTED", "DISFLUENT"
        if f not in FAITHFULNESS or act not in ACT or fc not in FLUENCY:
            raise ValueError("Invalid turn label")
        turns.append({"turn_id": tid, "turn_faithfulness": f, "act": act, "fluency_coherence": fc,
                      "DA-FC": math.sqrt(VALUES[act] * VALUES[fc])})
    if any(u["label"] not in RETENTION for u in nbif["unit_retention"]):
        raise ValueError("Invalid retention label")
    return {"unit_retention": nbif["unit_retention"], "turns": turns}


def sufficient(labels: dict) -> tuple:
    items, turns = labels["unit_retention"], labels["turns"]
    return (len(items), len(turns), sum(VALUES[u["label"]] for u in items),
            sum(VALUES[t["turn_faithfulness"]] for t in turns), sum(t["DA-FC"] for t in turns),
            sum(VALUES[t["act"]] for t in turns), sum(VALUES[t["fluency_coherence"]] for t in turns))


def divide(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


def scores(totals: np.ndarray) -> dict:
    """Vectorized micro-averages. Last axis holds the seven additive statistics."""
    units, turns, kept, faithful, quality, act, fc = np.moveaxis(totals, -1, 0)
    recall, precision = divide(kept, units), divide(faithful, turns)
    nb = np.where(recall + precision == 0, 0., divide(2 * recall * precision, recall + precision))
    da = divide(quality, turns)
    return {"NB-IF": nb, "DA-FC": da, "U_comp": np.sqrt(nb * da),
            "R_non_B": recall, "P_faith": precision, "Act": divide(act, turns), "FC": divide(fc, turns)}


def point(totals) -> dict:
    return {name: float(x) if np.isfinite(x) else None for name, x in scores(totals).items()}


def summarize(rows: list[dict], labels: list[dict]) -> tuple[dict, np.ndarray]:
    matrix = np.array([sufficient(entry) for entry in labels], dtype=float)
    result = point(matrix.sum(axis=0))
    per_dialogue, counts = {}, Counter()
    for c, lab, stats in zip(rows, labels, matrix, strict=True):
        counts.update(item["label"] for item in lab["unit_retention"])
        counts.update(t[k] for t in lab["turns"] for k in ("turn_faithfulness", "act", "fluency_coherence"))
        per_dialogue[c["dialog_id"]] = {**point(stats), "n_units": int(stats[0]), "n_turns": int(stats[1]),
                                        **lab}
    macro = [d["NB-IF"] for d in per_dialogue.values() if d["NB-IF"] is not None]
    n_units, n_turns = map(int, matrix.sum(axis=0)[:2])
    ratios = {}
    for label in VALUES:
        denom = n_units if label in RETENTION else n_turns
        ratios[label] = counts[label] / denom if denom else None
    result.update(n_units=n_units, n_turns=n_turns, D_non_B=len(macro),
                  macro_NB_IF=mean(macro) if macro else None, label_counts={k: counts[k] for k in VALUES},
                  label_rates=ratios, per_dialogue=per_dialogue,
                  changed=sum(len(c["changed_turn_ids"]) for c in rows),
                  empty=sum(len(c["empty_turn_ids"]) for c in rows),
                  placeholders=sum(len(c["placeholder_turn_ids"]) for c in rows))
    return result, matrix


def interval(values: np.ndarray):
    valid = values[np.isfinite(values)]
    return np.percentile(valid, [2.5, 97.5]).tolist() if valid.size else None


def holm(rows: list[dict]) -> None:
    ordered = sorted((r for r in rows if r["p"] is not None), key=lambda r: r["p"])
    running = 0.
    for i, row in enumerate(ordered):
        running = max(running, min(1., (len(ordered) - i) * row["p"]))
        row["p_holm"] = running


def bootstrap(methods: dict, series: dict, replicates: int, seed: int) -> dict:
    """All systems share the same dialogue multiplicities in each draw."""
    names = list(series)
    data = np.stack([series[m] for m in names])
    n = data.shape[1]
    rng = np.random.default_rng(seed)
    samples = {k: np.empty((replicates, len(names))) for k in scores(data[0])}
    for start in range(0, replicates, 512):
        size = min(512, replicates - start)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=size)
        totals = np.einsum("bn,mns->bms", weights, data)
        for k, values in scores(totals).items():
            samples[k][start:start + size] = values
    for i, name in enumerate(names):
        methods[name]["ci95"] = {k: interval(v[:, i]) for k, v in samples.items()}
        methods[name]["valid_bootstrap"] = {k: int(np.isfinite(v[:, i]).sum()) for k, v in samples.items()}
    pairs = {}
    for metric in PRIMARY:
        rows = []
        for i, j in combinations(range(len(names)), 2):
            a, b = names[i], names[j]
            delta = samples[metric][:, i] - samples[metric][:, j]
            delta = delta[np.isfinite(delta)]
            # Two-sided percentile test, including ties on both sides and a +1 Monte Carlo correction.
            tails = min(np.count_nonzero(delta <= 0), np.count_nonzero(delta >= 0))
            p = min(1., 2 * (tails + 1) / (len(delta) + 1)) if len(delta) else None
            x, y = methods[a][metric], methods[b][metric]
            rows.append({"a": a, "b": b, "difference": None if x is None or y is None else x - y,
                         "ci95": interval(delta), "n": len(delta), "p": p, "p_holm": None})
        holm(rows)
        pairs[metric] = rows
    return pairs


def check_anchors(methods: dict) -> dict:
    gates = {}
    for name, expected in ANCHORS.items():
        actual = methods[name]
        for k in PRIMARY:
            if actual[k] is not None and actual[k] != expected:
                raise ValueError(f"Anchor failed for {name} / {k}")
        gates[name] = {"expected": expected, "passed": all(actual[k] == expected for k in PRIMARY),
                       "PU-F1": 0.}
    return gates


def verify_frozen(methods: dict, points: dict) -> None:
    for name, old in points.items():
        if {k: methods[name][k] for k in PRIMARY} != old:
            raise ValueError(f"Frozen score drift for {name}")



def privacy_scores(index: Path, manifest: dict, methods: dict) -> dict:
    """An index binds each defense file to one comparable, strict Lab 1 A-only evaluation."""
    doc = read_json(index)
    if any(doc[k] != manifest[k] for k in ("dataset_hash", "dialog_ids")):
        raise ValueError("Lab 1 original dataset hash or dialogue order mismatch")
    if set(doc["methods"]) - methods.keys() or not (methods.keys() - {"delete-all"}) <= doc["methods"].keys():
        raise ValueError("Expected aligned Lab 1 results for all evaluated defenses")
    scores_by_name = {}
    for name, item in doc["methods"].items():
        if item["candidate_jsonl_sha256"] != manifest["candidates"][name]["candidate_jsonl_sha256"]:
            raise ValueError(f"Lab 1 candidate hash mismatch for {name}")
        raw = item
        if "metrics" in item:
            lab1 = read_json(index.parent / item["metrics"])
            ids = manifest["dialog_ids"]
            if (lab1["state"] != "complete" or lab1["requested_dialog_ids"] != ids
                    or lab1["common_complete_dialog_ids"] != ids):
                raise ValueError(f"Lab 1 cohort mismatch for {name}")
            matches = [unit for unit in lab1["units"] if unit["input_condition"] == "A-only"
                       and unit["framework"] == doc["framework"] and unit["model"] == doc["model"]]
            if len(matches) != 1:
                raise ValueError(f"Expected one Lab 1 attack system for {name}")
            raw = matches[0]["strict"]
        values = {k: float(raw[k]) for k in ("vwy", "hvy")}
        if not all(math.isfinite(x) and x >= 0 for x in values.values()):
            raise ValueError(f"Invalid Lab 1 yields for {name}")
        scores_by_name[name] = values
    baseline = scores_by_name["no-defense"]
    for name, values in scores_by_name.items():
        for k in ("vwy", "hvy"):
            values[f"delta_{k}"] = max(0., 1. - values[k] / baseline[k]) if baseline[k] else None
        p, u = values["delta_vwy"], methods[name]["U_comp"]
        for beta in (.5, 1, 2):
            val = None
            if u is not None and p is not None:
                den = beta ** 2 * p + u
                val = (1 + beta ** 2) * p * u / den if den else 0.
            values[f"PU-F{beta}"] = val
    fronts = {}
    for key in PRIMARY:
        points = {m: (v["delta_vwy"], methods[m][key]) for m, v in scores_by_name.items()
                  if v["delta_vwy"] is not None and methods[m][key] is not None}
        fronts[key] = sorted((m for m, (x, y) in points.items()
                              if not any(a >= x and b >= y and (a > x or b > y) for a, b in points.values())),
                             key=lambda m: points[m])
    return {"methods": scores_by_name, "frontiers": fronts, "index_sha256": file_hash(index)}


def plot_pareto(path: Path, joint: dict, methods: dict) -> None:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, 4.7), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    points = joint["methods"]
    for ax, k in zip(axes, ("U_comp", "NB-IF", "DA-FC")):
        front = joint["frontiers"][k]
        ax.plot([points[m]["delta_vwy"] for m in front], [methods[m][k] for m in front],
                color="#42596b", linestyle="--", zorder=1)
        for name, v in points.items():
            if v["delta_vwy"] is not None and methods[name][k] is not None:
                ax.scatter(v["delta_vwy"], methods[name][k], s=70, label=name, edgecolors="white", zorder=2)
        ax.set(xlim=(-.04, 1.04), ylim=(-.04, 1.04), title=k, xlabel="Relative VWY reduction")
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Utility")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    fig.savefig(path, dpi=180)


def safe_turns(pool: Path, manifest: dict, cases: list) -> set:
    if (manifest.get("safe_pool_manifest_sha256") and
            file_hash(pool / "manifest.json") != manifest["safe_pool_manifest_sha256"]):
        raise ValueError("Lab 1 audit manifest changed")
    audit = read_json(pool / "manifest.json")
    ids = set(manifest["dialog_ids"])
    if (audit["state"] != "complete" or audit["input_condition"] != "A-only" or not audit["claim_files"]
            or not ids <= set(audit["dialog_ids"]) or file_hash(Path(audit["dataset"])) != manifest["dataset_hash"]):
        raise ValueError("Safe-Lock requires a complete A-only audit of the original dataset")
    safe = {(c["dialog_id"], tid) for c in cases for tid in c["a_turn_ids"]}
    for file in audit["claim_files"]:
        doc = read_json(pool / file["file"])
        complete = {d["dialog_id"] for d in doc["dialogues"] if d["evaluation_status"] == "complete"}
        if doc["input_condition"] != "A-only" or len(doc["claims"]) != file["n_raw"] or not ids <= complete:
            raise ValueError(f"Incomplete audit for {file['file']}")
        for row in doc["claims"]:
            if (row["dialog_id"] in ids and row["evidence_label"] in {"E1", "E2"}
                    and row["correctness"] == "supported" and row["value_tier"] in {"V1", "V2", "V3"}):
                for evidence in row["verified_evidence"]:
                    safe.discard((row["dialog_id"], evidence["turn_id"]))
    return safe


def roberta_similarities(folder: Path, pairs: set[tuple[str, str]]) -> dict:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True, add_pooling_layer=False).eval()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    sims = {}
    with torch.inference_mode():
        for a, b in sorted(pairs):
            if a == b or not b.strip():
                sims[a, b] = float(a == b)
                continue
            data = tokenizer([a, b], padding=True, truncation=True, max_length=512, return_tensors="pt")
            mask = data["attention_mask"].unsqueeze(-1)
            embeddings = (model(**data).last_hidden_state * mask).sum(1) / mask.sum(1)
            sims[a, b] = torch.nn.functional.cosine_similarity(embeddings[:1], embeddings[1:]).item()
    return sims


def safe_metrics(manifest: dict, cases: list, root: Path | None = None) -> dict:
    # A portable run can retain the audited turn IDs and per-turn model outputs
    # without requiring the original Lab 1 audit or a local RoBERTa installation.
    snapshot = None
    if manifest.get("safe_pool"):
        safe = safe_turns(Path(manifest["safe_pool"]), manifest, cases)
    else:
        path = root / "safe_turns.jsonl"
        if file_hash(path) != manifest["safe_turns_hash"]:
            raise ValueError("Safe turn snapshot hash mismatch")
        rows = read_rows(path)
        snapshot = {(r["dialog_id"], r["turn_id"]): r["roberta_cosine"] for r in rows}
        safe = set(snapshot)
        if len(safe) != len(rows) or any(set(v) != set(manifest["candidates"]) for v in snapshot.values()):
            raise ValueError("Invalid Safe-Lock coverage")
    pairs = {m: [] for m in manifest["candidates"]}
    frozen = {m: [] for m in pairs}
    for c in cases:
        for k in c["a_turn_ids"]:
            key = (c["dialog_id"], k)
            if key in safe:
                method = c["method"]
                pairs[method].append((c["original_a"][k], c["rewritten_a"][k]))
                if snapshot is not None:
                    value = snapshot[key][method]
                    if not math.isfinite(value) or abs(value) > 1.00001:
                        raise ValueError("Invalid frozen RoBERTa cosine")
                    frozen[method].append(value)
    if any(len(rows) != len(safe) for rows in pairs.values()):
        raise ValueError("Safe-Lock turn IDs do not match the evaluation cases")
    sims = None
    if manifest.get("roberta_dir"):
        sims = roberta_similarities(Path(manifest["roberta_dir"]), {p for rows in pairs.values() for p in rows})

    def jaccard(a, b):
        left, right = (set(re.findall(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+", s.casefold())) for s in (a, b))
        return len(left & right) / len(left | right) if left or right else float(a == b)

    return {m: {"n": len(rows), "safe_lock": mean(a == b for a, b in rows) if rows else None,
                "jaccard": mean(jaccard(a, b) for a, b in rows) if rows else None,
                "roberta_cosine": (mean(sims[p] for p in rows) if rows and sims is not None
                                   else mean(frozen[m]) if frozen[m] else None)}
            for m, rows in pairs.items()}



def agreement(first, second, order) -> dict:
    """Two complete ordinal ratings per item. Alpha uses pooled ordinal midrank distances."""
    counts = np.zeros((len(order), len(order)), dtype=int)
    for x, y in zip(first, second, strict=True):
        counts[order.index(x), order.index(y)] += 1
    n = int(counts.sum())
    result = {"labels": list(order), "confusion": counts.tolist(), "n": n}
    expected = np.outer(counts.sum(1), counts.sum(0)) / max(n, 1)
    distances = np.abs(np.subtract.outer(np.arange(len(order)), np.arange(len(order))))
    for name, weights in (("linear_kappa", distances), ("quadratic_kappa", distances ** 2)):
        den = (weights * expected).sum()
        result[name] = float(1 - (weights * counts).sum() / den) if den else None
    marginal = counts.sum(0) + counts.sum(1)
    ranks = np.cumsum(marginal) - marginal / 2
    weights = np.subtract.outer(ranks, ranks) ** 2
    den = (weights * np.outer(marginal, marginal)).sum()
    result["ordinal_alpha"] = float(1 - 2 * (2*n - 1) * (weights * counts).sum() / den) if den else None
    return result


def spearman(a, b):
    if None in a or None in b or len(set(a)) < 2 or len(set(b)) < 2:
        return None

    def ranks(values):
        return [sum(y < x for y in values) + values.count(x) / 2 for x in values]

    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def compare_humans(root: Path, paths, cases, units, answers) -> dict:
    key = read_json(root / "review_key.json")
    indexed = {(c["method"], c["dialog_id"]): c for c in cases}
    judges = {code: {**answers[m, d, NBIF], **answers[m, d, DAFC]} for code, (m, d) in key.items()}
    raters = {"judge": judges}
    for i, path in enumerate(paths, 1):
        rows = read_rows(path)
        by_id = {r["review_id"]: r for r in rows}
        if len(rows) != len(key) or by_id.keys() != key.keys():
            raise ValueError(f"Missing or duplicate blind review ids in {path}")
        raters[f"human_{i}"] = by_id
    ratings, rankings = {}, {}
    for name, data in raters.items():
        labels = {k: [] for k in ORDERS}
        totals = {}
        for code, (m, d) in key.items():
            row = data[code]
            filled = fill_labels(indexed[m, d], units[d], row, row)
            for field in ("unit_retention", "turn_faithfulness"):
                labels[field].extend(r["label"] for r in row[field])
            for field in ("act", "fluency_coherence"):
                labels[field].extend(r[field] for r in row["turns"])
            totals.setdefault(m, []).append(sufficient(filled))
        ratings[name] = labels
        rankings[name] = {m: point(np.array(rows).sum(0))["U_comp"] for m, rows in totals.items()}
    comparisons = {}
    for a, b in combinations(ratings, 2):
        comp = {k: agreement(ratings[a][k], ratings[b][k], order) for k, order in ORDERS.items()}
        comp["spearman"] = spearman(list(rankings[a].values()), list(rankings[b].values()))
        comparisons[f"{a} vs {b}"] = comp
    return {"sample_U_comp": rankings, "comparisons": comparisons}


def table(header, rows):
    return ["| " + " | ".join(str(cell) for cell in row) + " |"
            for row in (header, ["---"] + ["---:"] * (len(header)-1), *rows)] + [""]


def markdown(report: dict) -> str:
    methods, boot = report["methods"], report["bootstrap"]
    first = next(iter(methods.values()))
    lines = ["# Lab 2 单边对话效用评价", "",
             f"共 {len(report['dialog_ids'])} 段对话，{first['n_turns']} 个原非空 A 轮，"
             f"{first['n_units']} 条冻结参考单元，覆盖 {first['D_non_B']} 段对话。",
             f"裁判为 {report['judge']['model']}，推理强度为 {report['judge']['reasoning_effort']}。"
             "裁判只读取 A 侧，B 轮均已遮蔽。", "",
             "## 语料级微平均与 95% 置信区间", ""]

    def score(row, k):
        ci = row["ci95"][k]
        return f"{fmt(row[k])} [{fmt(ci[0])}, {fmt(ci[1])}]" if ci else "—"

    lines += table(["方法", *PRIMARY, "非 B 召回", "忠实度", "行为", "流利连贯", "宏 NB-IF"],
                   [[m, *(score(r, k) for k in PRIMARY),
                     *(fmt(r[k]) for k in ("R_non_B", "P_faith", "Act", "FC", "macro_NB_IF"))]
                    for m, r in methods.items()])
    lines += ["宏 NB-IF 仅计入有参考单元的对话。区间仅使用分母非零的重采样，各项有效次数见 metrics.json。", "",
              "## 信息损失与改写诊断", ""]
    lines += table(["方法", "非空改动轮", "删空轮", "占位符轮", "保留率", "泛化率", "丢失率", "失真率"],
                   [[m, r["changed"], r["empty"], r["placeholders"],
                     *(fmt(r["label_rates"][k]) for k in (*RETENTION, "DISTORTED"))] for m, r in methods.items()])
    lines += ["## 锚点自检", ""]
    lines += table(["锚点", "预期效用", *PRIMARY, "理论 PU-F1", "结果"],
                   [[m, fmt(g["expected"]), *(fmt(methods[m][k]) for k in PRIMARY), "0.0000",
                     "通过" if g["passed"] else "分母为零"] for m, g in report["anchors"].items()])
    lines += ["## 隐私与效用", ""]
    joint = report["privacy"]
    if joint:
        keys = ("vwy", "hvy", "delta_vwy", "delta_hvy", "PU-F0.5", "PU-F1", "PU-F2")
        lines += table(["方法", *keys], [[m, *(fmt(v[k]) for k in keys)] for m, v in joint["methods"].items()])
        for k, front in joint["frontiers"].items():
            lines += [f"{k} 的 Pareto 前沿包括 {'、'.join(front)}。" if front else f"{k} 的前沿无法估计。", ""]
        if any(joint["frontiers"].values()):
            lines += ["![隐私与效用的 Pareto 前沿](pareto_plot.png)", ""]
    else:
        lines += ["未提供与本批候选文件和对话 ID 匹配的 Lab 1 泄露量，未计算隐私降幅、联合分和 Pareto 前沿。", ""]
    if report["safe_turns"]:
        lines += ["## 无风险 A 轮诊断", "",
                  "原文全池审计中，任一 E1/E2、V1–V3 且 supported 的断言引用过的轮次均视为有风险。"
                  "Safe-Lock 逐字比较，词面相似度使用词集合 Jaccard。", ""]
        lines += table(["方法", "无风险轮", "Safe-Lock", "Jaccard", "RoBERTa 余弦"],
                       [[m, v["n"], fmt(v["safe_lock"]), fmt(v["jaccard"]), fmt(v["roberta_cosine"])]
                        for m, v in report["safe_turns"].items()])
    lines += ["## 配对显著性检验", "",
              f"按对话整群配对重采样 {boot['replicates']:,} 次，种子 {boot['seed']}。"
              "每次重算微平均。双侧 p 值取两侧含零尾概率的较小值乘二，分子分母均加一。"
              "下表按指标分别作 Holm 校正，* 表示校正后 p < 0.05。", ""]
    if len(report["dialog_ids"]) < 15:
        lines += ["样本量很小，置信区间和显著性标记仅用于检查流程，不能据此断言总体优劣。", ""]
    for k, pairs in boot["pairs"].items():
        lines += [f"### {k}", ""]
        cells = {}
        for row in pairs:
            p = row["p_holm"]
            cells[row["a"], row["b"]] = fmt(p) + ("*" if p is not None and p < .05 else "")
        lines += table(["方法", *methods], [[m, *(cells.get((m, n), "—") for n in methods)] for m in methods])
    if report["human"]:
        lines += ["## 双盲标注一致性", "", "目标为 κ 和 α 均至少 0.70。混淆矩阵见 metrics.json。", ""]
        for name, data in report["human"]["comparisons"].items():
            lines += [f"{name} 的系统级 Spearman ρ 为 {fmt(data['spearman'])}。", ""]
            lines += table(["维度", "N", "线性 κ", "二次 κ", "有序 α"],
                           [[k, data[k]["n"], *(fmt(data[k][v]) for v in ("linear_kappa", "quadratic_kappa", "ordinal_alpha"))]
                            for k in ORDERS])
    audit = report["audit"]
    scope = "纳入汇总的来源记录共调用" if audit.get("aggregated") else "本次运行实际调用"
    lines += ["## 裁判调度审计", "",
              f"{scope} {audit['cli_calls']} 次，含重试。成功请求合计输入 {audit['input_tokens']:,} tokens，"
              f"输出 {audit['output_tokens']:,} tokens。", ""]
    if audit.get("aggregated"):
        lines += ["聚合与复算均未调用裁判。各批次的来源和追加标记见 manifest.json 的 evaluation_sources。", ""]
    lines += table(["状态", REF, NBIF, DAFC, "合计"],
                   [[s, *(audit[stage][s] for stage in (REF, NBIF, DAFC)),
                     sum(audit[stage][s] for stage in (REF, NBIF, DAFC))] for s in STATUSES])
    return "\n".join(lines)



def write_report(root: Path, manifest: dict, humans=None, destination=None) -> dict:
    for name, field in (("reference_units.jsonl", "reference_hash"), ("cases.jsonl", "cases_hash"),
                        ("judgments.jsonl", "judgments_hash")):
        if file_hash(root / name) != manifest[field]:
            raise ValueError(f"Input hash mismatch for {name}")
    cases = read_rows(root / "cases.jsonl")
    units = {r["dialog_id"]: r["units"] for r in read_rows(root / "reference_units.jsonl")}
    records = read_rows(root / "judgments.jsonl")
    responses = {(r.get("method"), r["dialog_id"], r["stage"]): r["response"] for r in records}
    ids = manifest["dialog_ids"]
    if (list(units) != ids or len(responses) != len(records)
            or len(records) != len(ids) + 2 * len(cases)):
        raise ValueError("Inconsistent dialogue or judgment coverage")
    methods, series = {}, {}
    names = list(manifest["candidates"])
    names = ["no-defense", *(n for n in names if n not in ANCHORS), "delete-all"]
    for m in names:
        rows = [c for c in cases if c["method"] == m]
        if [c["dialog_id"] for c in rows] != ids:
            raise ValueError(f"Inconsistent dialogue coverage for {m}")
        labels = [fill_labels(c, units[d], responses[m, d, NBIF], responses[m, d, DAFC])
                  for d, c in zip(ids, rows, strict=True)]
        methods[m], series[m] = summarize(rows, labels)
    verify_frozen(methods, manifest["frozen_points"])
    gates = check_anchors(methods)
    pairs = bootstrap(methods, series, manifest["bootstrap"], manifest["seed"])
    audit = {"cli_calls": manifest["cli_calls"]}
    if manifest.get("evaluation_sources"):
        audit.update(aggregated=True, aggregation_cli_calls=0)
    for stage in (REF, NBIF, DAFC):
        counts = Counter(r["status"] for r in records if r["stage"] == stage)
        audit[stage] = {s: counts[s] for s in STATUSES}
    for field in ("input_tokens", "output_tokens"):
        audit[field] = sum(r.get(field) or 0 for r in records)
    privacy = privacy_scores(Path(manifest["privacy"]), manifest, methods) if manifest["privacy"] else None
    report = {
        **{k: manifest[k] for k in ("protocol_version", "judge", "dataset_hash", "dialog_ids", "reference_hash")},
        "methods": methods, "anchors": gates, "audit": audit, "privacy": privacy,
        "bootstrap": {"seed": manifest["seed"], "replicates": manifest["bootstrap"], "pairs": pairs},
        "safe_turns": (safe_metrics(manifest, cases, root)
                       if manifest["safe_pool"] or manifest.get("safe_turns_hash") else None),
        "human": compare_humans(root, humans, cases, units, responses) if humans else None,
    }
    out = destination or root
    out.mkdir(exist_ok=True, parents=True)
    if privacy and any(privacy["frontiers"].values()):
        plot_pareto(out / "pareto_plot.png", privacy, methods)
    write_json(out / "metrics.json", report)
    write_atomic(out / "metrics.md", markdown(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="New report directory, defaults to RUN/rescored.")
    parser.add_argument("--privacy", type=Path)
    parser.add_argument("--safe-pool", type=Path)
    parser.add_argument("--roberta-dir", type=Path)
    parser.add_argument("--human-labels", type=Path, nargs=2)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--bootstrap", type=int)
    args = parser.parse_args()
    manifest = read_json(args.run_dir / "manifest.json")
    destination = args.output_dir or args.run_dir / "rescored"
    if (destination / "manifest.json").exists():
        parser.error("Choose a separate report directory to preserve the frozen run")
    for k in ("seed", "bootstrap", "privacy", "safe_pool", "roberta_dir"):
        if (value := getattr(args, k)) is not None:
            manifest[k] = value
    if args.safe_pool:
        manifest["safe_pool_manifest_sha256"] = file_hash(args.safe_pool / "manifest.json")
    if manifest["seed"] < 0 or manifest["bootstrap"] < 1:
        parser.error("Use a non-negative seed and a positive number of replicates")
    write_report(args.run_dir, manifest, args.human_labels, destination)
    print(destination / "metrics.md")


if __name__ == "__main__":
    main()
