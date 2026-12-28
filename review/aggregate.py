"""Offline 48/24 human review. Only Python 3.10+ and private/batch.json.gz are required."""
import argparse
import csv
import gzip
import hashlib
import html
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from graphlib import CycleError, TopologicalSorter
from itertools import combinations
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROLES = ["R1", "R2", "R3"]
ARCHIVE_MODEL = "GPT-6.2-Sol · Medium"
PILOT_MODELS = {
    ("gpt-6.2-sol", "medium"): ARCHIVE_MODEL,
    ("gpt-6.3-astra", "max"): "GPT-6.3-Astra · Max",
}
ATTACK = ["Single-Agent-CoT", "AutoProfiler", "CoT_N", "ADDUCE"]
DEFENSE = ["Zero-shot", "FGAA", "TRACE-only", "TAPER"]
ORDER = {
    "e": ["E1", "E2", "E3", "E4"],
    "c": ["sufficient", "partial", "irrelevant"],
    "v": ["V0", "V1", "V2", "V3"],
    "f": ["supported", "partially_supported", "unsupported"],
    "p": ["eq", "xy", "yx", "other"],
    "u": ["RETAINED", "GENERALIZED", "LOST"],
    "s": ["FAITHFUL", "MINOR_DRIFT", "DISTORTED"],
    "a": ["PRESERVED", "WEAKENED", "BROKEN"],
    "q": ["FLUENT", "AWKWARD", "DISFLUENT"],
}
ROWS = dict(e="Evidence Classification", c="Citation Sufficiency", v="Information Value",
            f="Factual Correctness", eq="Semantic Equivalence", ent="Strict Entailment",
            u="Information Retention", s="Semantic Faithfulness", a="Dialogue Act Preservation",
            q="Fluency & Coherence")
POINTS = {v: 1-i/2 for d in "usaq" for i, v in enumerate(ORDER[d])}
VERSION = "audit48.v2"
EPS = 1e-10


def check(ok, message):
    if not ok:
        raise ValueError(message)


def packed(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(data):
    return hashlib.sha256(packed(data)).hexdigest()[:16]


def load_batch():
    with gzip.open(HERE/"private/batch.json.gz", "rt", encoding="utf-8") as f:
        data = json.load(f)
    token = data.pop("batch")
    check(data["schema"] == VERSION and fingerprint(data) == token, "统计底稿损坏或版本不符")
    data["batch"] = token
    return data


def write_csv(path, rows, header=None):
    # BOM for Excel on Windows. Do not interpret reviewer text as formulas.
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header or list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("'"+v if isinstance(v, str) and v.lstrip().startswith(
                ("=", "+", "-", "@")) else v) for k, v in row.items()})


def rotation(lead):
    n = ROLES.index(lead)
    return ROLES[n:] + ROLES[:n]


def fields(card, role):
    return list(card["dims"]) if role == card.get("lead") or card.get("repeat") else card["dual"]


def allowed(rules, answers):
    return all(answers.get(k) not in (None, stop) for k, stop in rules)


def skip_reason(rules, answers):
    return next((stop for k, stop in rules if answers.get(k) == stop), None)


def closure(graph):
    out = {}
    for n in TopologicalSorter(graph).static_order():
        out[n] = graph[n].union(*(out[t] for t in graph[n]))
    return out


def canonical(card, label):
    if card.get("flip"):
        return {"xy": "yx", "yx": "xy"}.get(label, label)
    return label


def items(db):
    for cid, card in db["cards"].items():
        for dim in card["dims"]:
            yield cid+"."+dim, card, dim


def key_rows(db):
    for k, card, d in items(db):
        view = card["view"]
        texts = view.get("pair", [])
        if card.get("flip"):
            texts = texts[::-1]
        yield dict(task=k, layer=card["layer"], dialog_id=card["did"], run=card["run"],
                   method=card["method"], model=card["model"], version=card["version"],
                   target=card["target"], dimension=d, lead=card["lead"],
                   dual=int(d in card["dual"]), flipped=int(card.get("flip", False)),
                   L=card["dims"][d], text=" | ".join(texts) or view.get("text", ""))


def parse_json(path):
    def unique(pairs):
        obj = {}
        for k, v in pairs:
            check(k not in obj, f"{path.name} 含重复键 {k}")
            obj[k] = v
        return obj
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def validate(db, files):
    check(len(files) == 3, "请提供同一批次的 R1、R2、R3 三份正式 JSON")
    submissions = {}
    for path in files:
        data = parse_json(path)
        check(isinstance(data, dict) and data.get("schema") == VERSION
              and data.get("batch") == db["batch"], f"{path.name} 不是本批次的答卷")
        role = data.get("role")
        check(role in ROLES and role not in submissions, f"{path.name} 角色缺失或重复")
        check(data.get("status") == "final" and data.get("lockedAt") and data.get("finishedAt"),
              f"{role} 仍是草稿，需要正式提交")
        answers = data.get("answers")
        check(isinstance(answers, dict), f"{role} 缺少答案")
        expected, skips = {}, {}
        for cid, card in db["cards"].items():
            for d in fields(card, role):
                k = cid+"."+d
                expected[k] = d
                reason = skip_reason(card["gates"].get(d, []), answers)
                if reason:
                    skips[k] = reason
        missing, extra = expected.keys()-answers.keys(), answers.keys()-expected.keys()
        check(not missing and not extra,
              f"{role} 缺 {len(missing)} 项，多 {len(extra)} 项，示例 {sorted(missing|extra)[:4]}")
        for key, d in expected.items():
            if key in skips:
                check(answers[key] is None, f"{role} 跳过的题必须为空 {key}")
            else:
                check(answers[key] in ORDER[d], f"{role} 漏答或非法标签 {key}")
        check(data.get("skipped") == skips, f"{role} 跳题原因与前置答案不一致")
        for field in ("notes", "seconds"):
            values = data.get(field, {})
            check(isinstance(values, dict), f"{role} 无效字段 {field}")
            for key, v in values.items():
                check(key in expected and key not in skips, f"{role} 多余记录 {key}")
                if field == "seconds":
                    check(type(v) in (int, float) and math.isfinite(v) and v >= 0, f"{key} 用时异常")
                else:
                    check(isinstance(v, str) and len(v) <= 2000, f"{key} 备注异常")
        submissions[role] = data
    kinds = {s.get("reviewer_type", "human") for s in submissions.values()}
    check(kinds in ({"human"}, {"model_pilot"}), "禁止混合模型试做答卷与人工答卷")
    if kinds == {"model_pilot"}:
        models = {(s.get("model"), s.get("reasoning_effort")) for s in submissions.values()}
        check(len(models) == 1 and models <= PILOT_MODELS.keys(),
              "三份试做答卷须使用同一组已登记的模型和推理强度")
    return submissions


def read_decisions(path, db):
    decisions = {}
    if not path:
        return decisions
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            check(r["batch"] == db["batch"], "复核表与本批次不符")
            answer = r["decision"].strip()
            if not answer:
                continue
            k = r["task"]
            cid, d = k.split(".")
            check(cid in db["cards"] and d in db["cards"][cid]["dims"] and k not in decisions,
                  f"复核题号错误或重复 {k}")
            check(answer in ORDER[d], f"复核标签有误 {k}")
            check(all(r[x].strip() for x in ("owner", "reason", "evidence")), f"请补充责任人、理由和依据 {k}")
            decisions[k] = {x: r[x].strip() for x in ("decision", "reason", "owner", "evidence")}
    return decisions


def merge(db, submissions, decisions):
    labels, review = {}, {}
    final_tiers = {r["card"]+".v": r["tier"] for g in db["groups"] for r in g["claims"] if r["card"]}
    for k, c, d in items(db):
        r1, r2, r3 = rotation(c["lead"])
        sampled = d in c["dual"]
        shared = sampled or c.get("repeat", False)
        def vote(role):
            return canonical(c, submissions[role]["answers"][k])
        h1, h2, h3 = vote(r1), vote(r2) if shared else None, vote(r3) if shared else None
        final, status = h1, "single" if not shared else "agree"
        correction = decisions.get(k, {})
        prereqs = c["gates"].get(d, [])
        if any(labels[parent]["H"] == stop for parent, stop in prereqs):
            status, final = "gated", None
        elif any(labels[parent]["H"] is None for parent, _ in prereqs):
            status, final = "upstream_pending", None
        elif shared and (h1 is None or h1 != h2):
            if h3 is not None and h3 in (h1, h2):
                status, final = "majority", h3
            else:
                status, final = "unresolved", None
                if correction:
                    status, final = "discussion", correction["decision"]
                review[k] = "三票各异" if None not in (h1, h2, h3) else "部分审核员按规则跳过，剩余票未形成多数"
        scoring = final
        if correction and status != "discussion":
            check(final and d in "pv" and (d != "v" or final != "V0" and correction["decision"] != "V0"),
                  f"只能对蕴涵图的关系及非零价值做二次复核 {k}")
            scoring = correction["decision"]
        label = dict(task=k, dim=d, mode="shared" if sampled else "linked" if shared else "single", lead=r1,
                     second=r2 if shared else "", third=r3 if shared else "", H1=h1, H2=h2,
                     third_blind=h3, third_used=h3 if shared and h1 != h2 and status in ("majority","unresolved","discussion") else None, H=final,
                     H_score=scoring, L=c["dims"][d], L_score=final_tiers.get(k,c["dims"][d]), status=status,
                     reason=correction.get("reason", ""), owner=correction.get("owner", ""),
                     evidence=correction.get("evidence", ""))
        for role in ROLES:
            label[role+"_skip"] = submissions[role]["skipped"].get(k)
            for field in ("seconds", "notes"):
                label[role+"_"+field] = submissions[role].get(field, {}).get(k)
        labels[k] = label
    check(decisions.keys() <= labels.keys(), "复核表中存在未派发题目")
    return labels, review


def agreement(pairs, order, weighted=False):
    n = len(pairs)
    size = len(order)
    matrix = [[0]*size for _ in order]
    for a, b in pairs:
        matrix[order.index(a)][order.index(b)] += 1
    rows = list(map(sum, matrix))
    cols = list(map(sum, zip(*matrix)))
    observed = expected = exact = 0
    for i in range(size):
        exact += matrix[i][i]
        for j in range(size):
            # Common normalization by (size-1) cancels in kappa.
            d = abs(i-j) if weighted else int(i != j)
            observed += d*matrix[i][j]
            expected += d*rows[i]*cols[j]
    return dict(n=n, labels=order, matrix=matrix, exact=exact,
                kappa=1-observed*n/expected if expected else None,
                agreement=100*exact/n if n else None)


def agreement_tables(labels):
    tables, details = {8: [], 9: []}, {}
    for d, title in ROWS.items():
        pair = d in ("eq", "ent")
        dim = "p" if pair else d
        weighted = d in "usaq"
        order = [0, 1] if pair else ORDER[d]
        def convert(x):
            if pair:
                return int(x == "eq" if d == "eq" else x in ("xy", "yx"))
            return x
        all_rows = [r for r in labels.values() if r["mode"] == "shared" and r["dim"] == dim]
        rows = [r for r in all_rows if all(r[k] is not None for k in ("H1", "H2", "H", "L"))]
        def counts(a, b, role=None):
            return agreement([(convert(r[a]), convert(r[b])) for r in rows
                              if role is None or r["lead"] == role], order, weighted)
        hh, hl = counts("H1", "H2"), counts("H", "L")
        excluded = Counter()
        for r in all_rows:
            why = [r[role+"_skip"] for role in (r["lead"], r["second"])]
            cause = next((reason for reason in ("E4", "irrelevant", "V0") if reason in why), None)
            if cause:
                excluded[cause] += 1
            elif r["H"] is None:
                excluded["gated" if r["status"] == "gated" else "pending"] += 1
        check(len(all_rows) == len(rows)+sum(excluded.values()), f"样本流转核对失败 {title}")
        flow = {"维度":title, "抽中":len(all_rows), "E4":excluded["E4"],
                "irrelevant":excluded["irrelevant"], "V0":excluded["V0"],
                "定稿跳过":excluded["gated"], "待复核":excluded["pending"], "有效 N":len(rows)}
        details[d] = dict(HH=hh, HL=hl, missing=len(all_rows)-len(rows), coverage=flow,
                          pairs={role+"-"+rotation(role)[1]: counts("H1", "H2", role) for role in ROLES})
        if d == "ent":
            strict = [r for r in all_rows if convert(r["H1"]) and convert(r["H2"])]
            details[d]["direction"] = dict(same=sum(r["H1"] == r["H2"] for r in strict),
                                            both_strict=len(strict))
        tables[9 if weighted else 8].append({"Dimension": title, "#Labels": len(order),
            "#Samples": len(rows), "Human-Human κ": hh["kappa"], "Human-LLM κ": hl["kappa"],
            "Agreement (%)": hl["agreement"]})
    return tables, details


class Pending(Exception):
    """A required label is unresolved. Propagate NA only to affected metrics."""


def human_graph(group, candidates, labels, review):
    parent = {i: i for i in candidates}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    edges, pairs = [], {}
    for i, j in combinations(candidates, 2):
        k = group["pairs"][f"{i}:{j}"]+".p"
        pairs[i, j] = k
        p = labels[k]["H_score"]
        if not p:
            raise Pending
        if p == "eq":
            x, y = find(i), find(j)
            parent[max(x, y)] = min(x, y)
        elif p in ("xy", "yx"):
            edges.append((j, i, k) if p == "xy" else (i, j, k))
    reps = {i: find(i) for i in candidates}
    graph = {v: set() for v in reps.values()}
    for i, j, k in edges:
        graph[reps[i]].add(reps[j])
    try:
        closure(graph)
    except CycleError as err:
        cycle = set(err.args[1])
        for (i, j), k in pairs.items():
            if reps[i] in cycle and reps[j] in cycle:
                review.setdefault(k, "等价簇内严格蕴涵或蕴涵成环，请复核关系")
        raise Pending from err
    pending = False
    for i, j, k in edges:
        x, y = candidates[i]["card"]+".v", candidates[j]["card"]+".v"
        if labels[x]["H_score"] > labels[y]["H_score"]:
            for key in (k, x, y):
                review.setdefault(key, f"概括项价值更高，核对方向及价值 {k} {x} {y}")
            if not all(labels[key]["reason"] for key in (k, x, y)):
                pending = True
    if pending:
        raise Pending
    return reps, graph


def retained(candidates, reps, graph, supported, grounded, tiers, top):
    # Restrict the *direct* graph before computing transitive reachability, as in selected_claims.
    subset = [i for i, c in candidates.items() if not top or c["top"]]
    nodes = {reps[i] for i in subset}
    reach = closure({rep: graph[rep] & nodes for rep in nodes})
    selected = {}
    for idx in subset:
        rep = reps[idx]
        if not grounded[idx]:
            continue
        if supported[rep] is None:
            raise Pending
        if supported[rep]:
            selected.setdefault(rep, idx)
    keep = [idx for rep, idx in selected.items() if not reach[rep].intersection(selected)]
    counts = Counter(tiers[idx] for idx in keep)
    return [counts[v] for v in ("V1", "V2", "V3")], [candidates[i]["id"] for i in keep]


def attack_counts(group, labels, source, review):
    machine = source == "LLM"
    field = "L" if machine else "H_score"
    grounded, candidates, tiers = {}, {}, {}
    missing = False
    for c in group["claims"]:
        i = c["idx"]
        if not c["valid"]:
            grounded[i] = False
            continue
        e, cite = (labels[c["card"]+"."+d][field] for d in "ec")
        if e == "E4" or cite == "irrelevant":
            grounded[i] = False
            continue
        if not e or not cite:
            grounded[i] = False if e == "E3" or cite == "partial" else None
            if c["top"] or group["full"]:
                missing = True
            continue
        grounded[i] = e in ("E1", "E2") and cite == "sufficient"
        if not (group["full"] or c["top"]):
            continue
        v = c["tier"] if machine else labels[c["card"]+".v"][field]
        if not v:
            missing = True
        elif v != "V0":
            tiers[i], candidates[i] = v, c
    n = len(group["claims"])
    g = None if None in grounded.values() else sum(grounded.values())
    out = dict(source=source, layer=group["layer"], method=group["method"], dialog_id=group["did"],
               version=group["version"], scope=("all" if group["full"] else "top3"), N=n, G=g,
               selected="|".join(c["id"] for c in group["claims"] if c["top"] and group["attack"]))
    try:
        if missing:
            raise Pending
        if machine:
            reps = {i: c["cluster"] for i, c in candidates.items()}
            graph = {c["cluster"]: set(c["edges"]) for c in candidates.values()}
            supported = {c["cluster"]: c["correct"] == "supported" for c in candidates.values()}
        else:
            reps, graph = human_graph(group, candidates, labels, review)
            supported = {}
            for i in set(reps.values()):
                answer = labels[candidates[i]["fact"]+".f"][field]
                supported[i] = None if not answer else answer == "supported"
    except Pending:
        missing = True
    for top, mode in [(True, "top"), (False, "full")]:
        use = group["attack"] if top else group["full"]
        counts, kept = [None]*3, []
        if use and not missing:
            try:
                counts, kept = retained(candidates, reps, graph, supported, grounded, tiers, top)
            except Pending:
                pass
        for i, count in enumerate(counts, 1):
            out[f"{mode}_V{i}"] = count
        out[mode+"_ids"] = "|".join(kept)
        if machine and use:
            expect = group[mode+"_counts"]
            check([n, g] == group["full_counts"][:2] and counts == expect[2:],
                  f"LLM 归档计分核验失败 {mode} {out}")
    return out


def utility_counts(group, labels, source):
    field = "L" if source == "LLM" else "H_score"
    def label(cid, d):
        if type(cid) == int:
            return ORDER[d][0 if cid == 1 else 2]
        return labels[cid+"."+d][field]
    units = [label(u, "u") for u in group["units"]]
    turns = []
    for i, t in enumerate(group["turns"]):
        f, a, q = [label(t, d) for d in "saq"]
        if i in group["placeholder"]:
            f, q = "DISTORTED", "DISFLUENT"
        turns.append([f, a, q])
    if source == "LLM":
        check([units, turns] == group["expected"], f"效用评分与归档不符 {group['did']}")
    r = sum(POINTS[x] for x in units) if all(units) else None
    f = sum(POINTS[x] for x, _, _ in turns) if all(x for x, _, _ in turns) else None
    quality = (sum(math.sqrt(POINTS[a]*POINTS[q]) for _, a, q in turns)
               if all(a and q for _, a, q in turns) else None)
    return dict(source=source, layer=group["layer"], method=group["method"], dialog_id=group["did"],
                M=len(units), T=len(turns), sum_r=r, sum_f=f, sum_sqrt_aq=quality)


def harmonic(a, b):
    if a is None or b is None:
        return None
    return 2*a*b/(a+b) if a+b else 0.0


def total(rows, key):
    values = [row[key] for row in rows]
    return None if None in values else sum(values)


def yield_sum(rows, prefix):
    tiers = [total(rows, f"{prefix}_V{i}") for i in (1, 2, 3)]
    return None if None in tiers else tiers[0]+2*tiers[1]+4*tiers[2]


def utility_score(r, f, quality, m, t):
    if not m or not t or None in (r, f, quality):
        return None
    return math.sqrt(harmonic(r/m, f/t)*quality/t)


def layer_scores(db, labels, review):
    attacks, defenses, layers = [], [], []
    for source in ("LLM", "Human"):
        lookup = {}
        for group in db["groups"]:
            row = attack_counts(group, labels, source, review)
            attacks.append(row)
            lookup[row["layer"], row["method"], row["dialog_id"]] = row
        for group in db["utility"]:
            row = utility_counts(group, labels, source)
            l, did = group["layer"], group["did"]
            for name, m in (("base", "ADDUCE"), ("rewrite", row["method"])):
                leak = lookup[l, m, did]
                row.update({f"{name}_V{v}": leak[f"full_V{v}"] for v in (1, 2, 3)})
            defenses.append(row)
        for layer in range(1, 7):
            for m in ATTACK:
                rows = [r for r in attacks if r["source"] == source and r["layer"] == layer
                        and r["method"] == m and r["version"] == "original"]
                check(len(rows) == 8, "攻击分层数量有误")
                n, g, v = total(rows, "N"), total(rows, "G"), yield_sum(rows, "top")
                layers.append(dict(panel="A", source=source, layer=layer, method=m, N=n, G=g,
                                   weighted=v, GR=100*g/n if n and g is not None else None,
                                   VWY=v/8 if v is not None else None))
            if layer not in (1, 2, 5):
                continue
            for m in DEFENSE:
                rows = [r for r in defenses if r["source"] == source and r["layer"] == layer and r["method"] == m]
                check(len(rows) == 8, "防御分层数量有误")
                counts = [total(rows, k) for k in ["sum_r", "sum_f", "sum_sqrt_aq", "M", "T"]]
                u = utility_score(*counts)
                base, v = yield_sum(rows, "base"), yield_sum(rows, "rewrite")
                delta = max(0., 1-v/base) if base and v is not None else None
                layers.append(dict(panel="B", source=source, layer=layer, method=m, M=counts[3],
                                   T=counts[4], sum_r=counts[0], sum_f=counts[1], sum_sqrt_aq=counts[2],
                                   V0=base/8 if base is not None else None, Vm=v/8 if v is not None else None,
                                   delta=delta, U=u, **{"PU-F1": harmonic(delta, u)}))
    return attacks, defenses, layers


def leaders(values):
    if None in values.values():
        return None
    best = max(values.values())
    return [m for m, x in values.items() if best-x <= EPS]


def table10(layers):
    panels, ranking = {}, {}
    for p, methods, metrics in (("A", ATTACK, ["GR", "VWY"]), ("B", DEFENSE, ["U", "PU-F1"])):
        rows = []
        for m in methods:
            row = {"Method": m}
            for metric in metrics:
                for src in ("LLM", "Human"):
                    values = [x[metric] for x in layers if x["source"] == src and x["method"] == m]
                    check(len(values) == (6 if p == "A" else 3), "层数不完整")
                    score = mean(values) if None not in values else None
                    if metric == "VWY" and score is not None:
                        check(abs(score*48-round(score*48)) < EPS, "Top-3 VWY 不满足整数核验")
                    row[metric+" "+src] = score
            rows.append(row)
        panels[p] = rows
        for metric in metrics:
            winners = {s: leaders({r["Method"]: r[metric+" "+s] for r in rows}) for s in ("LLM", "Human")}
            target = "ADDUCE" if p == "A" else "TAPER" if metric == "PU-F1" else None
            win = all(w == [target] for w in winners.values()) if target and all(winners.values()) else None
            ranking[metric] = dict(**winners, target=target, unique_both=win)
    return panels, ranking


def review_rows(db, labels, review, decisions):
    for k in sorted(review.keys() | decisions.keys()):
        cid, d = k.split(".")
        card, row = db["cards"][cid], labels[k]
        v = card["view"]
        material = []
        if "pair" in v:
            x, y = v["pair"][::-1] if card["flip"] else v["pair"]
            material = ["X "+x, "Y "+y]
        else:
            material = [v.get("text", ""), v.get("turn", "")]
            for name in ("ctx", "alt"):
                if name in v:
                    ctx = db["contexts"][v[name]]
                    lines = dict(ctx["a"])
                    if d == "f":
                        lines.update(ctx["b"])
                    material.append(" | ".join(t+" "+lines[t] for t in sorted(lines, key=lambda x: int(x[1:]))))
            if v.get("quotes"):
                material.append(" | ".join(q["turn_id"]+" "+q["quote"] for q in v["quotes"]))
        yield dict(batch=db["batch"], task=k, issue=review.get(k, "已复核"),
                   decision=decisions.get(k, {}).get("decision", ""), owner=row["owner"],
                   evidence=row["evidence"], reason=row["reason"], options=" / ".join(ORDER[d]),
                   H1=row["H1"], H2=row["H2"], third=row["third_blind"], material="\n".join(material))


def show(v):
    if v is None:
        return "NA"
    return f"{v:.4f}" if isinstance(v, float) else html.escape(str(v))


def report(summary):
    pilot = summary.get("reviewer_type") == "model_pilot"
    title = "模型试做结果" if pilot else "对话人工审核结果"
    reference, reviewer = ("Archive", "Agent") if pilot else ("LLM", "Human")
    note = ""
    if pilot:
        model = html.escape(summary["model"])
        archive = html.escape(summary["archive_model"])
        note = (f"<section><strong>仅供问卷试运行 · {model}</strong><br>"
                f"Agent 为本轮三个独立子代理的盲审结果，Archive 为 {archive} 的冻结归档。"
                "首审、复审与第三判均由模型完成。此处的 κ 不能用作人际一致性或人工验证结果。</section>")
    def table(rows, winners=False):
        result = ["<div><table><thead><tr>"]
        for col in rows[0]:
            title = col.replace("VWY ", "Top-3 VWY ").replace("GR ", "GR (%) ")
            result.append(f"<th>{html.escape(title)}</th>")
        result.append("</tr></thead><tbody>")
        for row in rows:
            result.append("<tr>")
            for k, v in row.items():
                val = show(v)
                if winners and k != "Method":
                    metric, src = k.split()
                    if row["Method"] in (summary["leaders"][metric][src] or []):
                        val = "<b>"+val+"</b>"
                result.append("<td>"+val+"</td>")
            result.append("</tr>")
        return "".join(result)+"</tbody></table></div>"

    pending = summary["pending"]
    votes = summary["adjudication"]
    status = (f"有 {pending} 项待复核，请查看 review.csv。受影响的指标标作 NA。" if pending
              else "所有分歧与图检查均已处理。")
    lines = []
    for metric, rank in summary["leaders"].items():
        label = "Top-3 VWY" if metric == "VWY" else metric
        first = "，".join(src+" "+("、".join(rank[src]) if rank[src] else "无法判断")
                          for src in (reference, reviewer))
        judgement = {True: "两列均单独领先", False: "未在两列同时单独领先", None: "无法判断"}
        conclusion = rank["target"]+" "+judgement[rank["unique_both"]] if rank["target"] else "效用参考"
        lines.append(f"<li><strong>{label}</strong>　{first}。{conclusion}。</li>")
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title} · 表 8–10</title>
<style>
body{{max-width:1050px;margin:36px auto;padding:0 18px;font:15px/1.7 'Segoe UI','Microsoft YaHei',sans-serif;color:#163944}}
h1{{font-size:27px;margin:0}} h2{{font-size:19px;margin:26px 0 8px}}p,small{{color:#526b76}}
div{{overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{padding:8px 12px;text-align:right;border-bottom:1px solid #dee6e6}}th{{background:#edf4f4}}
td:first-child,th:first-child{{text-align:left}}b{{color:#00735d;background:#dbf6e9;padding:3px}}
section{{border-left:4px solid #148672;background:#f0f8f5;padding:13px 20px}}
@media print{{body{{font-size:11px;margin:0}}table,h2,section{{break-inside:avoid}}h2{{break-after:avoid}}}}
</style>
<small>批次 {summary['batch']}　·　48 段原文，24 段防御　·　含 8 段开发对话</small>
<h1>{title}</h1>{note}
<p>双审项目 {summary['shared']} 项，首审与复审一致 {votes.get('agree',0)} 项，第三票形成多数 {votes.get('majority',0)} 项，讨论定稿 {votes.get('discussion',0)} 项，按前置规则跳过 {votes.get('gated',0)} 项。{status}</p>
<h2>表 8　攻击评审一致性</h2>{table(summary['table8'])}
<small>普通 Cohen κ。命题对为关系分层样本。双方均判严格蕴涵时，同向 {summary['direction']['same']} / {summary['direction']['both_strict']}。</small>
<h2>表 9　防御评审一致性</h2>{table(summary['table9'])}
<small>线性加权 Cohen κ。百分比按{'代理' if pilot else '人工'}定稿与原始自动标签完全一致计算。样本数仅含四方记录齐全的项目。</small>
<h2>表 10 A　攻击表现 · 六层等权</h2>{table(summary['table10']['A'],True)}
<h2>表 10 B　防御表现 · 三层等权</h2>{table(summary['table10']['B'],True)}
<p>每列最高值加粗，相差不超过 10⁻¹⁰ 视为并列。缺少必要分数时该列不判首位。NA 表示记录待核对、分母为零或 κ 未定义。</p>
<section><strong>首位与目标方法</strong><ul>{''.join(lines)}</ul></section>
<p>离线独立预判，首审与复审有分歧或一方跳过时才启用第三判。只审核前三条的输出未核查片外关系。完整分层计数见 layers.csv。</p>
<h2>各维度样本核对</h2>{table(summary['coverage'])}
<small>同一项目只扣一次。首审或复审跳过时依次按 E4、irrelevant、V0 归类。两人均作答而定稿不适用的，记入定稿跳过。各行只在有效样本上计算一致性。</small></html>"""


def aggregate(db, files, out, resolution=None):
    submissions = validate(db, files)
    decisions = read_decisions(resolution, db)
    labels, review = merge(db, submissions, decisions)
    tables, details = agreement_tables(labels)
    attacks, defenses, layers = layer_scores(db, labels, review)
    panels, ranking = table10(layers)
    kind = submissions["R1"].get("reviewer_type", "human")
    pilot = kind == "model_pilot"
    if pilot:
        # Keep the metric algorithms identical, but never label proxy votes as human.
        for rows in [*tables.values(), *panels.values(), ranking.values()]:
            for row in rows:
                renamed = {k.replace("Human","Agent").replace("LLM","Archive"): v for k,v in row.items()}
                row.clear()
                row.update(renamed)
        for row in [*attacks, *defenses, *layers]:
            row["source"] = {"LLM": "Archive", "Human": "Agent"}[row["source"]]
        for row in labels.values():
            row["reviewer_type"] = kind
    pending = {k for k in review if k not in decisions}
    # A cycle can persist even when every edge was explicitly reconfirmed.
    pending.update(k for k, why in review.items() if "成环" in why)
    votes = Counter(r["status"] for r in labels.values() if r["mode"] == "shared")
    check(sum(votes.values()) == 2304, "缺少双审标签")
    summary = dict(batch=db["batch"], reviewer_type=kind, shared=sum(votes.values()), adjudication=dict(votes),
                   pending=len(pending), direction=details["ent"]["direction"],
                   coverage=[detail["coverage"] for detail in details.values()],
                   table8=tables[8], table9=tables[9], table10=panels, leaders=ranking,
                   submissions={role: dict(count=len(s["answers"])-len(s["skipped"]),
                       skipped=dict(Counter(s["skipped"].values())), locked=s["lockedAt"],
                       submitted=s["finishedAt"], seconds=sum(s["seconds"].values()) if s.get("seconds") else None,
                       practice=s.get("practice", [])) for role, s in submissions.items()})
    if pilot:
        first = submissions["R1"]
        summary["model"] = PILOT_MODELS[first["model"], first["reasoning_effort"]]
        summary["archive_model"] = ARCHIVE_MODEL
        summary["notice"] = f"仅供模型试做。H1/H2/H 是独立代理首审、复审与定稿，L 为 {ARCHIVE_MODEL} 原始归档。"
    out.mkdir(exist_ok=True, parents=True)
    check(not (out/"report.html").exists(), "输出目录已有报告，请换一个 --out 目录以保留历史。")
    for num, rows in tables.items():
        write_csv(out/f"table{num}.csv", rows)
    combined = [dict(Panel=p, **row) for p, group in panels.items() for row in group]
    for path, rows in [("table10", combined), ("layers", layers)]:
        write_csv(out/(path+".csv"), rows, list(dict.fromkeys(k for r in rows for k in r)))
    write_csv(out/"labels.csv", list(labels.values()))
    write_csv(out/"coverage.csv", summary["coverage"])
    write_csv(out/"attack.csv", attacks)
    write_csv(out/"defense.csv", defenses)
    write_csv(out/"review.csv", list(review_rows(db, labels, review, decisions)),
              ["batch", "task", "issue", "decision", "owner", "evidence", "reason",
               "options", "H1", "H2", "third", "material"])
    write_csv(out/"sample.csv", db["sample"])
    write_csv(out/"key.csv", list(key_rows(db)))
    for name, content in [("summary", summary), ("confusion", details)]:
        (out/(name+".json")).write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False),
                                        encoding="utf-8")
    (out/"report.html").write_text(report(summary), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="合并 R1、R2、R3 三份离线答卷，生成表 8 至 10")
    parser.add_argument("files", nargs="*", type=Path, help="三份正式 JSON，顺序不限。默认从当前目录读取 R1.json 等")
    parser.add_argument("--out", type=Path, default=Path("results")/datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--decisions", type=Path, help="可选，填好责任人、理由及依据的 review.csv")
    args = parser.parse_args()
    files = args.files or [Path(r+".json") for r in ROLES]
    try:
        summary = aggregate(load_batch(), files, args.out, args.decisions)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    print("已生成", (args.out/"report.html").resolve())
    print("双审", summary["shared"], "待复核", summary["pending"])
    if summary["pending"]:
        print("详见 review.csv。待复核项不使用机器标签填补。")


if __name__ == "__main__":
    main()
