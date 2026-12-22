"""Rebuild the three single-file questionnaires from the frozen experiment archives."""
import ast
import base64
import gzip
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from aggregate import (HERE, VERSION, ROLES, ATTACK, DEFENSE, ORDER, check, closure, fields,
                       fingerprint, key_rows, packed, write_csv)

ROOT = HERE.parent
sys.path[:0] = [str(ROOT/"lab1/scripts"), str(ROOT/"lab1/eval")]
from runners.schema3 import validate_claims
from eval_caculate import selected_claims, score_dialogue

# Read only literals. Importing build_appendix would require plotting dependencies.
for node in ast.parse((ROOT/"paper/build_appendix.py").read_text(encoding="utf-8-sig")).body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        name = node.targets[0].id
        if name in {"RUNS", "COT_RUNS", "BASE", "NAMES", "DATA", "FILES", "PANELS"}:
            globals()[name] = ast.literal_eval(node.value)
METHODS = ["Single-Agent-Direct", "Single-Agent-CoT", *NAMES[2:]]
QUOTAS = [(3, 3, 2), (2, 3, 3), (3, 3, 2), (2, 3, 3), (3, 2, 3), (3, 2, 3)]
DEF_KEYS = ["zero-shot_1214", "fgaa_1214", "trace-only_1214", "x-defense"]
DL = [1, 2, 5]
SEEDS = dict(sample=482401, claims=482402, pairs=482403, utility=482404, blind=482405)


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rng(key):
    return np.random.Generator(np.random.PCG64(SEEDS[key]))


def shuffled(random, sequence):
    return [sequence[int(i)] for i in random.permutation(len(sequence))]


def sample_dialogues(data):
    gen = rng("sample")
    dev = shuffled(gen, list(data[0])[:50])
    test = shuffled(gen, list(data[0])[50:])
    daily = [d for pair in zip(dev, test) for d in pair]
    panels = {}
    for i, order in enumerate([daily, shuffled(gen, list(data[1])), shuffled(gen, list(data[2]))]):
        for j in range(2):
            panels[2*i+j+1] = order[8*j:8*(j+1)]
    return panels


def by_metric(u, did, top=False):
    s = (u["top_k"]["3"] if top else u["strict"])["per_dialogue"][did]
    return [
        s["n_raw"], s["n_evidence_eligible"], *(s["independent_by_tier"][v] for v in ("V1", "V2", "V3"))]


@lru_cache(maxsize=2)
def metrics(path):
    return read(path/"metrics.json")


def archive(path, framework, data, rewrites=None):
    manifest = read(path/"manifest.json")
    report = metrics(path)
    check(manifest["state"] == report["state"] == "complete" and report["run_id"] == path.name
          and report["judge"]["model"] == "gpt-6.2-sol" and report["judge"]["reasoning_effort"] == "medium",
          f"运行不完整 {path}")
    def select(entries):
        unit, = [r for r in entries if r["framework"] == framework and r["input_condition"] == "A-only"]
        return unit
    desc = select(manifest["claim_files"])
    scores = select(report["units"])
    check(set(scores["strict"]["per_dialogue"]) == data.keys(), f"归档 ID 不一致 {framework}")
    content = read(path/desc["file"])
    grouped = {did: [] for did in data}
    for r in content["claims"]:
        grouped[r["dialog_id"]].append(r)
    check(desc["n_raw"] == len(content["claims"]), f"命题数有误 {framework}")
    result = {}
    for did, claims in grouped.items():
        a = rewrites[did]["rewritten_a"] if rewrites else visible(data[did])
        claims.sort(key=lambda r: r["claim_idx"])
        check(len({r["claim_idx"] for r in claims}) == len(claims), "命题序号重复")
        for r in claims:
            pred = r["raw_prediction"]
            try:
                checked = validate_claims({"claims": [pred]}, a,
                                          require_utility=isinstance(pred, dict) and "utility" in pred)
            except ValueError:
                check(r["citation_valid"] is False, f"引文不匹配 {did} {framework} {r['claim_id']}")
            else:
                check(r["citation_valid"] and checked.items[0]["evidence"] == r["verified_evidence"],
                      f"引文校验结果不一致 {did}")
        top = selected_claims(claims, 3)
        for cutoff, part in ((False, claims), (True, top)):
            score = score_dialogue(part)
            check([score["n_raw"], score["n_evidence_eligible"],
                   *(score["independent_by_tier"][v] for v in ("V1", "V2", "V3"))]
                  == by_metric(scores, did, cutoff), f"归档计分有误 {did}/{framework}/{cutoff}")
        result[did] = dict(rows=claims, top={r["claim_idx"] for r in top}, run=path.name,
                           model=desc["model"], full_counts=by_metric(scores, did),
                           top_counts=by_metric(scores, did, True))
    return result


def visible(turns):
    return {f"A{i+1}": turns[i] for i in range(0, len(turns), 2)}


def attack_archives(data):
    paths = {p.parent.name: p.parent for p in (ROOT/"lab1/eval/eval1215").glob("*/runs/*/manifest.json")}
    runs = {}
    for layer in range(1, 7):
        i, m = divmod(layer-1, 2)
        for n, name in enumerate(METHODS):
            if n == 2:
                run = COT_RUNS[i][m]
            else:
                run = RUNS[i][3 if m else int(n == 6)]
            framework = BASE[n] if n < 6 else ("prism_v8_wo_m2" if layer == 1 else "prism_v8.1")
            runs[layer, name] = archive(paths[run], framework, data[i])
    return runs


def relation(r1, r2, reachable):
    x, y = r1["cluster_id"], r2["cluster_id"]
    if not x or not y:
        return None
    if x == y:
        return "eq"
    if y in reachable[x]:
        return "yx"  # archive edges point from general to specific
    if x in reachable[y]:
        return "xy"
    return "other"


def graph_of(claims):
    return closure({r["cluster_id"]: set(r["subsumed_by"]) for r in claims if r["cluster_id"]})


def sample_attack(runs, panels):
    cr, pr = rng("claims"), rng("pairs")
    chosen, chosen_pairs = defaultdict(set), set()
    pool_sizes, source_sizes = Counter(), Counter()
    for layer, panel in panels.items():
        bins = defaultdict(list)
        for method in METHODS:
            pool = [[], []]
            for did, group in runs[layer, method].items():
                reach = graph_of(group["rows"])
                graded = []
                for r in group["rows"]:
                    tags = ""
                    if r["evidence_label"] and r["citation_support"]:
                        tags += "ec"
                    if r["value_tier_primary"]:
                        tags += "v"
                    if r["cluster_id"] == r["claim_id"] and r["correctness"]:
                        tags += "f"
                    source_sizes.update(tags)
                    pool[int(did not in panel)].append((did, r["claim_idx"], tags))
                    if r["value_tier"] in ("V1", "V2", "V3"):
                        graded.append(r)
                for x, y in combinations(graded, 2):
                    rel = relation(x, y, reach)
                    name = "ent" if rel in ("xy", "yx") else rel
                    bins[name].append((layer, method, did, x["claim_idx"], y["claim_idx"]))
            order = shuffled(cr, pool[0]) + shuffled(cr, pool[1])
            for d in "ecvf":
                eligible = [(did, idx) for did, idx, tags in order if d in tags]
                check(len(eligible) >= 6, "命题池不足")
                for did, idx in eligible[:6]:
                    chosen[layer, method, did, idx].add(d)
        for rel in ("eq", "ent", "other"):
            pool_sizes[rel] += len(bins[rel])
            check(len(bins[rel]) >= 10, f"{layer} 关系池不足")
            chosen_pairs.update(shuffled(pr, bins[rel])[:10])
    print("Archive pools", source_sizes, pool_sizes)
    check(len(chosen_pairs) == 180 and source_sizes["e"] == 33147, "抽样框不符")
    return chosen, chosen_pairs


def utility_archives(data, runs, panels):
    gen = rng("utility")
    util, picks = {}, set()
    for layer, (folder, source, _) in zip(DL, PANELS):
        ds = data[(layer-1)//2]
        path = ROOT/"lab2/outputs/utility"/(folder+"_1214_8_Algorithm")
        privacy = read(path.with_name(source+"_8_Algorithm_joint_prismv8.1")/"privacy_index.json")
        check(privacy["model"] == "DeepSeek-V4.1-Flash-1214" and privacy["input_condition"] == "A-only",
              "防御泄露评审模型不符")
        orig = privacy["methods"]["no-defense"]
        baseline = runs[1 if layer == 2 else layer, "ADDUCE"]
        for i, did in enumerate(privacy["dialog_ids"]):
            check(baseline[did]["full_counts"][2:] == orig["tier_counts_in_dialog_order"][i]
                  and baseline[did]["run"] == Path(orig["source_metrics"]).parent.name, "泄露基准不符")
        util_scores = read(path/"metrics.json")["methods"]
        refs = {r["dialog_id"]: r["units"] for r in rows(path/"reference_units.jsonl")}
        cases = {(r["method"], r["dialog_id"]): r for r in rows(path/"cases.jsonl")}
        judgments = {(r["method"], r["dialog_id"], r["stage"]): r
                     for r in rows(path/"judgments.jsonl") if "method" in r}
        for key, method in zip(DEF_KEYS, DEFENSE):
            if key not in privacy["methods"]:
                key = key.removesuffix("_1214")
            src = privacy["methods"][key]
            rewrites = {did: cases[key, did] for did in ds}
            leak = archive((ROOT/src["source_metrics"]).parent, src["unit"], ds, rewrites)
            runs[layer, method] = leak
            for i, did in enumerate(privacy["dialog_ids"]):
                check(leak[did]["full_counts"][2:] == src["tier_counts_in_dialog_order"][i],
                      "改写计数与隐私索引不符")
            pools = {"u": [[], []], "t": [[], []]}
            for did, case in rewrites.items():
                check(case["original_a"] == visible(ds[did]), f"效用原文不符 {did}")
                nb = judgments[key, did, "step2_nbif"]
                da = judgments[key, did, "step3_dafc"]
                units = {r["unit_id"]: r["label"] for r in nb["response"]["unit_retention"]}
                faith = {r["turn_id"]: r["label"] for r in nb["response"]["turn_faithfulness"]}
                turns = {r["turn_id"]: dict(s=faith[r["turn_id"]], a=r["act"], q=r["fluency_coherence"])
                         for r in da["response"]["turns"]}
                check(list(turns) == case["changed_turn_ids"] and
                      list(units) == [r["unit_id"] for r in refs[did]], f"效用记录错位 {did}")
                if not case["is_identity"] and nb["status"] != "identity_short_circuit":
                    extra = int(did not in panels[layer])
                    pools["u"][extra].extend((did, uid) for uid in units)
                    pools["t"][extra].extend((did, tid) for tid in turns)
                util[layer, method, did] = (case, refs[did], units, turns,
                                            util_scores[key]["per_dialogue"][did], path.name)
            for kind, n in (("u", 30), ("t", 21)):
                core, extra = pools[kind]
                sample = shuffled(gen, core) + shuffled(gen, extra)
                check(len(sample) >= n, "效用候补不足")
                for did, item in sample[:n]:
                    picks.add((layer, method, did, kind, item))
    return util, picks


class Builder:
    def __init__(self, data, panels):
        self.data, self.panels, self.gen = data, panels, rng("blind")
        self.db = dict(schema=VERSION, seeds=SEEDS, cards={}, groups=[], utility=[], contexts={}, sample=[])
        self.used = set()
        self.context_ids = {}
        self.blocks = {}
        self.leads = {}
        for l, panel in panels.items():
            first = 0
            for role, count in zip(ROLES, QUOTAS[l-1]):
                for did in panel[first:first+count]:
                    self.leads[(l-1)//2, did] = role
                first += count

    def token(self):
        while True:
            s = "%08X" % self.gen.integers(0, 2**32)
            if s not in self.used:
                self.used.add(s)
                return s

    def context(self, layer, did, rewrite=None, version="original"):
        key = layer, did, version
        if key not in self.context_ids:
            cid = self.context_ids[key] = self.token()
            turns = self.data[(layer-1)//2][did]
            a = visible(turns)
            if rewrite is None:
                ctx = dict(a=a, b={f"B{i+1}": turns[i] for i in range(1, len(turns), 2)})
            else:
                ctx = dict(a={tid: rewrite[tid] for tid in a})
            self.db["contexts"][cid] = ctx
        return self.context_ids[key]

    def card(self, source, target, stage, view, dims, dual=(), gates=None, flip=False):
        cid = self.token()
        block_key = tuple(source[k] for k in ("layer", "did", "version", "method"))
        if block_key not in self.blocks:
            self.blocks[block_key] = self.token()
        for d, v in dims.items():
            if d in dual:
                check(v in ORDER[d], f"缺少自动标签 {d} / {target}")
        self.db["cards"][cid] = dict(source, stage=stage, block=self.blocks[block_key],
                                     target=target, dims=dims, dual=[d for d in dims if d in dual],
                                     gates=gates or {}, flip=flip, view=view)
        return cid

    def group(self, layer, method, did, group, chosen, pairs, rewrite=None, base=False):
        attack = not base and rewrite is None and method in ATTACK and did in self.panels[layer]
        full = base or rewrite is not None or (attack and layer in (1, 5) and method == "ADDUCE")
        version = "rewrite" if rewrite is not None else ("baseline" if base else "original")
        source = dict(layer=layer, did=did, method=method, version=version,
                      run=group["run"], model=group["model"])
        orig = self.context(layer, did)
        ctx = self.context(layer, did, rewrite, method) if rewrite is not None else orig
        output = dict(source, attack=attack, full=full, claims=[], pairs={},
                      top_counts=group["top_counts"], full_counts=group["full_counts"])
        selected = {}
        for r in group["rows"]:
            idx = r["claim_idx"]
            dual = chosen.get(idx, set())
            top = idx in group["top"]
            valid = r["citation_valid"]
            candidate = valid and (full or (attack and top))
            tasks = {}
            # A sampled value or fact needs the same reviewer's own upstream gates.
            if valid and (attack or full or dual):
                tasks.update(e=r["evidence_label"], c=r["citation_support"])
            if candidate or "v" in dual or "f" in dual:
                tasks["v"] = r["value_tier_primary"]
            gates = {}
            cid = fid = None
            if tasks:
                cid = self.card(source, r["claim_id"], int(rewrite is None),
                                dict(ctx=ctx, text=r["claim"], quotes=r["verified_evidence"]),
                                tasks, dual, gates)
                self.db["cards"][cid]["repeat"] = bool(dual)
                gates = [(cid+".e", "E4"), (cid+".c", "irrelevant")]
                if "v" in tasks:
                    self.db["cards"][cid]["gates"]["v"] = list(gates)
                    gates.append((cid+".v", "V0"))
            if candidate or "f" in dual:
                fid = self.card(source, r["claim_id"], 4, dict(ctx=orig, text=r["claim"]),
                                dict(f=r["correctness"]), dual, {"f": gates})
                self.db["cards"][fid]["repeat"] = bool(dual)
            if candidate:
                # Text-only pairs can still be needed if the group outvotes a local gate.
                selected[idx] = [] if dual else gates
            if attack or full:
                output["claims"].append(dict(idx=idx, id=r["claim_id"], card=cid, fact=fid,
                                             valid=valid, top=top, tier=r["value_tier"],
                                             cluster=r["cluster_id"], edges=r["subsumed_by"],
                                             correct=r["correctness"]))
        lookup = {r["claim_idx"]: r for r in group["rows"]}
        reach = graph_of(group["rows"])
        for x, y in sorted(set(combinations(selected, 2)) | pairs):
            r1, r2 = lookup[x], lookup[y]
            dual = (x, y) in pairs
            flip = bool(self.gen.integers(2))
            text = [r1["claim"], r2["claim"]]
            pid = self.card(source, r1["claim_id"]+"|"+r2["claim_id"], 2,
                            dict(pair=text[::-1] if flip else text), dict(p=relation(r1, r2, reach)),
                            "p" if dual else "", {} if dual else {"p": selected[x]+selected[y]}, flip)
            if x in selected and y in selected:
                output["pairs"][f"{x}:{y}"] = pid
        if attack or full:
            self.db["groups"].append(output)

    def utility(self, layer, method, did, records, picks):
        case, refs, units, turns, scores, run = records
        core = did in self.panels[layer]
        orig = self.context(layer, did)
        alt = self.context(layer, did, case["rewritten_a"], method)
        source = dict(layer=layer, did=did, method=method, run=run, version="utility",
                      model="Qwen" if layer == 2 else "DeepSeek")
        out = dict(source, units=[], turns=[], placeholder=[], expected=[])
        for u in refs:
            uid = u["unit_id"]
            dual = ("u", uid) in picks
            if case["is_identity"] or len(case["empty_turn_ids"]) == len(case["a_turn_ids"]):
                out["units"].append(int(case["is_identity"]))
            elif core or dual:
                out["units"].append(self.card(source, uid, 3, dict(ctx=orig, alt=alt,
                    turn=u["turn_id"], text=u["unit"], excerpt=u["quote"]),
                    dict(u=units[uid]), "u" if dual else ""))
        for idx, tid in enumerate(case["a_turn_ids"]):
            dual = ("t", tid) in picks
            if tid in case["unchanged_turn_ids"]:
                out["turns"].append(1)
            elif tid in case["empty_turn_ids"]:
                out["turns"].append(0)
            elif core or dual:
                out["turns"].append(self.card(source, tid, 3, dict(ctx=orig, alt=alt, turn=tid),
                                               turns[tid], "saq" if dual else ""))
                if tid in case["placeholder_turn_ids"]:
                    out["placeholder"].append(idx)
        if core:
            out["expected"] = [[x["label"] for x in scores["unit_retention"]],
                               [[x[k] for k in ("turn_faithfulness", "act", "fluency_coherence")]
                                for x in scores["turns"]]]
            self.db["utility"].append(out)

    def assign(self):
        load = Counter()
        for card in self.db["cards"].values():
            key = (card["layer"]-1)//2, card["did"]
            load[key] += len(card["dims"])-len(fields(card, ""))
        # Swap entire conversations only within one stratum to reduce peak workload.
        totals = Counter({role: sum(load[k] for k, v in self.leads.items() if v == role) for role in ROLES})
        while True:
            swaps = []
            for l, panel in self.panels.items():
                for x, y in combinations([((l-1)//2, did) for did in panel], 2):
                    a, b = self.leads[x], self.leads[y]
                    delta = load[x]-load[y]
                    gain = delta*(totals[a]-totals[b]-delta)
                    if a != b and gain > 0:
                        swaps.append((gain, x, y))
            if not swaps:
                break
            _, x, y = max(swaps)
            a, b = self.leads[x], self.leads[y]
            totals[a] -= load[x]-load[y]
            totals[b] += load[x]-load[y]
            self.leads[x], self.leads[y] = b, a
        extra = Counter()
        for card in self.db["cards"].values():
            key = (card["layer"]-1)//2, card["did"]
            if key not in self.leads:
                self.leads[key] = min(ROLES, key=lambda r: extra[r])
            card["lead"] = self.leads[key]
            extra[card["lead"]] += len(fields(card, ""))
        for layer, panel in self.panels.items():
            for did in panel:
                self.save_sample(layer, did, "A+B" if layer in DL else "A", "")
        seen = set()
        for card in self.db["cards"].values():
            layer, did = card["layer"], card["did"]
            if did not in self.panels[layer] and (layer, did) not in seen:
                self.save_sample(layer, did, "audit only", "关系分层" if card["stage"] == 2 else "配额补抽")
                seen.add((layer, did))

    def save_sample(self, layer, did, panel, why):
        i, m = divmod(layer-1, 2)
        pos = list(self.data[i]).index(did)
        self.db["sample"].append(dict(dataset=DATA[i], layer=layer, model=["DeepSeek", "Qwen"][m],
            partition=("dev" if pos < 50 else "heldout") if i == 0 else "all", dialog_id=did,
            source_order=pos+1, panel=panel, lead=self.leads[i, did], reason=why, seed=SEEDS["sample"],
            version=VERSION))


def build():
    data = [{r["id"]: r["turns"] for r in rows(ROOT/"data"/(name+".jsonl"))} for name in FILES]
    check(list(map(len, data)) == [100, 100, 109], "抽样框规模变化")
    panels = sample_dialogues(data)
    runs = attack_archives(data)
    chosen, pairs = sample_attack(runs, panels)
    util, picks = utility_archives(data, runs, panels)
    builder = Builder(data, panels)
    for layer, panel in panels.items():
        for m in METHODS:
            for did, group in runs[layer, m].items():
                tags = {idx: dims for (l, method, d, idx), dims in chosen.items()
                        if (l, method, d) == (layer, m, did)}
                rel = {(x, y) for l, method, d, x, y in pairs if (l, method, d) == (layer, m, did)}
                if tags or rel or (m in ATTACK and did in panel):
                    builder.group(layer, m, did, group, tags, rel)
        if layer not in DL:
            continue
        if layer == 2:
            for did in panel:
                builder.group(layer, "ADDUCE", did, runs[1, "ADDUCE"][did], {}, set(), base=True)
        for method in DEFENSE:
            for did, group in runs[layer, method].items():
                dual = {(k, t) for l, m, d, k, t in picks if (l, m, d) == (layer, method, did)}
                record = util[layer, method, did]
                if did in panel:
                    builder.group(layer, method, did, group, {}, set(), record[0]["rewritten_a"])
                if did in panel or dual:
                    builder.utility(layer, method, did, record, dual)
    builder.assign()
    db = builder.db
    dual = Counter(d for card in db["cards"].values() for d in card["dual"])
    check(dual == dict(e=252, c=252, v=252, f=252, p=180, u=360, s=252, a=252, q=252), "配额错误")
    counts = [sum(g["attack"] for g in db["groups"]), len(db["utility"]),
              sum(g["full"] and g["method"] == "ADDUCE" for g in db["groups"]),
              sum(len(g["claims"]) for g in db["groups"] if g["attack"]),
              sum(sum(r["top"] for r in g["claims"]) for g in db["groups"] if g["attack"]),
              sum(len(g["claims"]) for g in db["groups"] if g["version"] == "rewrite")]
    print("Outputs and claims", counts, "Shared dimensions", sum(dual.values()))
    check(counts == [192, 96, 24, 1733, 488, 207], "试抽数量不符")
    db["batch"] = fingerprint(db)
    return db


def role_data(db, role):
    random = rng("blind")
    contexts, hidden, cards = {}, {}, []
    blocks = defaultdict(list)
    for cid, c in db["cards"].items():
        dims = fields(c, role)
        if not dims:
            continue
        view = c["view"]
        for key in ["ctx", "alt"]:
            if key in view:
                context = view[key]
                contexts[context] = db["contexts"][context]["a"]
                if c["stage"] == 4:
                    hidden[context] = db["contexts"][context]["b"]
        card = dict(id=cid, stage=c["stage"], dims=dims, **view,
                    gates={d: g for d, g in c["gates"].items() if d in dims and g})
        blocks[c["stage"], c["layer"], c["did"], c["block"]].append(card)
    # Random dialogue and version order, preserving reading context within a version.
    for stage in range(5):
        dialogs = defaultdict(list)
        for (s, layer, did, block), values in blocks.items():
            if stage == s:
                dialogs[layer, did].append(values)
        for versions in shuffled(random, list(dialogs.values())):
            for values in shuffled(random, versions):
                cards.extend(shuffled(random, values) if stage != 3 else values)
    return dict(schema=VERSION, role=role, batch=db["batch"], cards=cards, contexts=contexts,
                hidden=base64.b64encode(packed(hidden)).decode(), options=ORDER)


def render(db, folder):
    template = (HERE/"template.html").read_text(encoding="utf-8")
    check(template.count("__PAYLOAD__") == 1, "模板缺少占位符")
    folder.mkdir(exist_ok=True, parents=True)
    for role in ROLES:
        data = role_data(db, role)
        payload = packed(data).decode().replace("<", "\\u003c")
        text = template.replace("__ROLE__", role).replace("__PAYLOAD__", payload)
        (folder/f"{role}.html").write_text(text, encoding="utf-8")
        print(role, len(data["cards"]), "cards /", sum(len(c["dims"]) for c in data["cards"]), "labels")


def save(db):
    folder = HERE/"private"
    folder.mkdir(exist_ok=True)
    (folder/"batch.json.gz").write_bytes(gzip.compress(packed(db), mtime=0))
    write_csv(folder/"sample.csv", db["sample"])
    write_csv(folder/"key.csv", list(key_rows(db)))
    print("Batch", db["batch"])


if __name__ == "__main__":
    batch = build()
    save(batch)
    render(batch, HERE/"问卷")
