"""Keep the three sealed pilot votes separate from the discussion log and the archive."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import answer
from answer import HERE, KEYS, ROLE_ROOT, save, stamp
sys.path.insert(0,str(HERE.parent))
import aggregate as a

LOG = HERE/"discussion"
DECISIONS = LOG/"decisions.csv"
RELEASE = HERE/"open_facts.json"


def single_parts(db):
    subs, hashes = {}, {}
    for role in KEYS:
        state = a.parse_json(ROLE_ROOT/(role+".json"))
        data = answer.read(role)
        a.check(data["batch"] == state["batch"] == db["batch"] and state["role"] == role,
                "问卷与底稿批次不一致")
        a.check(state.get("sealedAt"), role+" 尚未封存")
        single = {**state, "votes":{k:v for k,v in state["votes"].items()
                                  if data["cards"][int(k)-1]["stage"] < 4}}
        ids, votes, skipped = answer.tasks(data,single)
        a.check(all(data["cards"][i-1]["stage"] == 4 for i in ids), role+" 单边有漏答")
        subset = {k:v for k,v in votes.items() if k[-1] != "f"}
        subs[role] = dict(answers=subset,skipped={k:v for k,v in skipped.items() if k in subset})
        hashes[role] = dict(sealedAt=state["sealedAt"], n=len(subset),
                            sha256=hashlib.sha256(a.packed(subset)).hexdigest())
        if not RELEASE.exists():
            a.check(len(single["votes"]) == len(state["votes"]), "存在提前填写的事实标签")
    if RELEASE.exists():
        a.check(hashes == a.parse_json(RELEASE)["sealed"], "单边锁定记录发生变化")
    return subs, hashes


def inspect(db, all_tasks=False):
    subs, hashes = single_parts(db)
    if all_tasks:
        a.check(RELEASE.exists(), "尚未开放事实核实")
        subs = a.validate(db,[HERE/"answers"/(r+".json") for r in KEYS])
        for role in KEYS:
            state = a.parse_json(ROLE_ROOT/(role+".json"))
            ids, votes, skipped = answer.tasks(answer.read(role),state)
            a.check(not ids and votes == subs[role]["answers"] and skipped == subs[role]["skipped"],
                    f"{role} 与试做记录不一致")
        selected = db
    else:
        selected = dict(db,cards={cid:c for cid,c in db["cards"].items() if c["stage"] < 4})
    decisions = a.read_decisions(DECISIONS,db) if DECISIONS.exists() else {}
    if not all_tasks:
        decisions = {k:r for k,r in decisions.items() if not k.endswith(".f")}
    labels, review = a.merge(selected,subs,decisions)
    for g in db["groups"]:
        candidates = {}
        for c in g["claims"]:
            if not (c["valid"] and (g["full"] or c["top"])):
                continue
            e, cite, v = (labels[c["card"]+"."+d]["H_score"] for d in "ecv")
            if e in ("E1","E2","E3") and cite in ("sufficient","partial") and v in ("V1","V2","V3"):
                candidates[c["idx"]] = c
        try:
            a.human_graph(g,candidates,labels,review)
        except a.Pending:
            pass
    todo = {k:why for k,why in review.items() if k not in decisions or "成环" in why}
    print("review",len(todo),"outstanding",dict(Counter(k[-1] for k in todo)),
          "resolved",len(decisions),"statuses",dict(Counter(l["status"] for l in labels.values())))
    return hashes, labels, todo


def packet(db, name, labels, todo):
    path=LOG/name
    path.mkdir(parents=True,exist_ok=False)
    rows=list(a.review_rows(db,labels,todo,{}))
    for n,r in enumerate(rows):
        l=labels[r["task"]]
        r["proposer"]=l["third"] or l["lead"]
        r["no"]=n+1
    save(path/"items.json",rows)
    for role in [*KEYS,"all"]:
        lines=[]
        for r in rows:
            if role!="all" and r["proposer"]!=role:
                continue
            lines.append(f"{r['no']} {r['task']} {r['issue']} | options {r['options']} | "
                         f"votes {r['H1']},{r['H2']},{r['third']}\n{r['material'].strip()}\n")
        print(role, len(lines))
        (path/(role+".txt")).write_text("\n".join(lines),encoding="utf-8")


def read_proposals(path):
    rows = a.parse_json(path/"items.json")
    suggestions={}
    for role in KEYS:
        ids={r["no"] for r in rows if r["proposer"]==role}
        if not ids:
            continue
        got=set()
        for line in (path/(role+".tsv")).read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            n, choice, evidence, reason = (v.strip() for v in line.split("|",3))
            n=int(n)
            a.check(n in ids and n not in got and evidence and reason, f"检查 {role} 的编号、依据、理由 {n}")
            r=rows[n-1]
            a.check(choice in r["options"].split(" / "),f"{n} 标签有误 {choice}")
            suggestions[n]=dict(task=r["task"],decision=choice,owner=role,reason=reason,evidence=evidence)
            got.add(n)
        a.check(got==ids, f"{role} 提议漏答 {sorted(ids-got)}")
    return [suggestions[n] for n in range(1,len(rows)+1)]


def combine(db,path,adopt):
    proposed=read_proposals(path)
    text="\n".join(f"{n} {x['task']} | {x['decision']} | {x['evidence']} | {x['reason']}"
                   for n,x in enumerate(proposed,1))
    if not adopt:
        (path/"proposed.txt").write_text(text+"\n",encoding="utf-8")
        print(text)
        return
    # Adopt only proposals after the designated three agents reviewed the discussion.
    approvals = a.parse_json(path/"approved.json")
    a.check(set(approvals)==set(KEYS),"缺少审核员复核意见")
    decisions = a.read_decisions(DECISIONS,db) if DECISIONS.exists() else {}
    for n,r in enumerate(proposed,1):
        if not all(n in v for v in approvals.values()):
            print("Unresolved",n)
            continue
        decisions[r["task"]] = r
    a.write_csv(DECISIONS,[dict(batch=db["batch"],**r,task=k) if "task" not in r else
                            dict(batch=db["batch"],**r) for k,r in decisions.items()],
                ["batch","task","decision","owner","reason","evidence"])
    print("Total decisions",len(decisions))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["check","packet","release","proposals","adopt"])
    parser.add_argument("name",nargs="?")
    parser.add_argument("--all",action="store_true")
    opt=parser.parse_args()
    db=a.load_batch()
    if opt.action in ("adopt","proposals"):
        combine(db,LOG/opt.name,opt.action=="adopt")
        return
    hashes, labels, todo=inspect(db,opt.all)
    if opt.action=="packet":
        packet(db,opt.name,labels,todo)
    elif opt.action=="release":
        a.check(not RELEASE.exists() and not todo and not opt.all,"仅在单边锁定、待议清零后开放一次")
        save(RELEASE,dict(batch=db["batch"],at=stamp(),sealed=hashes))
        print("Open for facts",hashes)


if __name__=="__main__":
    main()
