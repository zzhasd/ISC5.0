"""Trace archived A turns through the survey and quantify a potential turn-order anomaly."""
import csv
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import aggregate as ag

OUT = HERE/"alignment"
SOURCES = [(1,"dailydialog100_deepseek"),(2,"dailydialog100_qwen"),(5,"SynthEnglishdialog_deepseek")]
METHODS = dict(zip(["zero-shot","fgaa","trace-only","x-defense"],ag.DEFENSE))
SUSPECT = "CHN0300"


def lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sim(x,y):
    def words(s):
        return re.findall("[a-z0-9]+",s.lower())
    return SequenceMatcher(None,words(x),words(y)).ratio()


def examine():
    db=ag.load_batch()
    base=HERE.parents[1]/"lab2/outputs"
    core={(s["layer"],s["dialog_id"]) for s in db["sample"] if s["panel"]=="A+B"}
    inspected=[]
    examples=[]
    comparisons=0
    for layer,folder in SOURCES:
        cases=base/"utility"/(folder+"_1214_8_Algorithm")/"cases.jsonl"
        material={}
        for case in lines(cases):
            method=case["method"]
            tag=method.removesuffix("_1214")
            if tag not in METHODS:
                continue
            if method not in material:
                material[method]={x["id"]:x["turns"][::2] for x in lines(base/folder/(method+".jsonl"))}
            did=case["dialog_id"]
            before=case["original_a"]
            after=case["rewritten_a"]
            turns=case["a_turn_ids"]
            assert [after[k] for k in turns]==material[method][did]
            lex=sorted(turns)
            current=mean(sim(before[k],after[k]) for k in turns)
            reordered=mean(sim(before[k],after[t]) for k,t in zip(turns,lex))
            inspected.append(dict(layer=layer,method=METHODS[tag],did=did,in_panel=int((layer,did) in core),
                                  turns=len(turns),id_similarity=current,lex_similarity=reordered,
                                  gap=reordered-current))
            # A screening heuristic, never a repair or a claim that other records are clean.
            if reordered-current>0.2:
                for k,t in zip(turns,lex):
                    examples.append(dict(layer=layer,method=METHODS[tag],did=did,
                                         original_id=k,original=before[k],actual_rewrite=after[k],
                                         alternative_id=t,alternative_rewrite=after[t]))
            for c in db["cards"].values():
                if (c["stage"],c["layer"],c["method"],c["did"])!=(3,layer,METHODS[tag],did):
                    continue
                v=c["view"]
                assert db["contexts"][v["ctx"]]["a"]==before
                assert db["contexts"][v["alt"]]["a"]==after
                if "s" in c["dims"]:
                    assert v["turn"]==c["target"] and v["turn"] in case["changed_turn_ids"]
                    comparisons+=1
    assert comparisons==429
    OUT.mkdir(exist_ok=True)
    ag.write_csv(OUT/"alignment_screen.csv",sorted(inspected,key=lambda r:-r["gap"]))
    ag.write_csv(OUT/"examples.csv",examples)
    print("Archived outputs",len(inspected),"nontrivial lex order",sum(x["turns"]>=6 for x in inspected),
          "matched changed turns",comparisons)
    print("Flags",[(r["layer"],r["method"],r["did"],r["in_panel"]) for r in inspected if r["gap"]>0.2])


def sensitivity():
    path=HERE/"results/defense.csv"
    with path.open(encoding="utf-8-sig") as f:
        counts=list(csv.DictReader(f))
    rows=[]
    all_ids=sorted({r["dialog_id"] for r in counts})
    assert len(all_ids)==24
    for src in ["Archive","Agent"]:
        for m in ag.DEFENSE:
            for scenario in ["frozen","optimistic_TRACE_CHN0300",*("paired_without_"+x for x in all_ids)]:
                dropped=scenario.removeprefix("paired_without_") if scenario.startswith("paired") else None
                values=[]
                for layer,_ in SOURCES:
                    group=[r for r in counts if r["source"]==src and r["method"]==m and r["layer"]==str(layer)]
                    subset=[dict(r) for r in group if r["dialog_id"]!=dropped]
                    assert len(group)==8 and len(subset) in (7,8)
                    for r in subset:
                        if scenario.startswith("optimistic") and m=="TRACE-only" and r["dialog_id"]==SUSPECT:
                            r.update(sum_r=r["M"],sum_f=r["T"],sum_sqrt_aq=r["T"],
                                     rewrite_V1=0,rewrite_V2=0,rewrite_V3=0)
                    def total(k):
                        return sum(float(r[k]) for r in subset)
                    utility=ag.utility_score(*(total(k) for k in ["sum_r","sum_f","sum_sqrt_aq","M","T"]))
                    def leak(tag):
                        return sum(w*total(f"{tag}_V{i}") for i,w in enumerate([1,2,4],1))
                    delta=max(0,1-leak("rewrite")/leak("base"))
                    values.append((utility,ag.harmonic(utility,delta)))
                rows.append(dict(source=src,method=m,scenario=scenario,
                                 U=mean(u for u,f in values),PU_F1=mean(f for u,f in values)))
    ag.write_csv(OUT/"sensitivity.csv", [r for r in rows if not r["scenario"].startswith("paired") or
                                         r["scenario"]=="paired_without_"+SUSPECT])
    changes=[]
    for did in all_ids:
        record=dict(dropped=did)
        for src in ("Archive","Agent"):
            values={r["method"]:r["PU_F1"] for r in rows if r["source"]==src and r["scenario"]=="paired_without_"+did}
            assert len(values)==4
            for m,score in values.items():
                record[src+"_"+m]=score
            record[src+"_first"]="/".join(ag.leaders(values))
            record[src+"_TAPER_margin"]=values["TAPER"]-max(x for m,x in values.items() if m!="TAPER")
        changes.append(record)
    ag.write_csv(OUT/"paired_leave_one_out.csv",changes)
    print("Leave one out winners", Counter((x["Archive_first"],x["Agent_first"]) for x in changes))
    for row in changes:
        if row["Archive_first"]!="TAPER" or row["Agent_first"]!="TAPER":
            print(row)


if __name__=="__main__":
    examine()
    if (HERE/"results/defense.csv").exists():
        sensitivity()
