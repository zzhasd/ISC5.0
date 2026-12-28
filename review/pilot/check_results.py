"""Independent cross-check of the exported CSV tables. Only this optional check uses sklearn."""
import csv
import json
from collections import Counter
from pathlib import Path
from math import sqrt, isclose, isnan
from statistics import mean
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
ROOT = HERE/"results"


def rows(name):
    with (ROOT/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def test_value(measured, expected):
    if not measured:
        assert expected is None or isnan(expected)
    else:
        assert isclose(float(measured),expected,abs_tol=1e-12), (measured,expected)


def check_agreement():
    raw=rows("labels")
    shared=[r for r in raw if r["mode"]=="shared"]
    assert len(shared)==2304
    rowdata=[]
    for d,line in zip("ecvfxyusaq",rows("table8")+rows("table9"),strict=True):
        ordinal=dict(u=["RETAINED","GENERALIZED","LOST"],s=["FAITHFUL","MINOR_DRIFT","DISTORTED"],
                     a=["PRESERVED","WEAKENED","BROKEN"],q=["FLUENT","AWKWARD","DISFLUENT"])
        data=[r for r in shared if r["dim"]==("p" if d in "xy" else d)]
        usable=[r for r in data if r["H1"] and r["H2"] and r["H"] and r["L"]]
        assert len(usable)==int(line["#Samples"])
        def arr(col):
            values=[r[col] for r in usable]
            if d=="x":
                return [int(x=="eq") for x in values]
            if d=="y":
                return [int(x in ("xy","yx")) for x in values]
            return values
        opts={"labels":ordinal[d],"weights":"linear"} if d in ordinal else {}
        for metric,ab in [("Agent-Agent κ",("H1","H2")),("Agent-Archive κ",("H","L"))]:
            test_value(line[metric],cohen_kappa_score(arr(ab[0]),arr(ab[1]),**opts))
        equal=sum(x==y for x,y in zip(arr("H"),arr("L")))
        test_value(line["Agreement (%)"],100*equal/len(usable))
        rowdata.append(dict(dimension=line["Dimension"],sampled=len(data),used=len(usable),
                            exact=equal,kappas="ok"))
    return rowdata,dict(Counter(r["status"] for r in shared))


def check_means():
    attack=rows("attack")
    defense=rows("defense")
    assert len(attack)==592 and len(defense)==192
    checked=0
    for r in rows("table10"):
        for src in ("Archive","Agent"):
            first,second=[],[]
            if r["Panel"]=="A":
                for l in range(1,7):
                    group=[u for u in attack if u["source"]==src and u["layer"]==str(l)
                           and u["version"]=="original" and u["method"]==r["Method"]]
                    assert len({u["dialog_id"] for u in group})==len(group)==8
                    first.append(100*sum(int(u["G"]) for u in group)/sum(int(u["N"]) for u in group))
                    second.append(sum(int(u["top_V1"])+2*int(u["top_V2"])+4*int(u["top_V3"]) for u in group)/8)
                test_value(r["GR "+src],mean(first))
                test_value(r["VWY "+src],mean(second))
            else:
                for l in (1,2,5):
                    group=[u for u in defense if u["source"]==src and u["layer"]==str(l)
                           and u["method"]==r["Method"]]
                    assert len({u["dialog_id"] for u in group})==len(group)==8
                    def s(k):
                        return sum(float(u[k]) for u in group)
                    def exposure(prefix):
                        return s(prefix+"_V1")+2*s(prefix+"_V2")+4*s(prefix+"_V3")
                    recall=s("sum_r")/s("M")
                    faith=s("sum_f")/s("T")
                    utility=sqrt(2*recall*faith/(recall+faith)*s("sum_sqrt_aq")/s("T"))
                    delta=max(0,1-exposure("rewrite")/exposure("base"))
                    first.append(utility)
                    second.append(2*delta*utility/(delta+utility) if delta+utility else 0)
                test_value(r["U "+src],mean(first))
                test_value(r["PU-F1 "+src],mean(second))
            checked+=2
    assert checked==32
    return checked


def main():
    summary=json.loads((ROOT/"summary.json").read_text(encoding="utf-8"))
    assert summary["reviewer_type"]=="model_pilot"
    assert summary["pending"]==0, "Unresolved records require review before complete score verification"
    dimensions,votes=check_agreement()
    cells=check_means()
    checks=[json.loads((HERE/"checks"/(r+".json")).read_text(encoding="utf-8")) for r in ("R1","R2","R3")]
    assert all(r["batch"]==summary["batch"] and r["status"]=="OK" for r in checks)
    result=dict(batch=summary["batch"],type="model_pilot",votes=votes,agreement=dimensions,
                cross_checked_metric_cells=cells,offline_replay=checks)
    (ROOT/"verification.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print("20 kappas, 10 agreement percentages, 32 score cells and 3 offline HTML ballots verified.")


if __name__=="__main__":
    main()
