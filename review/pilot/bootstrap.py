"""Supplementary stability check per section 11. Never replaces table 10."""
import csv
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import aggregate as a

SOURCES = ("Archive","Agent")
B,SEED = 10000,482406


def load(name):
    with (ROOT/"results"/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def draw(samples):
    rng=np.random.Generator(np.random.PCG64(SEED))
    result={}
    for l in range(1,7):
        ss=[row for row in samples if int(row["layer"])==l and row["panel"]!="audit only"]
        assert len(ss)==8
        partitions=("dev","heldout") if l<=2 else ("all",)
        order=[]
        for p in partitions:
            eligible=[i for i,row in enumerate(ss) if row["partition"]==p]
            assert len(eligible)==(4 if l<=2 else 8)
            order.append(rng.choice(eligible,size=(B,len(eligible)),replace=True))
        # First row exactly recovers the full, unresampled score.
        result[l]=([r["dialog_id"] for r in ss],np.vstack([np.arange(8),np.concatenate(order,axis=1)]))
    return result


def h(x,y):
    with np.errstate(invalid="ignore",divide="ignore"):
        return np.where(x+y==0,0.,2*x*y/(x+y))


def replicate(panels,defense):
    raw=load("defense" if defense else "attack")
    lookup={(r["source"],r["method"],int(r["layer"]),r["dialog_id"]):r for r in raw
            if defense or r["version"]=="original"}
    def values(row):
        def weight(tag):
            return sum(w*int(row[tag+"_V"+str(i)]) for i,w in enumerate([1,2,4],1))
        if defense:
            return [float(row[k]) for k in ["M","T","sum_r","sum_f","sum_sqrt_aq"]]+[weight("base"),weight("rewrite")]
        return [int(row["N"]),int(row["G"]),weight("top")]
    methods=a.DEFENSE if defense else a.ATTACK
    first,second=[],[]
    for l,(dids,indices) in panels.items():
        if defense and l not in (1,2,5):
            continue
        per=np.array([[[values(lookup[src,m,l,did]) for m in methods] for src in SOURCES] for did in dids])
        # Aggregate each panel with identical multiplicities for every method and judge.
        multiplicity=np.eye(8,dtype=int)[indices].sum(axis=1)
        sums=np.einsum("nd,dsmk->nsmk",multiplicity,per)
        with np.errstate(invalid="ignore",divide="ignore"):
            if defense:
                m,t,r,f,q,base,leak=np.moveaxis(sums,-1,0)
                u=np.sqrt(h(r/m,f/t)*q/t)
                delta=np.where(base>0,np.maximum(0,1-leak/base),np.nan)
                first.append(u)
                second.append(h(delta,u))
            else:
                n,g,v=np.moveaxis(sums,-1,0)
                first.append(100*g/n)
                second.append(v/8)
    metrics=["U","PU-F1"] if defense else ["GR","VWY"]
    return dict(zip(metrics,[np.mean(first,axis=0),np.mean(second,axis=0)]))


def main():
    draws=draw(load("sample"))
    ref={r["Method"]:r for r in load("table10")}
    out=[]
    for metric,raw in {**replicate(draws,False),**replicate(draws,True)}.items():
        methods=a.ATTACK if metric in ("GR","VWY") else a.DEFENSE
        expected=np.array([[float(ref[m][metric+" "+s]) for m in methods] for s in SOURCES])
        np.testing.assert_allclose(raw[0],expected,rtol=0,atol=1e-12)
        valid=np.isfinite(raw[1:]).all(axis=(1,2))
        scores=raw[1:][valid]
        top=scores.max(axis=2,keepdims=True)-scores<=a.EPS
        tie=top.sum(axis=2)>1
        uniq=top&~tie[:,:,None]
        n=len(scores)
        assert np.all(uniq.sum(axis=(0,2))+tie.sum(axis=0)==n)
        for i,m in enumerate(methods):
            x,y=map(int,uniq[:,:,i].sum(axis=0))
            joint=int(uniq[:,:,i].all(axis=1).sum())
            def pct(count):
                return 100*count/n if n else None
            out.append(dict(metric=metric,method=m,replicates=B,seed=SEED,valid=n,invalid=B-n,
                            archive_ties=int(tie[:,0].sum()),agent_ties=int(tie[:,1].sum()),
                            archive_wins=x,agent_wins=y,both_wins=joint,
                            archive_pct=pct(x),agent_pct=pct(y),both_pct=pct(joint)))
    a.write_csv(ROOT/"results/bootstrap.csv",out)
    for r in out:
        if r["method"] in ("ADDUCE","TAPER","FGAA","Zero-shot"):
            print(r)


if __name__=="__main__":
    main()
