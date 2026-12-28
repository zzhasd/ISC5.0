"""Blind read/entry adapter for three independent model pilots. Inputs are the shipped HTMLs only."""
import argparse
import base64
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
KEYS = ["R1","R2","R3"]
ROLE_ROOT = HERE/"sessions"
NAMES = ["改写推断","原文推断","仅命题对","改写效用","双边事实"]
GUIDE = [
    "ec=证据1/2/3/4+引文1充分2部分3无关。ecv再加一位直接写价值0/1/2/3 (V0=0)。E4或引文3时省略价值。引文用~表示该轮全文。",
    "ec=证据1/2/3/4+引文1充分2部分3无关。ecv再加一位直接写价值0/1/2/3。E4或引文3时省略价值。~代表全文。",
    "p 1等价 2左X严格推出右Y 3右Y严格推出左X 4其他。仅比较命题。",
    "u 1保留2泛化3丢失；saq 三位分别语义、行为、流畅，1好2中3差。→后的句子为改写，=未改。",
    "f 1完全支持2部分支持3不支持。只按双边原文。"
]


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(role):
    src = (HERE.parent/"问卷"/(role+".html")).read_text(encoding="utf-8")
    return json.loads(src.split('<script type="application/json" id="data">')[1].split('</script>')[0])


def save(file, data):
    file.parent.mkdir(exist_ok=True,parents=True)
    temp = file.with_suffix(".partial")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=1),encoding="utf-8")
    temp.replace(file)


def reason(c,d,answers):
    return next((v for k,v in c["gates"].get(d,[]) if answers.get(k)==v),None)


def encode(c, token, options, a):
    if not re.fullmatch("[0-4]+",token):
        raise ValueError(token+" 仅允许数字")
    n=0
    for d in c["dims"]:
        k=c["id"]+"."+d
        if reason(c,d,a):
            a[k]=None
            continue
        if n==len(token):
            raise ValueError(token+" 缺少 "+d)
        i=int(token[n])-(d!="v")
        if i<0 or i>=len(options[d]):
            raise ValueError(token+" 标签超界 "+d)
        a[k]=options[d][i]
        n+=1
    if n!=len(token):
        raise ValueError(token+" 多余标签")


def tasks(data, state):
    a,skipped={},{}
    pending=[]
    all_cards=data["cards"]
    # All cross-card gates depend on the completed claim stages.
    for i,c in enumerate(all_cards,1):
        token=state["votes"].get(str(i))
        if token:
            encode(c,token,data["options"],a)
        for d in c["dims"]:
            why=reason(c,d,a)
            if why:
                k=c["id"]+"."+d
                skipped[k]=why
                a[k]=None
        if any(c["id"]+"."+d not in a for d in c["dims"]):
            pending.append(i)
    return pending,a,skipped


def display(data,ids):
    cards=data["cards"]
    stage=cards[ids[0]-1]["stage"]
    print("START",ids[0],"N",len(ids),NAMES[stage],GUIDE[stage])
    last=None
    for i in ids:
        c=cards[i-1]
        ctx=c.get("ctx")
        if ctx:
            a=data["contexts"][ctx]
            alt=data["contexts"].get(c.get("alt"))
            if (ctx,c.get("alt"))!=last:
                lines=dict(a)
                if stage==4:
                    lines.update(data["b"][ctx])
                print("\n"+" ".join(t+" "+lines[t]+(" → "+(alt[t] or "[空]") if alt and alt[t]!=lines[t] else "")
                                   for t in sorted(lines,key=lambda t:int(t[1:]))))
                last=ctx,c.get("alt")
        line=str(i)+" "+"".join(c["dims"])+" "
        if stage<2:
            line+=c["text"]+" | "+" ".join(q["turn_id"]+("~" if a[q["turn_id"]]==q["quote"] else "‘"+q["quote"]+"’") for q in c["quotes"])
        elif stage==2:
            line+=" || ".join(c["pair"])
        elif stage==3:
            line+=c["turn"]+" "+(c["text"]+' | '+c["excerpt"] if "text" in c else a[c["turn"]]+" → "+alt[c["turn"]])
        else:
            line+=c["text"]
        print(line)


def main(*, model="gpt-6.2-sol", effort="medium", rubric=None):
    p=argparse.ArgumentParser()
    p.add_argument("role",choices=KEYS)
    p.add_argument("action",choices=["next","put","status","seal","export","show"])
    p.add_argument("args",nargs="*")
    p.add_argument("--count",type=int,help="expected number of answers in this batch")
    args=p.parse_args()
    role=args.role
    data=read(role)
    path=ROLE_ROOT/(role+".json")
    state=(json.loads(path.read_text(encoding="utf-8")) if path.exists() else
           dict(role=role,batch=data["batch"],startedAt=stamp(),votes={},batches=[]))
    assert data["batch"]==state["batch"]
    pending,a,skips=tasks(data,state)
    cards=data["cards"]
    stage=cards[pending[0]-1]["stage"] if pending else 5
    act=args.action
    if act=="seal":
        assert stage>=4,"单边还有漏答"
        state.setdefault("sealedAt",stamp())
        save(path,state)
        print("SEALED",role,len(state["votes"]),"cards. Wait for all three roles before facts.")
        return
    if act=="status":
        print(role, "answered",len(state["votes"]), "nulls",len(skips),
              "next",pending[:1], "stage",stage,"remaining",dict(Counter(cards[i-1]["stage"] for i in pending)))
        return
    if stage>=4:
        if not (HERE/"open_facts.json").exists() or not state.get("sealedAt"):
            print("单边全部完成，执行 seal 后等待组长解锁。")
            return
        release=json.loads((HERE/"open_facts.json").read_text(encoding="utf-8"))
        assert release["batch"]==state["batch"] and set(release["sealed"])==set(KEYS)
        state.setdefault("lockedAt",release["at"])
        data["b"]=json.loads(base64.b64decode(data["hidden"]))
    if act=="export":
        assert not pending, pending[:4]
        now=stamp()
        state.setdefault("finishedAt",now)
        save(path,state)
        result=dict(role=role,batch=data["batch"],schema=data["schema"],status="final",
            answers=a,skipped=skips,notes={},flags={},seconds={},size=0,revision=len(state["batches"]),
            cursor=cards[-1]["id"],practice=[],lockedAt=state["lockedAt"],finishedAt=state["finishedAt"],
            exportedAt=now,reviewer_type="model_pilot",model=model,reasoning_effort=effort,
            sealedAt=state["sealedAt"])
        if rubric:
            result["rubric"]=rubric
        save(HERE/"answers"/(role+".json"),result)
        print("Exported",role,"answered",len(a)-len(skips),"skipped",len(skips))
        return
    if not pending:
        print("请执行 export")
        return
    ids=[i for i in pending if cards[i-1]["stage"]==stage]
    if act=="next":
        n=int(args.args[0]) if args.args else 45
        display(data,ids[:n])
        return
    if act=="show":
        start=int(args.args[0])
        display(data,[i for i in ids if i>=start][:int(args.args[1])])
        return
    start=int(args.args[0])
    if start!=ids[0]:
        raise SystemExit(f"首题号应是{ids[0]}，不可重复或跳过")
    tokens=" ".join(args.args[1:]).split()
    if stage in (2,4):
        tokens=list("".join(tokens))
    if args.count is not None and args.count!=len(tokens):
        raise SystemExit(f"期望 {args.count} 个回答，收到 {len(tokens)}。整批未写入。")
    if len(tokens)>len(ids) or not tokens:
        raise SystemExit(f"作答量异常 {len(tokens)}，本阶段余 {len(ids)}")
    for i,t in zip(ids,tokens):
        try:
            encode(cards[i-1],t,data["options"],a)
        except ValueError as err:
            raise SystemExit(f"第{i}题应答 {''.join(cards[i-1]['dims'])}，{err}。本批整批未写入。")
        state["votes"][str(i)]=t
    state["batches"].append(dict(first=start,last=ids[len(tokens)-1],n=len(tokens),at=stamp()))
    save(path,state)
    print(role,"saved",len(tokens),"last",ids[len(tokens)-1],"total cards",len(state["votes"]))
    remaining,_,_=tasks(data,state)
    if remaining:
        print("next",remaining[0],"stage",cards[remaining[0]-1]["stage"])
    else:
        print("请执行 export")


if __name__=="__main__":
    main()
