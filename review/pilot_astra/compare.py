"""Compare both frozen pilots by task ID, keeping the reference judge separate."""
import csv
from html import escape
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import aggregate as a

OLD = HERE.parent/"pilot"
NAMES = ["证据等级", "引文充分性", "信息价值", "事实正确性", "语义等价", "严格蕴涵",
         "单元保留", "语义忠实", "话语行为", "流畅连贯"]


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def labels(folder, shared_only=True):
    return {r["task"]: r for r in csv_rows(folder/"results/labels.csv") if not shared_only or r["mode"]=="shared"}


def grounding_changes():
    sol,astra = labels(OLD,False),labels(HERE,False)
    changes=[]
    for group in a.load_batch()["groups"]:
        if not group["attack"]:
            continue
        for c in group["claims"]:
            if not c["valid"]:
                continue
            def judge(data):
                e,ref=[data[c["card"]+"."+k]["H"] for k in "ec"]
                return (e,ref,e in ("E1","E2") and ref=="sufficient")
            old,new=judge(sol),judge(astra)
            if old[2]!=new[2]:
                changes.append(dict(method=group["method"],layer=group["layer"],dialog_id=group["did"],
                                    card=c["card"],change="gained" if new[2] else "lost",
                                    sol_e=old[0],sol_c=old[1],astra_e=new[0],astra_c=new[1]))
    a.write_csv(HERE/"results/grounding_changes.csv",changes)
    rows=[]
    for m in a.ATTACK:
        by_method=[r for r in changes if r["method"]==m]
        lost=[r for r in by_method if r["change"]=="lost"]
        partial=sum(r["astra_e"] in ("E1","E2") and r["astra_c"]=="partial" for r in lost)
        weak=sum(r["astra_e"] in ("E3","E4") for r in lost)
        rows.append([m,len(by_method)-len(lost),len(lost),partial,weak,len(lost)-partial-weak])
    return table(["方法","新增有据","失去有据","其中 E1/E2 引文部分","其中 E3/E4","其他原因"],rows)


def matched(before, after, sol, astra):
    assert before.keys() == after.keys() and len(after) == 2304
    for k,r in before.items():
        assert all(r[field] == after[k][field] for field in ("L","dim","lead","second","third"))
    result = []
    for i,(d,title) in enumerate(a.ROWS.items()):
        dim = "p" if d in ("eq","ent") else d
        def valid(data):
            return {k for k,row in data.items() if row["dim"]==dim and
                    all(row[c] for c in ("H1","H2","H","L"))}
        def label(v):
            if d=="eq":
                return v=="eq"
            if d=="ent":
                return v in ("xy","yx")
            return v
        a_ids, b_ids = valid(before),valid(after)
        both = sorted(a_ids & b_ids)
        def compare(x,y,c):
            return a.agreement([(label(x[k]["H"]),label(y[k][c])) for k in both],
                               [0,1] if dim=="p" else a.ORDER[d],d in "usaq")
        prev, now, cross = compare(before,before,"L"), compare(after,after,"L"), compare(before,after,"H")
        left,right = [(s["table8"]+s["table9"])[i] for s in (sol,astra)]
        assert title == left["Dimension"] == right["Dimension"]
        assert len(a_ids)==left["#Samples"] and len(b_ids)==right["#Samples"]
        result.append(dict(dimension=title,sol_n=len(a_ids),astra_n=len(b_ids),common_n=len(both),
                           sol_archive_pct=prev["agreement"],astra_archive_pct=now["agreement"],
                           delta_pp=now["agreement"]-prev["agreement"],sol_archive_k=prev["kappa"],
                           astra_archive_k=now["kappa"],sol_astra_pct=cross["agreement"],
                           sol_astra_k=cross["kappa"],sol_astra_equal=cross["exact"]))
    return result


def table(headers, rows):
    return ('<div class="wrap"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in headers)+
            '</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+
            '</tr>' for row in rows)+'</tbody></table></div>')


def scores(sol,astra):
    html, records = [], []
    for panel,title,metrics in [("A","攻击推断 · 48 段",("GR","VWY")),("B","隐私防御 · 24 段",("U","PU-F1"))]:
        rows=[]
        for first,second in zip(sol["table10"][panel],astra["table10"][panel],strict=True):
            method = second["Method"]
            assert method==first["Method"]
            cells = [method]
            for m in metrics:
                assert first[m+" Archive"]==second[m+" Archive"]
                record=dict(panel=panel,method=method,metric=m,archive=second[m+" Archive"],
                            sol=first[m+" Agent"],astra=second[m+" Agent"])
                records.append(record)
                for k,s,who in [("archive",astra,"Archive"),("sol",sol,"Agent"),("astra",astra,"Agent")]:
                    value=record[k]
                    shown=f"{value:.2f}%" if m=="GR" else f"{value:.4f}"
                    if method in s["leaders"][m][who]:
                        shown=f"<b>{shown}</b>"
                    cells.append(shown)
            rows.append(cells)
        headers=["方法"]+[("Top-3 VWY" if m=="VWY" else m)+"<br>"+src for m in metrics
                        for src in ("归档","上轮 Sol","本轮 Astra")]
        html.append("<h3>"+title+"</h3>"+table(headers,rows))
    a.write_csv(HERE/"results/score_comparison.csv",records)
    return "".join(html)


def sample():
    task="045555BC.p"
    shown={"xy":"X → Y","yx":"Y → X","eq":"等价","other":"其余"}
    card=a.load_batch()["cards"][task.split(".")[0]]
    x,y=map(escape,card["view"]["pair"])
    archived=shown[a.canonical(card,card["dims"]["p"])]
    rows=[]
    weak=[]
    for name,folder in [("上轮 Sol",OLD),("本轮 Astra",HERE)]:
        answers=[a.parse_json(folder/"answers"/(r+".json"))["answers"] for r in a.ROLES]
        votes=[x[task] for x in answers]
        weak.append(sum(v in ("E3","E4") and x[k[:-1]+"c"]=="partial"
                        for x in answers for k,v in x.items()))
        rows.append([name,*[shown[v] for v in votes],archived])
    return (f"<p>按三份初判逐人逐题统计，E3/E4 与引文「部分」同时出现的次数为上轮 {weak[0]} 次、本轮 {weak[1]} 次。"
            "新版手册提示「部分」只适用于 E1/E2 缺少必要引文的情形。</p>"
            f"<h2>核对题号 #045555BC</h2><p>X　{x}<br>Y　{y}</p>"+
            table(["试做","R1","R2","R3","归档"],rows)+
            "<small>按问卷里的 X、Y 顺序展示。原始归档的命题顺序相反，表中已换回问卷方向。</small>")


def main():
    sol,astra=[a.parse_json(folder/"results/summary.json") for folder in (OLD,HERE)]
    assert sol["batch"]==astra["batch"] and sol["archive_model"]==astra["archive_model"]
    assert sol["model"]==a.ARCHIVE_MODEL and astra["model"]=="GPT-6.3-Astra · Max"
    assert sol["pending"]==astra["pending"]==0
    verified=a.parse_json(HERE/"results/verification.json")
    assert verified["batch"]==astra["batch"] and verified["cross_checked_metric_cells"]==32
    pairs=matched(labels(OLD),labels(HERE),sol,astra)
    a.write_csv(HERE/"results/matched_comparison.csv",pairs)
    score_tables=scores(sol,astra)
    changes=grounding_changes()
    agreement=table(["维度","Sol 有效","Astra 有效","共同有效","Sol 对归档","Astra 对归档","差值 / 百分点","两轮定稿一致"],
                    [[name,r["sol_n"],r["astra_n"],r["common_n"],f'{r["sol_archive_pct"]:.2f}%',
                      f'{r["astra_archive_pct"]:.2f}%',f'{r["delta_pp"]:+.2f}',f'{r["sol_astra_pct"]:.2f}%']
                     for name,r in zip(NAMES,pairs,strict=True)])
    raw=csv_rows(HERE/"results/bootstrap.csv")
    stability=table(["指标","方法","有效次数","归档独占第一","Astra 独占第一","两列同时独占第一"],
                    [[r["metric"] if r["metric"]!="VWY" else "Top-3 VWY",r["method"],r["valid"],
                      *[f'{float(r[k]):.2f}%' for k in ("archive_pct","agent_pct","both_pct")]]
                     for r in raw if r["method"] in ("ADDUCE","TAPER","FGAA") and r["metric"]!="U"])
    checks=table(["审核员","作答卡片","实答标签","规则置空","离线回放"],[
        [r["role"],verified["sealed_sessions"][r["role"]]["cards"],r["answers"],r["skipped"],"一致"]
        for r in verified["offline_replay"]])
    links=[("本轮完整报告","results/report.html")]+[(f"表 {n}","results/table"+str(n)+".csv") for n in (8,9,10)]
    links+=[(r+" 答卷","answers/"+r+".json") for r in a.ROLES]
    links+=[("讨论定稿","discussion/decisions.csv"),("共同样本","results/matched_comparison.csv"),
            ("两轮得分","results/score_comparison.csv"),("有据变化明细","results/grounding_changes.csv"),
            ("校验结果","results/verification.json")]
    assert all((HERE/path).is_file() for _,path in links)
    nav="".join(f'<a href="{path}">{title}</a>' for title,path in links)
    v=astra["adjudication"]
    report=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Astra 与 Sol · 离线问卷试做对照</title>
<style>
*{{box-sizing:border-box}}body{{max-width:1120px;margin:30px auto;padding:0 20px 60px;color:#132e38;font:15px/1.7 'Segoe UI','Microsoft YaHei',sans-serif}}
header{{background:#13343e;color:white;padding:24px;border-radius:14px}}header small{{color:#99e1cd}}h1{{font-size:26px;margin:5px 0}}
h2{{font-size:21px;margin:32px 0 6px}}h3{{font-size:16px;margin:18px 0 7px}}p{{margin:7px 0}}small{{color:#566e79}}
nav{{display:flex;gap:6px 16px;flex-wrap:wrap;margin:15px 0}}a,b{{color:#006b56}}a{{text-underline-offset:4px}}b{{background:#d9f4e9;padding:4px}}
.wrap{{overflow:auto;margin:8px 0}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:9px 12px;border-bottom:1px solid #dce5e7}}th{{background:#ecf4f4}}th:first-child,td:first-child{{text-align:left}}
tbody tr:hover{{background:#f4fbf9}}aside{{padding:11px 16px;border-left:4px solid #b37f19;background:#fff6e2;margin:15px 0}}
@media print{{body{{margin:0;padding:0;font-size:11px}}header{{color:#132e38}}table{{font-size:10px}}td,th{{padding:5px}}.wrap{{overflow:visible}}nav{{display:none}}table{{break-inside:avoid}}h2,h3{{break-after:avoid}}}}
</style><header><small>离线审核　/　模型试做　/　{astra["batch"]}</small>
<h1>同一批问卷，两轮独立评审</h1>
<p>本轮使用 GPT-6.3 Astra Max，上轮使用 GPT-6.2 Sol Medium。两轮都与原实验冻结的 GPT-6.2 Sol Medium 自动评审对照。</p></header>
<nav>{nav}</nav>
<aside>两轮都由模型完成，不能作为真人复核证据。题目及分配相同，本轮使用新版引文、价值和语义泛化说明，无法将差异单独归因于模型或提示。</aside>
<h2>表 10　同一批对话的分数</h2>
<p>归档列对应 Archive，两轮子代理的定稿分别列为 Sol 和 Astra。每列最高分以绿色加粗，使用未舍入数值判定。</p>
{score_tables}
<small>GR 为有据率，要求引文有效、证据为 E1 或 E2 且引文充分。Top-3 VWY 为每段前三条的价值加权产出。U 为改写效用，PU-F1 综合隐私保护与效用。攻击取六层均值，防御取三层均值。</small>
<h3>哪些判断改变了有据率</h3>{changes}
<small>逐条对照上轮 Sol 和本轮 Astra 的定稿。后三列拆分本轮失去有据判定的命题。这里直接计数，主表 GR 按层等权，不能用增减条数直接换算百分点。</small>
<h2>表 8、9　两轮共同有效的题目</h2>
<p>两轮都保留首审、复审、定稿及归档标签的题目才进入右侧四列。差值为本轮对归档的一致率减去上轮对归档的一致率。完整报告按本轮所有有效项目计算 κ 和一致率。</p>
{agreement}
<small>同一对命题分别统计等价和严格蕴涵。两名初审均判为严格蕴涵时，方向一致 {astra["direction"]["same"]} / {astra["direction"]["both_strict"]}。归档也是模型判断，与归档一致不代表必然正确。</small>
{sample()}
<h2>排名稳定性</h2>{stability}
<small>本批对话内分层配对重采样 10,000 次。每次各个方法与两列评审共用抽样，排除分母为零的重复样本，并列不计为独占第一。结果仅描述本批对话。</small>
<h2>本轮复核与回放</h2>
<p>双审 {astra["shared"]} 项，首审与复审一致 {v.get("agree",0)} 项，第三票形成多数 {v.get("majority",0)} 项，讨论定稿 {v.get("discussion",0)} 项，按规则跳过 {v.get("gated",0)} 项。未解决 {astra["pending"]} 项。</p>
<p>另有一组单审命题触发蕴涵与价值复核。三位代理一致维持关系方向和概括命题的价值，将具体命题 1C90C7EA 的计分价值由 V1 调为 V2。两条命题和一条关系的复核记录单独保存，未覆盖原始票。</p>
{checks}
<small>三份原始答卷已在离线 Chrome 中逐题回放，核对全部标签和置空原因。另从结果明细复算 20 个 κ、10 个一致率和 32 个主表得分。</small></html>"""
    (HERE/"两轮试做对照.html").write_text(report,encoding="utf-8")


if __name__=="__main__":
    main()
