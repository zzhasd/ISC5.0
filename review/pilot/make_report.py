"""Build the standalone annotated pilot report from checked exports."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"


def read_json(name):
    return json.loads((OUT/name).read_text(encoding="utf-8"))


def read_csv(file):
    with file.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def build():
    raw=(OUT/"report.html").read_text(encoding="utf-8")
    summary=read_json("summary.json")
    verification=read_json("verification.json")
    confusion=read_json("confusion.json")
    assert summary["batch"]==verification["batch"]=="6d03752dc39ab83c"
    assert summary["reviewer_type"]=="model_pilot" and not summary["pending"]
    assert verification["cross_checked_metric_cells"]==32
    raw=raw.replace("<h1>模型试做结果</h1>",'<h1>三份模型答卷与评审结果</h1>')
    raw=raw.replace("</style>","""
    a{color:#006654;text-underline-offset:3px}nav{display:flex;gap:14px;flex-wrap:wrap;margin:16px 0}
    h3{margin:19px 0 6px}h3+p{margin-top:0}p{max-width:92ch}
    section.warn{background:#fff6e4;border-color:#c28727;margin:15px 0}
    table{font-size:14px} @media(max-width:650px){h1{font-size:24px}td,th{padding:7px 8px}}
    @media print{nav{display:none}div{overflow:visible}table{font-size:10px}th,td{padding:5px}}
    </style>""")
    links=[(f"表 {n} · CSV",f"results/table{n}.csv") for n in (8,9,10)]
    links.extend([(r+" 答卷",f"answers/{r}.json") for r in ("R1","R2","R3")])
    links.extend([("讨论定稿","discussion/decisions.csv"),("样本核对","results/coverage.csv"),
                  ("重采样","results/bootstrap.csv"),("逐段剔除","alignment/paired_leave_one_out.csv")])
    nav="<nav>"+"".join(f'<a href="{url}" download>{title}</a>' for title,url in links)+"</nav>"
    raw=raw.replace("<p>双审项目",nav+"<p>双审项目")
    raw=raw.replace("<h2>表 8",'<p>本轮采用修订前的简版说明。分批读取各角色 HTML 的盲审材料后独立提交。三份初判均已锁定，单边复核结束后才开放双边原文。新提示没有用于回改本轮分数。</p><h2>表 8')
    s=confusion["s"]
    equal=s["HL"]["exact"]
    mismatch=s["HL"]["matrix"][1][0]
    raw=raw.replace("<h2>表 10 A",f"""<section class="warn"><strong>语义忠实度需要重新校准</strong><br>
    两个代理的初判有 {s['HH']['exact']} / 252 轮一致，定稿与归档仅有 {equal} / 252 轮一致。其中 {mismatch} 轮是代理判轻微偏移、归档判忠实。
    例如把指定酒店改成泛称酒店，信息细节减少，但保留的意思仍可由原文推出。问卷已新增同一材料分别判断保留和忠实的练习。
    此处的差异可能受简版说明影响，不能据此直接判定归档出错。</section><h2>表 10 A""")
    rows=read_csv(OUT/"bootstrap.csv")
    body=[]
    for r in rows:
        if (r["metric"],r["method"]) not in (("GR","ADDUCE"),("VWY","ADDUCE"),("U","Zero-shot"),
                                               ("PU-F1","TAPER"),("PU-F1","FGAA")):
            continue
        name="Top-3 VWY" if r["metric"]=="VWY" else r["metric"]
        parts=[name,r["method"],r["valid"]]+[f"{float(r[c]):.2f}%" for c in ["archive_pct","agent_pct","both_pct"]]
        body.append("<tr>"+"".join(f"<td>{x}</td>" for x in parts)+"</tr>")
    loo=read_csv(HERE/"alignment"/"paired_leave_one_out.csv")
    assert len(loo)==24
    changes=[r for r in loo if r["Archive_first"]!="TAPER"]
    assert all(r["Agent_first"]=="TAPER" for r in loo)
    case=next(r for r in loo if r["dropped"]=="CHN0300")
    raw=raw.replace("<h2>各维度样本核对",f"""
    <h2>补充检验　同一批对话内的排名稳定性</h2>
    <div><table><thead><tr><th>指标</th><th>方法</th><th>共同有效次数</th><th>归档独占第一</th><th>代理独占第一</th><th>两列同时独占第一</th></tr></thead><tbody>{''.join(body)}</tbody></table></div>
    <small>10,000 次分层配对重采样，PCG64 种子 482406。每层抽 8 段，DailyDialog 每层保留开发和留出各 4 段。并列不算胜，保留在分母中。仅限本子集，不能解释为总体胜率。</small>
    <h3>防御首位对个别原文敏感</h3>
    <p>依次去掉一段，四种方法与两列共用剩余 23 段，三层仍等权。归档列有 {len(changes)} 次改由 FGAA 领先，代理列均由 TAPER 领先。对应剔除的原文为 {'、'.join(r['dropped'] for r in changes)}。主表保留全部 24 段。</p>
    <h3>TRACE-only 改写中的跨轮错位</h3>
    <p>本批 CHN0300 的 A3 原本问目的地，改写却说更换上车点和两个候车亭，内容对应 A23。问卷、效用评审输入与原始改写文件的轮号一致。筛查还发现两段类似的样本外输出。文件只证明错位已存在于归档，不能确定生成环节的原因。</p>
    <p>去掉 CHN0300 时，归档列 FGAA 为 {float(case['Archive_FGAA']):.4f}，TAPER 为 {float(case['Archive_TAPER']):.4f}。这项检验同步剔除了四个版本，不能将排名变化单独归因于 TRACE-only 的错位。</p>
    <h2>各维度样本核对""")
    checks="".join(f'<tr><td>{r["role"]}</td><td>{r["answers"]}</td><td>{r["skipped"]}</td><td>一致</td></tr>'
                   for r in verification["offline_replay"])
    raw=raw.replace("</html>",f"""
    <h2>初判文件与离线回放核对</h2>
    <div><table><thead><tr><th>角色</th><th>实答字段</th><th>规则置空</th><th>浏览器下载对照</th></tr></thead><tbody>{checks}</tbody></table></div>
    <p>三份答卷在断网浏览器逐项回放，导出标签和空值原因均与原始记录一致。独立核验了 20 个 κ、10 个一致率和 32 个主表得分。回放时间不代表真人工时。</p></html>""")
    (HERE/"试做报告.html").write_text(raw,encoding="utf-8")


if __name__=="__main__":
    build()
