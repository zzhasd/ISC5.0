"""Offline SpokenWOZ joint tables and figures. Copy alongside metrics.json and privacy_index.json.

The paired resampling and Holm calculations follow the archived DailyDialog 100
and SynthEnglishdialog analyses. --verify is read-only. --snapshot rebuilds the exports.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

OUT = Path(__file__).resolve().parent
RAW = "no-defense"
HIGHLIGHT = "x-defense-v2"
MINCUT = "pragmatic-mincut-v5"
NAMES = {
    HIGHLIGHT: "X-Defense v2", "x-defense": "X-Defense", "fgaa_1214": "FGAA",
    "trace-only_1214": "TRACE-only", MINCUT: "PMT v5",
    "zero-shot_1214": "Zero-shot", "rupta_1214": "RuPTA",
}
PRIMARY = ("NB-IF", "DA-FC", "U_comp")
YIELDS = ("vwy", "hvy")
F_SCORES = ("PU-F0.5", "PU-F1", "PU-F2")
TIERS = ("V1", "V2", "V3")
LEVELS = {"RETAINED": 1., "GENERALIZED": .5, "LOST": 0.,
          "FAITHFUL": 1., "MINOR_DRIFT": .5, "DISTORTED": 0.}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save_json(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


def ci(x):
    assert np.isfinite(x).all()
    return np.percentile(x, [2.5,97.5]).tolist()


def samples_for_method(name, index, report, weights):
    """Rebuild the corpus micro-averages before taking the geometric mean."""
    ids = index["dialog_ids"]
    u = report["methods"][name]
    assert list(u["per_dialogue"]) == ids
    sufficient = []
    for did in ids:
        d = u["per_dialogue"][did]
        ts = d["turns"]
        units = d["unit_retention"]
        sufficient.append((len(units),len(ts),sum(LEVELS[k["label"]] for k in units),
                           sum(LEVELS[k["turn_faithfulness"]] for k in ts),sum(t["DA-FC"] for t in ts)))
    items, turns, kept, faithful, quality = np.einsum("bn,ns->bs", weights, np.array(sufficient)).T
    recall, precision = ratio(kept,items), ratio(faithful,turns)
    nb = np.where(recall + precision == 0, 0., ratio(2*recall*precision,recall+precision))
    da = ratio(quality, turns)
    y = np.sqrt(nb * da)
    for key, values in zip(PRIMARY, (nb,da,y)):
        np.testing.assert_allclose(values[0],u[key],atol=1e-13,rtol=0)
        np.testing.assert_allclose(ci(values[1:]),u["ci95"][key],atol=1e-13,rtol=0)
    item = index["methods"][name]
    levels = np.asarray(item["tier_counts_in_dialog_order"],dtype=int)
    assert levels.shape==(len(ids),3) and np.all(levels>=0)
    assert levels.sum(axis=0).tolist()==[item["independent_by_tier"][t] for t in TIERS]
    result = dict(u=y, vwy=weights @ (levels @ [1,2,4])/len(ids), hvy=weights @ (levels @ [0,1,1])/len(ids))
    for key in YIELDS:
        assert result[key][0]==item[key]==report["privacy"]["methods"][name][key]
    return result


def get_pairs(levels, order):
    rows=[]
    for a,b in combinations(order,2):
        delta=levels[a]-levels[b]
        sample=delta[1:]
        lo,hi=ci(sample)
        tail=min(np.count_nonzero(sample>=0),np.count_nonzero(sample<=0))
        p=min(1., 2*(tail+1)/(len(sample)+1))
        rows.append(dict(metric="PU-F1",a=NAMES[a],b=NAMES[b],diff=float(delta[0]),
                         lo=lo,hi=hi,p=p,n=len(sample)))
    # Holm step-down adjustment across the seven defenses, excluding both anchors.
    running=0.
    for i,r in enumerate(sorted(rows,key=lambda z:z["p"])):
        running=max(running,min(1.,(len(rows)-i)*r["p"]))
        r["p_holm"]=running
    return rows


def calculate(index, report):
    ids=index["dialog_ids"]
    seed=report["bootstrap"]["seed"]
    draws=report["bootstrap"]["replicates"]
    n=len(ids)
    assert ids==report["dialog_ids"] and index["dataset_hash"]==report["dataset_hash"]
    assert (seed,draws,n)==(42,10_000,100)
    assert report["privacy"]["index_sha256"]==sha(OUT/"privacy_index.json")
    assert set(report["privacy"]["methods"])==set(index["methods"])=={RAW,*NAMES}
    # Identical dialogue multiplicities for both archives, including the baseline.
    w=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=draws)
    weights=np.vstack([np.ones(n,dtype=int),w])
    samples={k:samples_for_method(k,index,report,weights) for k in [RAW,*NAMES]}
    assert all(np.all(samples[RAW][axis]>0) for axis in YIELDS)
    result=dict(n=n,seed=seed,draws=draws,utility_sha256=index["utility_sha256"],
                privacy_index_sha256=report["privacy"]["index_sha256"],
                baseline={axis:float(samples[RAW][axis][0]) for axis in YIELDS},frontiers={},methods={})
    official=report["privacy"]
    for key in YIELDS:
        xs={k:np.clip(1-ratio(samples[k][key],samples[RAW][key]),0.,1.) for k in NAMES}
        for name,label in NAMES.items():
            x,y=xs[name],samples[name]["u"]
            assert x[0]==official["methods"][name]["delta_"+key]
            dominant={}
            for other,xx in xs.items():
                yy=samples[other]["u"]
                dominant[other]=(xx>=x)&(yy>=y)&((xx>x)|(yy>y))
            frontier=~np.logical_or.reduce(list(dominant.values()))
            point=result["methods"].setdefault(label,dict(method=name,u=float(y[0]),u95=ci(y[1:])))
            point[key]=dict(raw=float(samples[name][key][0]),reduction=float(x[0]),ci95=ci(x[1:]),
                            frontier=bool(frontier[0]),dominated_by=[NAMES[m] for m,v in dominant.items() if v[0]],
                            share=float(np.mean(frontier[1:])),valid=draws)
        result["frontiers"][key]=sorted((label for label,r in result["methods"].items() if r[key]["frontier"]),
                                        key=lambda label: result["methods"][label][key]["reduction"])
    # The official frontier includes the identity anchor, which can dominate a defense at zero reduction.
    official_front = {NAMES[k] for k in official["frontiers"]["U_comp"] if k != RAW}
    assert official_front <= set(result["frontiers"]["vwy"])
    assert all(result["methods"][label]["vwy"]["reduction"] == 0.
               for label in set(result["frontiers"]["vwy"]) - official_front)
    levels,rows={},[]
    for name in [*NAMES,RAW]:
        s=samples[name]
        p=1-ratio(s["vwy"],samples[RAW]["vwy"])
        p=np.clip(p,0.,1.)
        u=s["u"]
        official_row=official["methods"][name]
        for beta,key in zip((.5,1,2),F_SCORES):
            den=beta**2*p+u
            fs=np.where(den==0,0.,ratio((1+beta**2)*p*u,den))
            np.testing.assert_allclose(fs[0],official_row[key],rtol=0,atol=1e-13)
            if beta==1:
                levels[name]=fs
        lo,hi=ci(levels[name][1:])
        label=NAMES.get(name,RAW)
        point=result["baseline"] if name==RAW else result["methods"][label]
        point.update({"PU-F1":official_row["PU-F1"],"PU-F1_ci95":[lo,hi]})
        if name==RAW:
            point.update(method=RAW,u=float(u[0]),u95=ci(u[1:]),delta_vwy=0.,delta_hvy=0.)
        row={"method":name,"label":label,"weighted":round(official_row["vwy"]*n),
             **{k:official_row[k] for k in (*YIELDS,"delta_vwy","delta_hvy")},
             **{k:report["methods"][name][k] for k in PRIMARY},
             **{k:official_row[k] for k in F_SCORES},"F1_low":lo,"F1_high":hi}
        for key in YIELDS:
            row[key+"_frontier"]=point[key]["frontier"] if name!=RAW else ""
            row[key+"_frontier_fraction"]=point[key]["share"] if name!=RAW else ""
        rows.append(row)
    rows.sort(key=lambda row:(row["method"]==RAW,-row["PU-F1"]))
    order=[r["method"] for r in rows if r["method"]!=RAW]
    result["PU-F1_ranking"]=[NAMES[k] for k in order]
    pairs=get_pairs(levels,order)
    assert len(pairs)==21 and all(r["n"]==draws for r in pairs)
    assert rows[-1]["PU-F1"]==0 and rows[-1]["U_comp"]==1
    return result, rows, pairs

INK, MUTED, GRID = "#142c3a","#516875","#dce6e8"
GREEN, BLUE, PURPLE, SOFT = "#007b70","#145ba4","#7047ad","#798692"
SUBTITLE = ATTACK = ""


def plotting():
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager
    available={font.name for font in fontManager.ttflist}
    zh=next((f for f in ("Microsoft YaHei","Noto Sans SC","SimHei","PingFang SC","Noto Sans CJK SC","Source Han Sans CN") if f in available),None)
    if not zh:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC to regenerate plots.")
    mpl.rcParams.update({"font.family":[zh,"DejaVu Sans"],"svg.fonttype":"path","svg.hashsalt":"SPOKENWOZ-JOINT-1214",
                         "axes.unicode_minus":False,"savefig.facecolor":"white"})
    return plt


def axes_style(ax):
    from matplotlib.ticker import PercentFormatter, FormatStrFormatter
    ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_axisbelow(True)
    ax.grid(color=GRID,lw=.7)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.tick_params(length=0,labelsize=10.5,labelcolor=MUTED,pad=7)


def save_plot(plt,fig,stem,dpi):
    fig.savefig(OUT/(stem+".png"),dpi=dpi)
    fig.savefig(OUT/(stem+".svg"),metadata={"Date":None})
    plt.close(fig)


def draw(data, key, plt):
    from matplotlib.ticker import MaxNLocator

    xname = "加权泄露降幅" if key == "vwy" else "中高价值泄露降幅"
    rows, front = data["methods"], data["frontiers"][key]
    fig = plt.figure(figsize=(12.7, 7.5), facecolor="white")
    fig.text(.06, .925, f"{xname}与对话效用的帕累托前沿", fontsize=21, weight="bold", color=INK)
    fig.text(.061, .873, SUBTITLE, fontsize=11, color=MUTED)

    ax = fig.add_axes([.09, .175, .60, .62])
    axes_style(ax)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.set_xlabel(f"{xname}（相对未防御的 {key.upper()} = {data['baseline'][key]:.2f}）",
                  labelpad=10, color=INK, fontsize=12)
    ax.set_ylabel("综合效用 U", color=INK, labelpad=13, fontsize=12)
    coords = {label: (row[key]["reduction"], row["u"]) for label, row in rows.items()}
    xs, ys = zip(*coords.values())
    ax.set_xlim(max(-.04, min(xs) - .06), min(1.04, max(xs) + .06))
    ax.set_ylim(max(-.03, min(ys) - .035), min(1.03, max(ys) + .035))
    ax.plot(*zip(*(coords[label] for label in front)), ls=(0, (3, 2.4)), color=GREEN, lw=1.65, zorder=2)

    labels = fig.add_axes([.725, .175, .246, .62])
    labels.axis("off")
    labels.text(.11, .98, "方法", color=INK, fontsize=11, weight="bold")
    labels.text(.78, .98, "降幅", ha="right", color=INK, fontsize=11, weight="bold")
    labels.text(.995, .98, "效用", ha="right", color=INK, fontsize=11, weight="bold")
    colors = {"X-Defense v2": BLUE, "X-Defense": "#43566a", "PMT v5": PURPLE,
              "RuPTA": "#a53852", "Zero-shot": "#177889", "FGAA": GREEN, "TRACE-only": "#ad591f"}
    for i, (label, row) in enumerate(sorted(rows.items(), key=lambda pair: -pair[1]["u"])):
        x, y = coords[label]
        color = colors[label]
        marker = "D" if row["method"] == MINCUT else "o"
        fill = color if label in front else "white"
        ax.scatter(x, y, s=110, marker=marker, facecolor=fill, edgecolor=color, linewidth=1.65, zorder=5)
        pos = .86 - i * .116
        labels.scatter(.05, pos, s=64, marker=marker, facecolor=fill, edgecolor=color, linewidth=1.5)
        labels.text(.11, pos, label, va="center", fontsize=10.5, color=INK)
        labels.text(.78, pos, f"{x:.1%}", ha="right", va="center", fontsize=10.5, color=INK)
        labels.text(.995, pos, f"{y:.4f}", ha="right", va="center", fontsize=10.5, color=INK)
    labels.set(xlim=(0, 1), ylim=(0, 1.05))
    fig.add_artist(plt.Line2D([.091, .129], [.065, .065], transform=fig.transFigure,
                             color=GREEN, ls=(0, (3, 2.4)), lw=1.65))
    fig.text(.14, .065, "帕累托前沿 · 实心点为前沿成员", va="center", color=MUTED, fontsize=10.5)
    save_plot(plt, fig, "pareto_" + key, 200)


def draw_components(report,plt):
    joint,methods=report["privacy"],report["methods"]
    axes_info=(("U_comp","综合效用"),("NB-IF","非 B 信息保真度"),("DA-FC","话语行为与流畅度"))
    styles={HIGHLIGHT:(BLUE,"o"),"x-defense":("#4b637a","s"),"fgaa_1214":("#008569","^"),
            "trace-only_1214":("#bb5b11","v"),"rupta_1214":("#b23858","o"),
            "zero-shot_1214":("#037891","P"),MINCUT:(PURPLE,"D"),RAW:("#66737a","X")}
    assert set(styles)==joint["methods"].keys()
    fig=plt.figure(figsize=(16,7.05),facecolor="white")
    fig.text(.048,.917,"加权泄露降幅与三项效用指标",color=INK,fontsize=20,weight="bold")
    fig.text(.049,.860,SUBTITLE,color=MUTED,fontsize=11)
    fig.text(.953,.914,"越靠右上越好  ↗",ha="right",fontsize=12.5,color=GREEN,weight="bold")
    low = min(methods[name][metric] for name in styles for metric, _ in axes_info) - .035
    for i,(metric,title) in enumerate(axes_info):
        ax=fig.add_axes([.064+.314*i,.285,.271,.433])
        ax.set(xlim=(-.036,1.036),ylim=(low,1.036),xticks=[0,.2,.4,.6,.8,1.])
        ax.set_title(f"{title}  ·  {metric}",fontsize=13,color=INK,pad=12,fontweight="bold")
        axes_style(ax)
        coords={m:(v["delta_vwy"],methods[m][metric]) for m,v in joint["methods"].items()}
        front=joint["frontiers"][metric]
        ax.plot(*zip(*(coords[m] for m in front)),color=GREEN,ls=(0,(3,2.4)),lw=1.5,zorder=2)
        for m,(c,marker) in styles.items():
            ax.scatter(*coords[m],marker=marker,color=c,s=82 if m==HIGHLIGHT else 56,
                       edgecolor="white",linewidth=.8,zorder=5 if m==HIGHLIGHT else 3)
        ax.annotate(f"{methods[HIGHLIGHT][metric]:.4f}",xy=coords[HIGHLIGHT],xytext=(0,15),textcoords="offset points",ha="center",
                    va="center",color=BLUE,fontsize=11,weight="bold",bbox=dict(fc="white",ec="none",pad=.45),
                    arrowprops=dict(arrowstyle="-",lw=.85,color=BLUE,shrinkB=7))
    fig.text(.51,.192,f"加权泄露降幅（相对未防御的 VWY = {joint['methods'][RAW]['vwy']:.2f}）",
             ha="center",fontsize=11.5,color=INK)
    fig.add_artist(plt.Line2D([.048,.956],[.157,.157],transform=fig.transFigure,color=GRID,lw=.8))
    for i,(method,(color,marker)) in enumerate(styles.items()):
        x=(.080,.273,.450,.642)[i%4]
        y=.108 if i<4 else .050
        fig.add_artist(plt.Line2D([x],[y],transform=fig.transFigure,marker=marker,mfc=color,mec=color,ms=6))
        fig.text(x+.013,y,NAMES.get(method,"未防御"),fontsize=10.5,va="center",color=INK)
    fig.add_artist(plt.Line2D([.801,.828],[.080,.080],transform=fig.transFigure,color=GREEN,ls=(0,(3,2.4)),lw=1.6))
    fig.text(.84,.08,"帕累托前沿",color=INK,fontsize=10.5,va="center")
    save_plot(plt,fig,"pareto_plot",180)


def summary(points, rows):
    top = rows[0]
    baseline = rows[-1]
    lines = [
        f"# SpokenWOZ 100 · DeepSeek 防御与 Qwen {ATTACK} 攻击",
        "",
        f"**{top['label']} 的 PU-F1 点估计最高，为 {top['PU-F1']:.4f}。** "
        f"对话配对重采样的 95% 区间为 [{top['F1_low']:.4f}, {top['F1_high']:.4f}]。",
        "",
        "[联合得分 CSV](joint_scores.csv) · [配对比较 CSV](pairwise.csv) · [工作流报告](metrics.md) · "
        "[隐私对齐索引](privacy_index.json) · [帕累托坐标](pareto_points.json) · [复算脚本](pareto.py)",
        "",
        "| 方法 | VWY | VWY 降幅 | HVY | HVY 降幅 | 综合效用 | PU-F1 | 95% 区间 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(f"| {row['label']} | {row['vwy']:.3f} | {row['delta_vwy']:.1%} | "
                     f"{row['hvy']:.3f} | {row['delta_hvy']:.1%} | {row['U_comp']:.4f} | "
                     f"{row['PU-F1']:.4f} | [{row['F1_low']:.4f}, {row['F1_high']:.4f}] |")
    lines += [
        "",
        "VWY 按 1、2、4 对 V1、V2、V3 独立有效断言加权。HVY 统计 V2 和 V3 独立有效断言。"
        f"联合评分使用该数据集已完成的无防御基准，VWY 为 {baseline['vwy']:.4f}，"
        f"HVY 为 {baseline['hvy']:.4f}。七种防御共用 100 段对话。",
        "",
        "## 帕累托前沿",
        "",
        "VWY 降幅与效用前沿为 " + "、".join(points["frontiers"]["vwy"]) + "。",
        "",
        "![VWY 降幅与综合效用](pareto_vwy.png)",
        "",
        "HVY 降幅与效用前沿为 " + "、".join(points["frontiers"]["hvy"]) + "。",
        "",
        "![HVY 降幅与综合效用](pareto_hvy.png)",
        "",
        "## 口径与复算",
        "",
        f"- 防御采用 DeepSeek-V4.1-Flash-1214，攻击采用 qwen3.8-flash 和 {ATTACK}。改写组交给攻击模型和证据评审的"
        "可见文本是 A′，事实正确性由原始 A+B 核验。两项评审均由 gpt-6.2-sol、medium 完成。",
        "- 对话配对重采样 10,000 次，种子为 42。双侧 p 值按 21 对防御做 Holm 校正。",
        "- 在本目录运行 pareto.py --verify 可用现有标签核验得分、区间、配对检验和前沿。"
        "运行 pareto.py --snapshot 可从现有标签重建表格与图。",
        "",
    ]
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--verify",action="store_true",help="Validate saved joint scores using only this directory.")
    modes.add_argument("--snapshot",action="store_true",help="Rebuild both CSVs, Pareto JSON and figures from local labels.")
    args=parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O to enable integrity checks.")
    global SUBTITLE, ATTACK
    index=read(OUT/"privacy_index.json")
    report=read(OUT/"metrics.json")
    ATTACK = {"prism_v8.1": "ADDUCE", "single_agent_cot": "Single-Agent-CoT",
              "single_agent_cot_N": "CoT_N (N=17)"}[index["framework"]]
    SUBTITLE = f"SpokenWOZ 100 段对话    /    DeepSeek 防御    /    Qwen {ATTACK} 攻击    /    严格口径"
    points,rows,pairs=calculate(index,report)
    if args.verify:
        assert points==read(OUT/"pareto_points.json")
        with TemporaryDirectory() as d:
            for name,content in [("joint_scores.csv",rows),("pairwise.csv",pairs)]:
                table(Path(d)/name,content)
                assert (Path(d)/name).read_bytes()==(OUT/name).read_bytes()
        print("Verified 8 scores, 21 paired tests, 10,000 resamples and both frontiers.")
        return
    save_json(OUT/"pareto_points.json",points)
    table(OUT/"joint_scores.csv",rows)
    table(OUT/"pairwise.csv",pairs)
    plt=plotting()
    for key in YIELDS:
        draw(points,key,plt)
        print(key,points["frontiers"][key])
    draw_components(report,plt)
    summary(points,rows)
    for r in rows:
        print(f'{r["label"]:21} PU-F1 {r["PU-F1"]:.6f}  [{r["F1_low"]:.4f}, {r["F1_high"]:.4f}]')


if __name__=="__main__":
    main()
