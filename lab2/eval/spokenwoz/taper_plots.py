"""Vector and raster figures for the seven SpokenWOZ defenses."""
import json
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter, FormatStrFormatter


INK, MUTED, GRID = "#152C40", "#4F6274", "#D7E1E8"
FRONT = "#207459"
STYLE = {
    "TAPER": ("#C52237","*"),
    "TAPER w/o M1": ("#006F79","^"),
    "TAPER w/o M2": ("#1475B2","v"),
    "TAPER w/o M3": ("#253967","D"),
    "Zero-shot": ("#657B90","o"),
    "FGAA": ("#86539B","s"),
    "TRACE": ("#B2570E","X"),
}
TITLES = {"vwy":"Value-weighted leakage", "hvy":"High-value leakage (V2 + V3)"}
NOTE = "SpokenWOZ   /   100 dialogues   /   DeepSeek-V4.1-Flash-1214 defense and ADDUCE attack"


def save(fig, folder, stem):
    for ext in ("png","svg","pdf"):
        options = {"png":{}, "svg":{"Date":None}, "pdf":{"CreationDate":None,"ModDate":None}}
        fig.savefig(folder/(stem+"."+ext),dpi=190,facecolor="white",metadata=options[ext])
    plt.close(fig)


def heading(fig,title):
    fig.text(.056,.918,title,fontsize=19,weight="bold",color=INK)
    fig.text(.057,.859,NOTE,fontsize=10.4,color=MUTED)
    fig.add_artist(Line2D([.056,.963],[.818,.818],color=GRID,lw=1,transform=fig.transFigure))


def marker(ax,x,y,label,small=False,**kwargs):
    color, shape = STYLE[label]
    size = {"TAPER":235, "TAPER w/o M3":100}.get(label,88)
    hollow = label == "TAPER w/o M3"
    ax.scatter(x,y,marker=shape,s=size*(.60 if small else 1),facecolor="none" if hollow else color,
               edgecolor=color if hollow else "white",linewidth=1.5 if hollow else .8,
               zorder=6 if hollow else 5,**kwargs)


def chart_style(ax):
    ax.tick_params(colors=MUTED,labelsize=9.4,length=0,pad=6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="both",color=GRID,lw=.6)


def plot_xy(ax, pts, key, left):
    chart_style(ax)
    m = pts["methods"]
    xy = {k:(p[key]["reduction"],p["u"]) for k,p in m.items()}
    xs, ys = zip(*xy.values())
    span = max(.10,max(xs)-min(xs))
    xmin = min(min(xs),max(xs)-span)
    ax.set_xlim(max(-.03,xmin-.105*span),min(1.06,max(xs)+.105*span))
    ax.set_ylim(math.floor((min(ys)-.026)*20)/20,math.ceil((max(ys)+.026)*20)/20)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
    ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_title(TITLES[key],loc="left",color=INK,weight="bold",fontsize=11.6,pad=12)
    ax.set_xlabel(key.upper()+" reduction",color=INK,labelpad=8,fontsize=10.6)
    if left:
        ax.set_ylabel("Composite utility (U)",color=INK,labelpad=6,fontsize=10.6)
    else:
        ax.tick_params(labelleft=False)
    order = pts["frontiers"][key]
    ax.plot(*zip(*(xy[label] for label in order)),color=FRONT,lw=1.6,ls=(0,(4,2.5)),zorder=2)
    for label in STYLE:
        marker(ax,*xy[label],label)
    if key == "vwy" and abs(xy["TAPER"][0] - xy["TAPER w/o M3"][0]) < .04:
        for label,short,dx,dy in (("TAPER","TAPER",-26,-24),("TAPER w/o M3","w/o M3",25,20)):
            color = STYLE[label][0]
            ax.annotate(short,xy=xy[label],xytext=(dx,dy),textcoords="offset points",
                        ha="center",va="center",color=color,fontsize=9.2,weight="bold",zorder=7,
                        arrowprops={"arrowstyle":"-","color":color,"lw":.9,"shrinkB":6})


def pareto(folder,pts,keys):
    dual = len(keys)==2
    fig = plt.figure(figsize=(13.5 if dual else 9.9,5.25))
    heading(fig, "Privacy and utility Pareto frontiers" if dual else TITLES[keys[0]]+" and utility")
    if dual:
        panels = [(.071,.216,.262,.485),(.366,.216,.262,.485)]
        legend = [.661,.15,.309,.595]
    else:
        panels = [(.099,.216,.415,.485)]
        legend = [.557,.15,.405,.595]
    for j,key in enumerate(keys):
        plot_xy(fig.add_axes(panels[j]),pts,key,j==0)
    tab = fig.add_axes(legend)
    tab.axis("off")
    tab.set(xlim=(0,1),ylim=(0,1))
    for x,col in ((.01,"Defense"),(.574,"VWY red."),(.794,"HVY red."),(.98,"U")):
        tab.text(x,.962,col,ha="left" if x==.01 else "right",fontsize=10.2,weight="bold",color=INK)
    tab.axhline(.916,color=GRID,lw=.9)
    for i,label in enumerate(STYLE):
        d = pts["methods"][label]
        y = .842 - .117*i
        if i==4:
            tab.axhline(y+.06,color=GRID,lw=.9)
        marker(tab,.03,y,label,small=True)
        tab.text(.079,y,label,va="center",fontsize=10.1,color=INK,weight="bold" if i==0 else "normal")
        for x,key in ((.574,"vwy"),(.794,"hvy")):
            front=d[key]["frontier"]
            tab.text(x,y,f"{d[key]['reduction']:.1%}",ha="right",va="center",fontsize=10.1,
                     weight="bold" if front else "normal",color=FRONT if front else INK)
        tab.text(.98,y,f"{d['u']:.4f}",ha="right",va="center",fontsize=10.1,color=INK)
    fig.add_artist(Line2D([.057,.095],[.068,.068],color=FRONT,lw=1.5,ls=(0,(4,2.5)),transform=fig.transFigure))
    fig.text(.103,.068,"Pareto frontier",va="center",color=FRONT,weight="bold",fontsize=10)
    fig.text(.285 if not dual else .235,.068,
             "Bold reductions indicate frontier membership. Both reductions use the no-defense baseline.",
             va="center",fontsize=9.4,color=MUTED)
    save(fig,folder,"pareto" if dual else "pareto_"+keys[0])


def interval(ax,y,center,lo,hi,label):
    color,shape = STYLE[label]
    ax.plot([lo,hi],[y,y],lw=2.0,solid_capstyle="round",color=color,zorder=3)
    ax.scatter([center],[y],s=152 if label=="TAPER" else 54,marker=shape,edgecolor="white",lw=.8,
               facecolor=color,zorder=4)


def pu_f1(folder,rows,primary):
    scores = {r["label"]:r for r in rows}
    tests = {r["b"]:r for r in primary}
    fig = plt.figure(figsize=(13.5,5.15))
    heading(fig,"PU-F1 and paired differences")
    score = fig.add_axes([.188,.196,.228,.508])
    delta = fig.add_axes([.616,.196,.197,.508])
    for ax in (score,delta):
        chart_style(ax)
        ax.grid(axis="y",visible=False)
        ax.set(yticks=[],ylim=(6.5,-.5))
        ax.axhline(3.5,color=GRID,lw=.8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.margins(x=.085)
    delta.axvline(0,ls=(0,(3,2)),lw=1.2,color=MUTED,zorder=1)
    for x,txt,align in ((.056,"Defense","left"),(.188,"PU-F1","left"),(.595,"Estimate and 95% CI","right"),
                        (.616,"TAPER minus defense","left"),(.871,"Diff.","right"),(.96,"Holm p","right")):
        fig.text(x,.744,txt,ha=align,color=INK,weight="bold",fontsize=10.5)
    for i,label in enumerate(STYLE):
        y=.196+.508*(6.5-i)/7
        d=scores[label]
        fig.text(.056,y,label,color=INK,va="center",fontsize=11,weight="bold" if i==0 else "normal")
        interval(score,i,d["PU-F1"],d["F1_low"],d["F1_high"],label)
        fig.text(.595,y,f"{d['PU-F1']:.4f}  [{d['F1_low']:.4f}, {d['F1_high']:.4f}]",
                 va="center",ha="right",color=INK,fontsize=10.2,weight="bold" if i==0 else "normal")
        if label not in tests:
            continue
        p=tests[label]
        interval(delta,i,p["diff"],p["lo"],p["hi"],label)
        fig.text(.871,y,f"{p['diff']:+.4f}",va="center",ha="right",color=INK,fontsize=10.3)
        ptext = "<0.001" if p["p_holm_21"]<.001 else f"{p['p_holm_21']:.4f}"
        fig.text(.96,y,ptext,va="center",ha="right",color=INK,fontsize=10.3,
                 weight="bold" if p["p_holm_21"]<.05 else "normal")
    fig.text(.056,.054,"95% intervals use 10,000 paired dialogue resamples. Holm correction covers all 21 pairwise comparisons among the seven defenses.",
             fontsize=9.9,color=MUTED)
    save(fig,folder,"pu_f1")


def render(folder,rows,primary,points):
    assert set(points["methods"]) == set(STYLE)
    with matplotlib.rc_context({"font.family":["Arial","DejaVu Sans"],"pdf.fonttype":42,
            "svg.fonttype":"path","svg.hashsalt":"spokenwoz_ds_1214","axes.unicode_minus":False}):
        for keys in (("vwy","hvy"),("vwy",),("hvy",)):
            pareto(folder,points,keys)
        pu_f1(folder,rows,primary)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[2]/"result/SpokenWOZ100_taper_deepseek_1214"
    def read_rows(filename, numbers):
        with (folder/filename).open(encoding="utf-8-sig",newline="") as stream:
            return [{**r, **{k:float(r[k]) for k in numbers}} for r in csv.DictReader(stream)]
    render(folder,read_rows("joint_scores.csv",("PU-F1","F1_low","F1_high")),
           read_rows("comparisons.csv",("diff","lo","hi","p_holm_21")),
           json.loads((folder/"pareto_points.json").read_bytes()))
