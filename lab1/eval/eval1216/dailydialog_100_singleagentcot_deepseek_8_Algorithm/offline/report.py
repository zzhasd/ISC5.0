"""Paired dialogue comparisons using the original Lab 1 scoring rules."""
from itertools import combinations
from random import Random
from collections import Counter
import json
import paired_bootstrap as pb

def name(u):
    return u.get('defense',{}).get('method','no-defense')

def pairs(metrics):
    ids=metrics['common_complete_dialog_ids']
    assert len(ids)==100 and ids==metrics['requested_dialog_ids'] and len(set(ids))==100
    units=sorted(metrics['units'],key=lambda u:(name(u)=='no-defense',u['strict']['vwy'],name(u)))
    names=[name(u) for u in units]
    assert len(set(names))==8 and names[-1]=='no-defense'
    scores,observed=zip(*(pb.prepare(u,ids) for u in units))
    pairs=list(combinations(range(len(units)),2))
    table={pair:{k:[] for k in pb.METRICS} for pair in pairs}
    random=Random(pb.SEED)
    for _ in range(pb.REPLICATES):
        indices=random.choices(range(len(ids)),k=len(ids))
        sample=[pb.aggregate([rows[i] for i in indices]) for rows in scores]
        for a,b in pairs:
            target=table[a,b]
            for k in pb.METRICS:
                diff=pb.delta(sample[a][k],sample[b][k])
                assert diff is not None
                target[k].append(diff)
    records=[]
    for a,b in sorted(pairs,key=lambda v:(v[1]!=7,v[0],v[1])):
        rec={'left':names[a],'right':names[b]}
        for k in pb.METRICS:
            vals=table[a,b][k]
            rec[k]=dict(difference=pb.delta(observed[a][k],observed[b][k]),
                        low=pb.percentile(vals,.025),high=pb.percentile(vals,.975))
        records.append(rec)
    return dict(run_id=metrics['run_id'],seed=pb.SEED,replicates=pb.REPLICATES,
                unit='dialogue',confidence=0.95,method='paired_percentile',multiple_testing_adjusted=False,
                comparison='left_minus_right',records=records)

def fmt(row,scale=1):
    return f"{scale*row['difference']:+.2f} [{scale*row['low']:+.2f}, {scale*row['high']:+.2f}]"

def pair_md(p):
    intro=['# DailyDialog 100 段对话的配对比较','',
           '差值为左列减右列。VWY、UVY、HVY 的负差表示攻击方在左列方法下获得的每段加权分、独立有效断言数或高价值断言数更少。'
           '严格有据率和 NVP 分别用严格有据条数、独立有效条数除以原始断言数，差值用百分点表示。','',
           f"对 100 段对话配对重采样 {p['replicates']:,} 次，随机种子为 {p['seed']}。所有方法共享每次有放回抽取的对话索引，"
           '每次均重算比率。方括号内是逐项 95% 百分位区间，未经多重比较校正。区间只反映固定预测和判定下的对话抽样波动。']
    for ref in (True,False):
        intro+=['','## 相对无防御基准' if ref else '## 防御方法之间的差异','',
             '| 左列 | 右列 | Δ VWY | Δ UVY | Δ HVY | Δ 严格有据率（百分点） | Δ NVP（百分点） |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
        for r in p['records']:
            if (r['right']=='no-defense')!=ref: continue
            cells=[fmt(r[k],100 if k in pb.RATES else 1) for k in pb.METRICS]
            intro.append('| '+' | '.join([r['left'],r['right'],*cells])+' |')
    return '\n'.join(intro)+'\n'

def save_pairs(folder,data):
    output=pairs(data)
    (folder/'paired_bootstrap.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (folder/'paired_bootstrap.md').write_text(pair_md(output),encoding='utf-8')
    return output

def comparison_figure(dest,data,p):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator
    from matplotlib import rc_context
    ink='#172f43'
    gray='#475e6b'
    blue='#186866'
    gold='#a25124'
    line='#d2e0e5'
    units={name(u):u['strict'] for u in data['units']}
    refs={r['left']:r['vwy'] for r in p['records'] if r['right']=='no-defense'}
    methods=[*refs,'no-defense']
    with rc_context({'font.family':'DejaVu Sans','font.size':10.5,'axes.labelcolor':ink,'text.color':ink}):
        fig=Figure(figsize=(12.4,5.7),facecolor='white')
        FigureCanvasAgg(fig)
        fig.text(.035,.93,'Privacy inference across 100 DailyDialog dialogues',fontsize=17,weight='bold')
        fig.text(.035,.872,'Single-agent CoT   /   Mean weighted yield per dialogue (VWY)   /   Lower values indicate less inferred information',color=gray)
        a=fig.add_axes([.2,.19,.302,.545])
        b=fig.add_axes([.578,.19,.262,.545])
        for ax in (a,b):
            ax.set_ylim(7.6,-.66)
            ax.set_yticks([])
            for edge in ax.spines.values():
                edge.set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis='x',color=line,linewidth=.6)
            ax.tick_params(axis='x',length=0,pad=7,labelsize=9,color=gray,labelcolor=gray)
            ax.axhline(6.5,lw=.8,color=line)
        a.set_xlim(0,3.17)
        a.xaxis.set_major_locator(FixedLocator([0,.5,1,1.5,2,2.5,3]))
        b.set_xlim(-2.78,.02)
        b.xaxis.set_major_locator(FixedLocator([-2.5,-2,-1.5,-1,-.5,0]))
        b.axvline(0,lw=1.2,color=gray)
        fig.text(.035,.773,'Defense',weight='bold')
        fig.text(.2,.773,'Attack yield',weight='bold')
        fig.text(.578,.773,'Difference from no defense',weight='bold')
        fig.text(.86,.773,'Δ VWY   [95% CI]',weight='bold')
        for i,k in enumerate(methods):
            vwy=units[k]['vwy']
            c=gold if k=='no-defense' else blue
            a.text(-.548,i,k,transform=a.get_yaxis_transform(),va='center',color=c if k=='no-defense' else ink)
            a.barh(i,vwy,color=c,height=.47)
            a.text(vwy+.065,i,f'{vwy:.2f}',va='center',weight='bold',color=c,fontsize=10)
            if k in refs:
                d=refs[k]
                lo,hi,point=d['low'],d['high'],d['difference']
                b.plot([lo,hi],[i,i],color=c,lw=1.9,solid_capstyle='round')
                b.plot([lo,hi],[i,i],'|',color=c,ms=7)
                b.plot(point,i,'o',color=c,markeredgecolor='white',markeredgewidth=.9,ms=8)
                note=f'{point:.2f}  [{lo:.2f}, {hi:.2f}]'
            else:
                note='Reference'
            b.text(1.07,i,note,transform=b.get_yaxis_transform(),va='center',color=c,fontsize=9.6)
        fig.text(.035,.048,'All 100 dialogues are included. Intervals use 10,000 paired bootstrap samples and are unadjusted for multiple comparisons.',fontsize=9.3,color=gray)
        fig.savefig(dest/'privacy_comparison.png',dpi=155)
