"""Verify this DailyDialog privacy archive offline, optionally rebuilding reports."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import defaultdict,Counter
from contextlib import closing
import hashlib, json, sqlite3, argparse
import eval_caculate as m
import eval_prompt as rubric
import report

def read(p):
    return json.loads(p.read_bytes())

def lines(p):
    return [json.loads(line) for line in p.read_bytes().splitlines() if line.strip()]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def canonical(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':'))

def digest(obj):
    return hashlib.sha256(canonical(obj).encode('utf-8')).hexdigest()

def request(e,rows,visible,full,judge):
    step=e['step']
    if step=='evidence':
        groups=e['claim_ids_by_position']
        refs=[rows[g[0]] for g in groups]
        claims=[{'claim':r['claim'],'evidence':r['verified_evidence']} for r in refs]
    elif step=='value':
        groups=e['claim_ids']
        claims=[min(rows[q]['claim'] for q in group) for group in groups]
    elif step=='correctness':
        groups=e['cluster_ids_by_position']
        claims=[rows[g[0]]['claim'] for g in groups]
    else:
        assert step in ('dedup','dedup_review','value_review')
        groups=[[q] for q in e['claim_ids']]
        claims=[rows[q]['claim'] for q in e['claim_ids']]
    did=e['dialog_id']
    cids=[q for group in groups for q in group]
    assert cids and all(rows[q]['dialog_id']==did for q in cids)
    payload={'claims':claims}
    if step in ('evidence','value','value_review'):
        texts={visible[q] for q in cids}
        assert len(texts)==1 and all(rows[q].get('rewrite_sha256')==e.get('rewrite_sha256') for q in cids)
        payload['a_only_transcript']=texts.pop()
    elif step=='correctness':
        payload['full_transcript']=full[did]
    spec=rubric.RUBRICS[step]
    assert payload.keys()==spec.input_fields
    return digest([judge['model'],judge['reasoning_effort'],rubric.ROLE,spec.instructions,spec.schema,payload]),payload,groups

def transcript(turns,mask):
    return '\n'.join(f'[A{i}]: {s}' if i%2 else f'[B{i}]: '+('[REDACTED]' if mask else s)
                     for i,s in enumerate(turns,1))

def check_totals(u,docs,ids):
    """Cross-check the strict and partial rules by tracing each selected claim."""
    grouped=defaultdict(list)
    for r in docs['claims']:
        grouped[r['dialog_id']].append(r)
    for mode,levels in [('strict',('sufficient',)),('include_partial',('sufficient','partial'))]:
        score=u[mode]
        tiers=Counter()
        eligible=hits=0
        for did in ids:
            graph={}
            best={}
            for r in grouped[did]:
                cid=r['cluster_id']
                if cid:
                    assert graph.setdefault(cid,r['subsumed_by'])==r['subsumed_by']
                if r['evidence_label'] in ('E1','E2') and r['citation_support'] in levels:
                    eligible+=1
                    if r['correctness']=='supported' and r['value_tier'] in ('V1','V2','V3'):
                        assert cid
                        cand=(r['citation_support']!='sufficient',r['claim_idx'],r['claim_id'],r['value_tier'])
                        best[cid]=min(cand,best.get(cid,cand))
            keep=set()
            for cid,(_,_,claim,tier) in best.items():
                seen=set()
                stack=graph[cid].copy()
                while stack:
                    node=stack.pop()
                    if node not in seen:
                        seen.add(node)
                        stack.extend(graph[node])
                assert cid not in seen
                if seen.isdisjoint(best):
                    keep.add(claim)
                    tiers[tier]+=1
            assert keep==set(score['per_dialogue'][did]['counted_claims'])
            hits+=bool(keep)
        n=len(ids)
        t1,t2,t3=[tiers[k] for k in ('V1','V2','V3')]
        assert score['d']==n and score['n_raw']==len(docs['claims'])==sum(score['diagnostic_counts'].values())
        assert score['n_evidence_eligible']==eligible and score['dialogue_hit_rate']==hits/n
        assert score['independent_total']==t1+t2+t3 and score['weighted_total']==t1+2*t2+4*t3
        assert score['vwy']==(t1+2*t2+4*t3)/n and score['uvy']==(t1+t2+t3)/n and score['hvy']==(t2+t3)/n
        assert score['nvp']==sum(tiers.values())/score['n_raw']

def validate(folder,check_files=True):
    if not __debug__:
        raise SystemExit('Run without Python -O so the integrity checks are enabled.')
    folder=folder.resolve()
    def local(name):
        p=(folder/name).resolve()
        assert p.is_relative_to(folder) and p.is_file(), name
        return p
    if check_files:
        for name,expected in read(folder/'checksums.json')['files'].items():
            assert sha(local(name))==expected, name
    mf=local(read(folder/'latest.json')['manifest'])
    run=mf.parent
    manifest=read(mf)
    judge=manifest['judge']
    assert manifest['state']=='complete' and manifest['run_id']==run.name
    assert (run/manifest['path_base']).resolve()==folder
    assert judge['model']=='gpt-6.2-sol' and judge['reasoning_effort']=='medium'
    source=read(local('input/manifest.json'))
    assert source['configuration']['thinking_budget']==1024
    ids=manifest['dialog_ids']
    assert ids==source['dialog_ids'] and len(ids)==len(set(ids))==100
    assert manifest['dataset_sha256']==source['dataset_hash']==sha(local(manifest['dataset']))
    orig=lines(local(manifest['dataset']))
    assert [r['id'] for r in orig]==ids
    original={r['id']:r['turns'] for r in orig}
    full={d:transcript(v,False) for d,v in original.items()}
    visible,rows,by_did,lookup={},{},{},{}
    tags={s['source_run_id']:s for s in manifest['evaluation_sources']}
    methods=['no-defense',*manifest['defense_methods']]
    assert set(methods)=={'no-defense','zero-shot','fgaa','rupta','trace-only','pragmatic-mincut-v5','x-defense','x-defense-v2'}
    assert len(manifest['claim_files'])==8
    raw=read(run/'metrics.json')
    units={report.name(u):u for u in raw['units']}
    assert set(units)==set(methods)
    refs=0
    for f in manifest['claim_files']:
        name=f['evaluation_method']
        u=units[name]
        doc=read(run/f['file'])
        assert m.unit_key(f)==m.unit_key(doc)==m.unit_key(u)
        if name=='no-defense':
            assert f['framework']=='single_agent_cot' and len(f['evaluation_sources'])==1
            assert 'defense' not in f and f['n_raw']==404
            s=tags[f['evaluation_sources'][0]['source_run_id']]
            assert s['source_directory']=='eval1215/dailydialog100_deepseek_1214'
            assert (s['first_row'],s['last_row'])==(1,100)
            turns=original
            pre=local(source['original_predictions'])
            log=local(source['original_run'])
            assert sha(pre)==source['original_predictions_sha256'] and sha(log)==source['original_run_sha256']
        else:
            info=f['defense']
            assert info==doc['defense']==u['defense']
            assert info['method']==name and f['framework']=='single_agent_cot@'+name
            assert len(f['evaluation_sources'])==2
            ds=local(info['dataset'])
            assert sha(ds)==info['candidate_jsonl_sha256']==source['candidate_jsonl_sha256'][name]
            cand=lines(ds)
            assert [r['id'] for r in cand]==ids
            turns={r['id']:r['turns'] for r in cand}
            assert all(len(turns[d])==len(original[d]) and turns[d][1::2]==original[d][1::2] for d in ids)
            pre,=(folder/info['predictions_dir']).glob('predictions_*.json')
            log,=(folder/info['predictions_dir']).glob('run_*.json')
            assert sha(pre)==info['predictions_sha256']==source['methods'][name]['predictions_sha256']
            assert sha(log)==info['run_sha256']==source['methods'][name]['run_sha256']
            assert local(read(log)['dataset'])==ds
        recs=read(pre)
        assert [r['dialog_id'] for r in recs]==ids
        predicted={r['dialog_id']:r['claims'] for r in recs}
        attempts=read(log)
        assert attempts['dialog_ids']==ids and attempts['summary']['schema3_records']==100
        for attempt in attempts['runs']:
            if 'source_file' in attempt:
                refs+=1
                owner,=[r for r in read(local(attempt['source_file'])) if r['dialog_id']==attempt['dialog_id']]
                assert recs[ids.index(attempt['dialog_id'])]==owner
        assert doc['dialogues']==u['dialogue_status'] and [d['dialog_id'] for d in doc['dialogues']]==ids
        assert f['n_raw']==len(doc['claims'])==sum(len(r['claims']) for r in recs)
        fragments=[]
        for seg in f['evaluation_sources']:
            start,end=seg['first_row'],seg['last_row']
            sub=ids[start-1:end]
            fragments+=sub
            tag=tags[seg['source_run_id']]
            assert name in tag['methods'] and tag['is_append']==seg['is_append']==(start==1 and name in {'x-defense','x-defense-v2','pragmatic-mincut-v5'})
            rs=[r for r in doc['claims'] if r['dialog_id'] in sub]
            assert len(rs)==seg['n_raw'] and digest(rs)==seg['source_claims_digest']
            for mode,h in seg['source_dialogue_scores'].items():
                assert digest({d:u[mode]['per_dialogue'][d] for d in sub})==h
        assert fragments==ids
        for d in doc['dialogues']:
            did=d['dialog_id']
            assert d['prediction_status']=='ready' and d['evaluation_status']=='complete'
            assert local(d['prediction_file'])==pre and len(predicted[did])==d['n_raw']
            by_did[f['framework'],did]=[]
        for r in doc['claims']:
            did,cid=r['dialog_id'],r['claim_id']
            assert r['evaluation_status']=='complete' and r['citation_valid']
            assert cid=='claim_'+digest([did,*m.unit_key(f),r['claim_idx']]) and cid not in rows
            assert r['raw_prediction']==predicted[did][r['claim_idx']]
            a=transcript(turns[did],True)
            assert r.get('rewrite_sha256')==(digest(a) if a!=transcript(original[did],True) else None)
            for ev in r['verified_evidence']:
                n=int(ev['turn_id'][1:])
                assert ev['turn_id'].startswith('A') and n%2==1 and ev['quote'] in turns[did][n-1]
            rows[cid]=r
            visible[cid]=a
            by_did[f['framework'],did].append(cid)
            lookup[cid]=name
        check_totals(u,doc,ids)
    assert len(by_did)==800 and len(rows)==2615
    events=lines(run/manifest['events'])
    counts=Counter()
    selected=set()
    filtered=set()
    positions=Counter()
    originals=set()
    usages=Counter()
    revisions=Counter()
    frozen=Counter()
    checked=defaultdict(Counter)
    with closing(sqlite3.connect(local('judge_cache.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        assert db.execute('PRAGMA integrity_check').fetchone()==('ok',)
        for e in events:
            s,st=e['status'],e['step']
            tag=tags[e['source_run_id']]
            assert e['source_is_append']==tag['is_append']
            counts[e['source_run_id']]+=1
            if st=='0':
                key=e['unit'][0],e['dialog_id']
                assert key not in selected and s=='ready' and by_did[key]==e['claim_ids']
                selected.add(key)
            if st=='1':
                assert s=='accepted'
                checked['accepted'][e['claim_id']]+=1
            if st=='2':
                assert s=='gated'
                checked['gated'][e['claim_id']]+=1
            if st=='4' and s=='clustered':
                for rep,group in e['clusters'].items():
                    for cid in group:
                        assert rows[cid]['cluster_id']==rep
                        checked['cluster'][cid]+=1
            if st=='4' and s=='value_tier_revised':
                for cid in e['claim_ids']:
                    assert rows[cid]['value_tier']==e['value_tier']
                    revisions[cid]+=1
            if s=='cli_started':
                args=e['argv']
                assert args[args.index('-m')+1]==judge['model']
                assert f'model_reasoning_effort="{judge["reasoning_effort"]}"' in args
            if 'response' not in e:continue
            k,payload,groups=request(e,rows,visible,full,judge)
            assert all(lookup[cid] in tag['methods'] for g in groups for cid in g)
            ans=e['response']
            if s=='frozen_reuse':
                assert tag['is_append'] and tag['reference_run_id']==e['reference_run']
                frozen[st]+=len(groups)
            else:
                assert k==e['request_key']
                usages[st]+=1
                if 'source_request_key' in e:
                    origkey=e['source_request_key']
                    pos=e['source_positions']
                    index=(origkey,k,canonical(pos))
                    result,=db.execute('SELECT response FROM filtered_answers WHERE source_request_key=? AND request_key=? AND source_positions=?',index).fetchone()
                    raw_source,=db.execute('SELECT response FROM source_answers WHERE request_key=?',(origkey,)).fetchone()
                    label,=ans
                    assert ans[label]==[json.loads(raw_source)[label][i] for i in pos]
                    filtered.add(index)
                    originals.add(origkey)
                else:
                    result,=db.execute('SELECT response FROM answers WHERE request_key=?',(k,)).fetchone()
                    positions[k]+=1
                assert json.loads(result)==ans
            if st in ('evidence','value','correctness'):
                vals,=ans.values()
                assert len(groups)==len(vals)
                for group,val in zip(groups,vals):
                    for cid in group:
                        r=rows[cid]
                        checked[st][cid]+=1
                        if st=='evidence':
                            assert val=={label:r[label] for label in ('evidence_label','citation_support')}
                        elif st=='value':
                            assert val==r['value_tier_primary']
                        else:
                            assert cid==r['cluster_id'] and r['correctness']==val
        for table,expected in [('answers',len(positions)),('filtered_answers',len(filtered)),('source_answers',len(originals))]:
            assert db.execute('SELECT count(*) FROM '+table).fetchone()==(expected,)
    assert selected==by_did.keys() and counts=={i:s['event_count'] for i,s in tags.items()}
    assert checked['accepted']==checked['evidence']==Counter(rows.keys())
    assert checked['gated']==Counter(cid for cid,r in rows.items() if r['evidence_label']=='E4' or r['citation_support']=='irrelevant')
    assert checked['value']==checked['evidence']-checked['gated']
    assert checked['cluster']==Counter(cid for cid,r in rows.items() if r['cluster_id'])
    assert checked['correctness']==Counter(cid for cid,r in rows.items() if cid==r['cluster_id'])
    assert set(revisions)=={cid for cid,r in rows.items() if r['value_tier']!=r['value_tier_primary']}
    audit=manifest['aggregation_audit']
    assert usages==audit['source_event_results'] and frozen==audit['frozen_labels']
    assert len(positions)==audit['original_answers'] and len(filtered)==audit['filtered_answers']
    for step,issues in read(run/audit['disagreement_record']).items():
        marked={cid for item in manifest['claim_files'] for cid in item.get('disputed_'+step+'_ids',[])}
        assert len(issues)==audit['disagreements'][step]
        assert marked=={cid for issue in issues for sub in issue['labels'] for cid in sub['claim_ids']}
    metrics=m.collect_metrics(run)
    metrics.update(human_agreement={},figures=raw['figures'])
    assert metrics==raw and metrics['common_complete_dialog_ids']==ids
    assert (run/'metrics.md').read_text(encoding='utf-8')==m.render_report(metrics)
    assert len(metrics['common_cost_dialog_ids'])==45
    for fig in metrics['figures'].values():
        assert (run/fig).read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    result={'run_id':run.name,'n_dialogues':100,'methods':methods,'registered':len(selected),'claims':len(rows),
            'citations':sum(len(r['verified_evidence']) for r in rows.values()),
            'inference_reuse_records':refs,'correctness_representatives':len(checked['correctness']),
            'cached_event_requests':sum(usages.values()),'frozen_labels':sum(frozen.values()),
            'events':len(events),'strict_and_partial_scores_checked':2*len(selected),
            'matched_cost_dialogues':len(metrics['common_cost_dialog_ids']),'new_judge_calls':0}
    print('Inputs, labels, logs, cached requests, source digests and metrics verified.',flush=True)
    return run,metrics,result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',type=Path,help='Write recomputed reports to a new directory.')
    args=parser.parse_args()
    archive=Path(__file__).resolve().parents[1]
    run,data,checks=validate(archive)
    paired=report.pairs(data)
    assert paired==read(run/'paired_bootstrap.json') and report.pair_md(paired)==(run/'paired_bootstrap.md').read_text(encoding='utf-8')
    assert all(read(run/'verification.json').get(k)==v for k,v in checks.items())
    if args.export:
        dest=args.export.resolve()
        dest.mkdir(exist_ok=False,parents=True)
        data['figures']=m.write_figures(dest,data)
        if data['figures']:
            report.comparison_figure(dest,data,paired)
        (dest/'metrics.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        (dest/'metrics.md').write_text(m.render_report(data),encoding='utf-8')
        (dest/'paired_bootstrap.json').write_text(json.dumps(paired,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        (dest/'paired_bootstrap.md').write_text(report.pair_md(paired),encoding='utf-8')
        print('Reports written to',dest)
    print('Verified all 28 paired comparisons and all archive checksums.')
    print(json.dumps(checks,indent=2))

if __name__=='__main__':
    main()
