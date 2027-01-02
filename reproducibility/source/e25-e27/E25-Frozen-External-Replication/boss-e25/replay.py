"""External replication of frozen E24 and genuine PR formal-review age diagnostic."""
import collections,datetime as dt,hashlib,json,csv,pathlib,math,itertools
import numpy as np
from e24_policy import replay, aggregate, plan, brute
R=pathlib.Path(__file__).parent
REPOS=["golang/go","microsoft/vscode","facebook/react","vuejs/core","django/django","fastapi/fastapi","huggingface/transformers","pytorch/pytorch","ansible/ansible","prometheus/prometheus","neovim/neovim","apache/airflow","elastic/elasticsearch","denoland/deno","swiftlang/swift","flutter/flutter","home-assistant/core","godotengine/godot"]
COPY_HASH="b356811dcdc406a3139b377ef45f3ce4120e51e49d6b88ea6b9d2ff509cace3b"
POLICY_HASH=hashlib.sha256((R/'e24_policy.py').read_bytes()).hexdigest()
KVAL=(1,2,3)
def timestamp(x):
    if not x:return None
    try:return dt.datetime.fromisoformat(x.replace("Z","+00:00"))
    except (ValueError,TypeError):return None
def load():
    out=[];coverage=[]
    for repo in REPOS:
        f=R/(repo.replace('/','__')+'.json')
        if not f.exists():
            coverage.append(dict(repo=repo,planned=40,returned=0,search_status='unavailable',review_retrieval_errors=0,missing_invalid_timing=0,observed_reviews=0));continue
        q=json.loads(f.read_text());n=len(q)
        assert 0<n<=40 and len(set(t['number'] for t in q))==n
        q=sorted(q,key=lambda x:(timestamp(x['created_at']),x['number']))
        prev=[];counts=collections.Counter()
        for r in q:
            assert r['repo']==repo and all(set(v)<={'id','state','submitted_at','reviewer_token'} for v in r['reviews'])
            created=timestamp(r['created_at']);assert created is not None and created.year==2025 and created.month==3
            nprev=sum(dt.timedelta(0)<=created-t<=dt.timedelta(hours=24) for t in prev);prev.append(created)
            tight=nprev>=2;deadline=72 if tight else 168;weight=12 if tight else 3
            label='RETRIEVAL_ERROR';hours=None;rid=None
            if r['status']=='ok':
                dec=[v for v in r['reviews'] if v['state'] in ('APPROVED','CHANGES_REQUESTED')]
                if not dec:label='NO_DECISIVE'
                elif any(timestamp(v.get('submitted_at')) is None or timestamp(v['submitted_at'])<created for v in dec):label='INVALID_OR_MISSING_TIMING'
                else:
                    first=min(dec,key=lambda x:(timestamp(x['submitted_at']),x['state']!='CHANGES_REQUESTED',str(x['id'])))
                    label=first['state'];hours=(timestamp(first['submitted_at'])-created).total_seconds()/3600;rid=first['id']
            valid=label not in ('RETRIEVAL_ERROR','INVALID_OR_MISSING_TIMING')
            ap=label=='APPROVED';timely=bool(ap and hours<=deadline)
            counts[label]+=1;counts['observed_reviews']+=len(r['reviews'])
            out.append(dict(repo=repo,number=r['number'],url=r['url'],created_at=r['created_at'],prior_24h=nprev,tight=int(tight),proxy_deadline_h=deadline,proxy_miss_weight=weight,first_decisive=label,latency_hours=hours,first_review_id=rid,approval=int(ap),timely_approval=int(timely),valid=int(valid),formal_reviews=len(r['reviews'])))
        coverage.append(dict(repo=repo,planned=40,returned=n,search_status='ok',review_retrieval_errors=counts['RETRIEVAL_ERROR'],missing_invalid_timing=counts['INVALID_OR_MISSING_TIMING'],observed_reviews=counts['observed_reviews']))
    return out,coverage
def write(name,rows):
    if not rows:return
    with open(R/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def diagnostic(rs):
    ret=[]
    for repo,r in [('all',rs)]+[(repo,g) for repo,g in ((k,[x for x in rs if x['repo']==k]) for k in REPOS) if g]:
        for klass in ('all','tight','loose'):
            q=r if klass=='all' else [x for x in r if x['tight']==(klass=='tight')]
            labels=collections.Counter(x['first_decisive'] for x in q)
            age=[x['latency_hours'] for x in q if x['latency_hours'] is not None]
            apage=[x['latency_hours'] for x in q if x['first_decisive']=='APPROVED']
            pct=lambda a,p:float(np.percentile(a,p)) if a else None
            ret.append(dict(repo=repo,pressure=klass,n=len(q),retrieval_errors=labels['RETRIEVAL_ERROR'],invalid_timing=labels['INVALID_OR_MISSING_TIMING'],first_approved=labels['APPROVED'],first_changes_requested=labels['CHANGES_REQUESTED'],no_decisive=labels['NO_DECISIVE'],timely_approval=sum(x['timely_approval'] for x in q),median_decisive_age_hours=pct(age,50),p90_decisive_age_hours=pct(age,90),median_approval_age_hours=pct(apage,50),p90_approval_age_hours=pct(apage,90)))
    return ret
# Student t 0.975 critical values at family sample df; freeze known numeric table (sufficient <=18).
T975={1:12.706204736,2:4.30265273,3:3.18244631,4:2.77644511,5:2.57058184,6:2.44691185,7:2.36462425,8:2.30600414,9:2.26215716,10:2.22813885,11:2.20098516,12:2.17881283,13:2.16036866,14:2.14478669,15:2.13144955,16:2.11990530,17:2.10981558}
def contrast(pp,bb,K,arm):
    assert pp.keys()==bb.keys()
    D={k:bb[k]-pp[k] for k in pp}
    family={repo:float(np.mean([v for (r,b),v in D.items() if r==repo])) for repo in sorted(set(r for r,b in D))}
    x=np.array(list(family.values()));n=len(x);s=float(x.std(ddof=1));se=s/math.sqrt(n);hw=T975[n-1]*se
    rng=np.random.default_rng(25023)
    ci=np.quantile(x[rng.integers(0,n,(10000,n))].mean(axis=1),[.025,.975])
    d=np.array(list(D.values()));iid_ci=np.quantile(d[rng.integers(0,len(d),(10000,len(d)))].mean(axis=1),[.025,.975])
    return dict(K=K,comparison=arm+'_minus_planner',family_n=n,blocks=len(d),advantage_family_mean=float(x.mean()),family_sd=s,family_t_ci_low=float(x.mean()-hw),family_t_ci_high=float(x.mean()+hw),family_t_halfwidth=hw,family_boot_ci_low=float(ci[0]),family_boot_ci_high=float(ci[1]),family_wins=int((x>1e-12).sum()),family_ties=int((abs(x)<=1e-12).sum()),family_losses=int((x<-1e-12).sum()),block_mean=float(d.mean()),naive_block_boot_low=float(iid_ci[0]),naive_block_boot_high=float(iid_ci[1])), [dict(K=K,comparison=arm+'_minus_planner',repo=r,mean_advantage=v,blocks=sum(rr==r for rr,b in D)) for r,v in family.items()]
def main():
    # Freeze identity, model and all mode/route choices before reading any E25 outcomes.
    assert hashlib.sha256((R/'frozen_E24.json').read_bytes()).hexdigest()==COPY_HASH
    f=json.loads((R/'frozen_E24.json').read_text())
    p=np.array(f['arrival_pressure_probability']);gain=np.array(f['expected_gain_per_query']);tuned={int(k):tuple(v) for k,v in f['tuned_simple'].items()}
    assert all(tuned[k]==('wait',0) for k in KVAL)
    tests=[]
    for n in (1,2,3):
        for k in KVAL:
            a=plan(p,gain,n,k)[n,k];b=brute(p,gain,n,k);assert abs(a-b)<1e-12;tests.append(dict(n=n,K=k,dp=float(a),brute=float(b)))
    rs,cv=load();write('public_labels.csv',rs);write('coverage.csv',cv);write('diagnostic.csv',diagnostic(rs))
    traced=[];allbl=[];results=[];contrasts=[];family=[]
    for k in KVAL:
        for arm in ('planner','greedy','simple'):
            tr,bl=replay(rs,p,gain,k,arm,tuned[k] if arm=='simple' else None);traced+=tr;allbl+=bl
            for repo in ['all']+[r for r in REPOS if any(t['repo']==r for t in tr)]:
                x=tr if repo=='all' else [t for t in tr if t['repo']==repo]
                results.append(dict(K=k,policy=arm,repo=repo,**aggregate(x)))
        pp={(t['repo'],t['block']):t['loss'] for t in allbl if t['K']==k and t['policy']=='planner'}
        for arm in ('simple','greedy'):
            bb={(t['repo'],t['block']):t['loss'] for t in allbl if t['K']==k and t['policy']==arm}
            rr,rrf=contrast(pp,bb,k,arm);contrasts.append(rr);family.extend(rrf)
    write('eval_traces.csv',traced);write('eval_blocks.csv',allbl);write('eval_results.csv',results);write('contrasts.csv',contrasts);write('family_contrasts.csv',family)
    # Report actual completed blocks, not nominal target.
    summary=dict(protocol_target=dict(planned_families=18,planned_prs=720,planned_blocks=90,iid_required_blocks=54,pilot_block_sd=11.1758668568,cluster_assumption_icc=.1,projected_halfwidth_18x5=2.10981558*11.1758668568/math.sqrt(90/1.4)),frozen_E24_sha256=COPY_HASH,unchanged_E24_policy_source_sha256=POLICY_HASH,available_families=sum(x['returned']>0 for x in cv),sampled_prs=len(rs),valid_prs=sum(x['valid'] for x in rs),observed_formal_reviews=sum(x['observed_reviews'] for x in cv),decisions=len(traced),block_rows=len(allbl),tiny_exact_checks=tests,primary=next(x for x in contrasts if x['K']==2 and x['comparison']=='simple_minus_planner'))
    (R/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
