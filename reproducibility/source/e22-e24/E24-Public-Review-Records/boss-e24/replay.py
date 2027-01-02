"""E24 independently grounded historical formal-review timing diagnostic."""
import collections,datetime as dt,functools,itertools,json,csv,pathlib,hashlib
import numpy as np
R=pathlib.Path(__file__).parent
DEV=[('numpy','numpy/numpy'),('pandas','pandas-dev/pandas')]
EVAL=[('sklearn','scikit-learn/scikit-learn'),('cpython','python/cpython')]
KVAL=[1,2,3];BLOCK=8;COST=.35
def timestamp(x):
    if not x:return None
    try:return dt.datetime.fromisoformat(x.replace('Z','+00:00'))
    except (ValueError,TypeError):return None
def load(spec):
    out=[];diagnostics=[]
    for key,repo in spec:
        raw=json.loads((R/(key+'.json')).read_text())
        assert len(raw)==40 and len(set(t['number'] for t in raw))==40 and all(t['repo']==repo for t in raw)
        assert all(set(t)<=set(['number','created_at','url','repo','status','reviews']) for t in raw)
        raw=sorted(raw,key=lambda x:(timestamp(x['created_at']),x['number']))
        seen=[]
        for t in raw:
            created=timestamp(t['created_at']);assert created is not None
            if key in ('numpy','pandas'): assert created.year==2025 and created.month==1
            else:assert created.year==2025 and created.month==2
            num_prev=sum(dt.timedelta(0)<=created-old<=dt.timedelta(hours=24) for old in seen)
            seen.append(created);tight=num_prev>=2;deadline=72 if tight else 168;weight=12 if tight else 3
            label='RETRIEVAL_ERROR';hours=None;rid=None
            if t['status']=='ok':
                decisive=[q for q in t['reviews'] if q['state'] in ('APPROVED','CHANGES_REQUESTED')]
                if not decisive:
                    label='NO_DECISIVE'
                elif any(timestamp(q.get('submitted_at')) is None or timestamp(q.get('submitted_at'))<created for q in decisive):
                    label='INVALID_OR_MISSING_TIMING'
                else:
                    first=min(decisive,key=lambda q:(timestamp(q['submitted_at']),q['state']!='CHANGES_REQUESTED',q['id']))
                    label=first['state'];hours=(timestamp(first['submitted_at'])-created).total_seconds()/3600;rid=first['id']
            approval=label=='APPROVED';timely=approval and hours is not None and hours<=deadline
            out.append(dict(repo=repo,number=t['number'],url=t['url'],created_at=t['created_at'],prior_24h=num_prev,tight=int(tight),proxy_deadline_h=deadline,proxy_miss_weight=weight,first_decisive=label,latency_hours=hours,first_review_id=rid,approval=int(approval),timely_approval=int(timely),valid=int(label not in ('RETRIEVAL_ERROR','INVALID_OR_MISSING_TIMING')),formal_reviews=len(t['reviews'])))
    return out
def blocks(rows):
    out=[]
    for repo,group in itertools.groupby(rows,key=lambda r:r['repo']):
        rs=list(group)
        for k in range(0,len(rs),BLOCK):
            # Preserve original order/block membership; invalid records are excluded, not repaired or replaced.
            raw=rs[k:k+BLOCK];filtered=[r for r in raw if r['valid']]
            if filtered:out.append((repo,k//BLOCK,filtered))
    return out
def fit(rows):
    arr=np.array([r['tight'] for r in rows if r['valid']])
    assert len(arr)>0
    p=np.bincount(arr,minlength=2)/len(arr)
    rates=[]
    for a in range(2):
        group=[r for r in rows if r['valid'] and r['tight']==a]
        rates.append((sum(r['timely_approval'] for r in group)+.5)/(len(group)+1))
    gains=np.array(rates)*np.array([3,12])-COST
    return p,gains,rates
def plan(p,gains,n,K):
    V=np.zeros((n+1,K+1))
    for i in range(1,n+1):
        for k in range(1,K+1):
            V[i,k]=p@np.maximum(V[i-1,k],gains+V[i-1,k-1])
    return V
def brute(p,g,n,K):
    # Explicit enumerate full decision tree of independent class arrivals for tiny n.
    if n==0 or K<=0:return 0
    return sum(p[a]*max(brute(p,g,n-1,K),g[a]+brute(p,g,n-1,K-1)) for a in range(2))
def configs():
    return [('all',0),('all',1),('tight',0),('tight',1),('loose',0),('loose',1),('wait',0),('never',0)]
def simple(conf,pressure,k,n):
    mode,reserve=conf
    if k<=0 or mode=='never':return False
    if k>=n:return True
    if mode=='all':return k>reserve
    if mode=='wait':return n<=2
    preferred=(pressure==1) if mode=='tight' else (pressure==0)
    return preferred or (reserve==1 and k>reserve)
def replay(rows,p,gain,K,kind,conf=None):
    traces=[];brows=[]
    for repo,bi,b in blocks(rows):
        n=len(b);V=plan(p,gain,n,K);k=K
        for i,r in enumerate(b):
            rem=n-i;x=r['tight'];before=k
            # No future rows, labels, review timestamps or outcomes used for choice.
            if kind=='planner':query=k>0 and gain[x]+V[rem-1,k-1]>V[rem-1,k]+1e-12
            elif kind=='greedy':query=k>0 and gain[x]>0
            else:query=simple(conf,x,k,rem)
            if query:k-=1
            done=bool(query and r['timely_approval'])
            status=r['first_decisive'] if query else 'NOT_QUERIED'
            # No actual merge or software action; modeled receipt allocation only.
            cost=r['proxy_miss_weight']*(r['approval'] and not done)+COST*query
            traces.append(dict(repo=repo,block=bi,number=r['number'],position=i,K=K,policy=kind,query=int(query),observed_receipt=status,completed_proxy=int(done),budget_before=before,budget_after=k,loss=cost,tight=x,approval=r['approval'],timely_approval=r['timely_approval']))
        assert K-k==sum(t['query'] for t in traces[-n:])<=K
        brows.append(dict(repo=repo,block=bi,K=K,policy=kind,loss=sum(t['loss'] for t in traces[-n:]),n=n,queries=K-k,timely_proxy=sum(t['completed_proxy'] for t in traces[-n:])))
    return traces,brows
def aggregate(traces):
    s=lambda pred:sum(pred(t) for t in traces)
    return dict(n=len(traces),loss=round(s(lambda t:t['loss']),8),loss_per_task=s(lambda t:t['loss'])/len(traces),queries=s(lambda t:t['query']),approval_targets=s(lambda t:t['approval']),completed_proxy=s(lambda t:t['completed_proxy']),tight_completed=s(lambda t:t['tight']*t['completed_proxy']),loose_completed=s(lambda t:(1-t['tight'])*t['completed_proxy']),tight_approval_n=s(lambda t:t['tight']*t['approval']),loose_approval_n=s(lambda t:(1-t['tight'])*t['approval']))
def write(name,rows):
    with open(R/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def diagnostic(rows):
    result=[]
    for repo,rr in itertools.groupby(rows,key=lambda r:r['repo']):
        all_rs=list(rr)
        for q in ('all','tight','loose'):
            rs=all_rs if q=='all' else [r for r in all_rs if r['tight']==(q=='tight')]
            n=len(rs);states=collections.Counter(r['first_decisive'] for r in rs)
            ages=np.array([r['latency_hours'] for r in rs if r['latency_hours'] is not None])
            approvals=np.array([r['latency_hours'] for r in rs if r['first_decisive']=='APPROVED'])
            def pct(x,perc):return float(np.percentile(x,perc)) if len(x) else None
            result.append(dict(repo=repo,pressure=q,n=n,retrieval_errors=states['RETRIEVAL_ERROR'],missing_invalid_timing=states['INVALID_OR_MISSING_TIMING'],no_decisive=states['NO_DECISIVE'],approved=states['APPROVED'],changes_requested=states['CHANGES_REQUESTED'],timely_approval=sum(r['timely_approval'] for r in rs),median_decisive_h=pct(ages,50),p90_decisive_h=pct(ages,90),median_approval_h=pct(approvals,50),p90_approval_h=pct(approvals,90)))
    return result
def main():
    dev=load(DEV)
    p,g,rates=fit(dev)
    tests=[]
    for n in (1,2,3):
        for k in KVAL:
            a=plan(p,g,n,k)[n,k];b=brute(p,g,n,k);assert abs(a-b)<1e-12;tests.append(dict(n=n,K=k,dp=float(a),brute=float(b)))
    tuned={};scores=[]
    for K in KVAL:
        ss=[]
        for conf in configs():
            tr,bl=replay(dev,p,g,K,'simple',conf)
            ss.append((aggregate(tr)['loss'],conf));scores.append(dict(K=K,mode=conf[0],reserve=conf[1],**aggregate(tr)))
        chosen=min(ss,key=lambda x:(x[0],x[1]))[1]
        tuned[K]=chosen
    write('development.csv',scores)
    freeze=dict(arrival_pressure_probability=p.tolist(),timely_approval_laplace_rate=rates,expected_gain_per_query=g.tolist(),tuned_simple={str(k):v for k,v in tuned.items()},tiny_exact_checks=tests)
    (R/'frozen.json').write_text(json.dumps(freeze,indent=2))
    # Final evaluation opened only after model and baseline freeze.
    ev=load(EVAL)
    write('public_labels.csv',dev+ev);write('diagnostic.csv',diagnostic(dev+ev))
    alltr=[];allbl=[];aggrows=[];contrastrows=[]
    for K in KVAL:
        for kind in ('planner','greedy','simple'):
            tr,bl=replay(ev,p,g,K,kind,tuned[K] if kind=='simple' else None)
            alltr+=tr;allbl+=bl
            for repo in ('all',*[q[1] for q in EVAL]):
                x=tr if repo=='all' else [t for t in tr if t['repo']==repo]
                aggrows.append(dict(K=K,policy=kind,repo=repo,**aggregate(x)))
        pp={(t['repo'],t['block']):t['loss'] for t in allbl if t['K']==K and t['policy']=='planner'}
        for kind in ('simple','greedy'):
            gg={(t['repo'],t['block']):t['loss'] for t in allbl if t['K']==K and t['policy']==kind}
            assert pp.keys()==gg.keys()
            diff=np.array([gg[key]-pp[key] for key in sorted(pp)])
            b=np.random.default_rng(29052).integers(0,len(diff),(5000,len(diff)))
            lo,hi=np.quantile(diff[b].mean(1),[.025,.975])
            contrastrows.append(dict(K=K,comparison=kind+'_minus_planner',blocks=len(diff),advantage_per_block=diff.mean(),ci_low=lo,ci_high=hi,block_wins=int((diff>1e-12).sum()),block_ties=int((abs(diff)<=1e-12).sum()),block_losses=int((diff<-1e-12).sum())))
    write('eval_traces.csv',alltr);write('eval_blocks.csv',allbl);write('eval_results.csv',aggrows);write('contrasts.csv',contrastrows)
    print(json.dumps(freeze,indent=2))
    print('final rows',len(ev),'blocks',len(blocks(ev)),'decisions',len(alltr))
if __name__=='__main__':main()
