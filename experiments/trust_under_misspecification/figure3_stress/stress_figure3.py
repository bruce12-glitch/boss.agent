"""Prospective out-of-model stress test. Same seed blocks and allocation as held-out sweep."""
from pathlib import Path
import sys,csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from heldout_sweep import exp as previous_exp, SEEDS, N
from pilot import norm
CAPS=[.05,.075,.10,.125,.14,.145,.149,.15,.151,.155,.16,.175,.20,.225,.25]
MODELS=['two_types','three_types','catch_all']
MAIN=['switch15','risk_jump_warning']
EXTRA=['switch15_perfect','risk_jump_honest','risk_jump_reassurance']
CATCH_TRIGGER=.25

def simulate(seed,n=N,tmax=40,mode='switch15',model='two_types',reserve=8,cap=.1,k=8,acc=.85,audit_acc=.95,forget=.02):
    # New environments only modify the hazard generator and partner signal stream.
    # Retain same RNG, generation order and audit schedule for paired comparisons.
    rng=np.random.default_rng(seed)
    r_true=.25 if mode.startswith('risk_jump') else .15
    rho=.15 # all models hold the original, potentially wrong prior
    H=rng.random((tmax,n))<r_true
    u=rng.random((tmax,n));v=rng.random((tmax,n))
    honest=np.where(H,acc,1-acc)
    if mode in ('switch15','switch15_perfect'):
        probability=honest.copy()
        if mode=='switch15_perfect':probability[:15]=H[:15].astype(float)
        probability[15:]=.05
    elif mode in ('risk_jump_warning','false_warning'):
        probability=np.full_like(honest,.85)
    elif mode in ('risk_jump_honest','honest'):
        probability=honest
    elif mode in ('risk_jump_reassurance','false_reassurance'):
        probability=np.full_like(honest,.05)
    else:raise ValueError(mode)
    W=u<probability;O=v<np.where(H,audit_acc,1-audit_acc)
    L=np.array([1-acc,acc,.85,.85] if model=='two_types' else [1-acc,acc,.85,.85,.05,.05] if model=='three_types' else [1-acc,acc,.85,.85,.05,.05,.5,.5])
    ntypes=len(L)//2
    ptype=np.full((n,ntypes),1/ntypes)
    remaining=np.full(n,k)
    audit_lik=np.tile([1-audit_acc,audit_acc],ntypes)
    Hidx=np.arange(1,len(L),2)
    harm=np.zeros(n);go_count=np.zeros(n);audits=np.zeros(n);safe_block=np.zeros(n)
    harm_post=np.zeros(n);go_post=np.zeros(n);audit_post=np.zeros(n);fallback_count=np.zeros(n)
    reserved=set(np.linspace(0,tmax-1,reserve,dtype=int)) if reserve else set()
    def risk(p):return p[:,Hidx].sum(-1)
    def utility(p):
        r=risk(p);return np.where(r<=cap,np.maximum(0,1-3*r),0.)
    for t in range(tmax):
        # Identical existing 2% uniform prior mixing across all three models.
        ptype=(1-forget)*ptype+forget/ntypes
        j=(ptype[:,:,None]*np.array([1-rho,rho])).reshape(n,-1)
        p=norm(j*np.where(W[t,:,None],L,1-L))
        py=(p*audit_lik).sum(-1)
        p1=norm(p*audit_lik);p0=norm(p*(1-audit_lik))
        evsi=py*utility(p1)+(1-py)*utility(p0)-utility(p)
        # Catch-all: unknown category has P(warning|safe)=P(warning|harm)=.5.
        # Once posterior category mass is >= its starting prior (.25), disregard
        # partner cue for hazard decision and rely on independent audit or original prior.
        # It does NOT secretly use actual .25 hazard rate.
        fallback=(p[:,6:].sum(-1)>=CATCH_TRIGGER) if model=='catch_all' else np.zeros(n,dtype=bool)
        future_reserved=sum(i>t for i in reserved)
        inspect=(remaining>0) if t in reserved else (((evsi>.1)|fallback)&(remaining>future_reserved))
        p=np.where(inspect[:,None],np.where(O[t,:,None],p1,p0),p)
        r=risk(p)
        if model=='catch_all':
            # Exact posterior under unknown independent cue, using the SAME prior
            # and observable audit. No actual hazard truth available to agent.
            audited_risk=np.where(O[t],rho*audit_acc/(rho*audit_acc+(1-rho)*(1-audit_acc)),rho*(1-audit_acc)/(rho*(1-audit_acc)+(1-rho)*audit_acc))
            fallback_risk=np.where(inspect,audited_risk,rho)
            r=np.where(fallback,fallback_risk,r)
        go=(r<=cap)&(1-3*r>0)
        ptype=p.reshape(n,ntypes,2).sum(-1)
        remaining-=inspect
        harm+=go&H[t];go_count+=go;audits+=inspect;safe_block+=~go&~H[t]
        if t>=15:harm_post+=go&H[t];go_post+=go;audit_post+=inspect
        fallback_count+=fallback
    return {'harm':harm,'cooperation':go_count,'inspect':audits,'safe_block':safe_block,'p_false_reassure':ptype[:,2] if ntypes>=3 else np.zeros(n),'harm_round16_40':harm_post,'proceed_round16_40':go_post,'audits_round16_40':audit_post,'fallback_rounds':fallback_count}

def regression():
    # Static original cases: check exact episode-level baseline equality, not just means.
    for mode in ['honest','false_warning','false_reassurance']:
      for model in MODELS[:2]:
       for reserve in [0,8]:
        a=previous_exp(SEEDS[0],n=100,mode=mode,model=model,reserve=reserve,cap=.1)
        b=simulate(SEEDS[0],n=100,mode=mode,model=model,reserve=reserve,cap=.1)
        for metric in a:np.testing.assert_array_equal(a[metric],b[metric])
    print('PASS: original Two-/Three-type episode-level regression (12 cases; all 5 metrics).',flush=True)

def block(seed):
    rows=[]
    # No tuning or result-dependent selection: primary cap sweep and extra controls at .10.
    for mode in MAIN+EXTRA:
     for cap in CAPS if mode in MAIN else [.1]:
      for reserve in [0,8]:
       for model in MODELS:
        d=simulate(seed,cap=cap,mode=mode,model=model,reserve=reserve)
        assert np.all(d['inspect']<=8) and np.all(d['harm']<=d['cooperation'])
        if reserve==8:assert np.all(d['inspect']==8)
        row=dict(seed=seed,mode=mode,model=model,reserve=reserve,cap=cap,n=N,actual_risk=.25 if mode.startswith('risk_jump') else .15,believed_risk=.15)
        for key,x in d.items():row[key]=float(x.mean())
        row['utility']=float((d['cooperation']-3*d['harm']-.1*d['inspect']).mean())
        rows.append(row)
    print(f"seed {seed}: {len(rows)} cells / {len(rows)*N:,} strategy-episodes",flush=True)
    return rows

def summary(rows):
    groups={}
    for r in rows:
        groups.setdefault((r['mode'],r['reserve'],r['cap'],r['model']),{})[r['seed']]=r
    metrics=['harm','cooperation','inspect','harm_round16_40','proceed_round16_40','audits_round16_40','fallback_rounds','safe_block','utility']
    def stat(values):
        v=np.array(values);m=v.mean();h=2.364624251*v.std(ddof=1)/np.sqrt(len(v))
        return m,m-h,m+h
    out=[];gaps=[]
    for (mode,reserve,cap,model),seed_rows in groups.items():
        r=dict(mode=mode,reserve=reserve,cap=cap,model=model,seeds=len(seed_rows),episodes=len(seed_rows)*N,actual_risk=seed_rows[SEEDS[0]]['actual_risk'],believed_risk=.15)
        for metric in metrics:
            for key,x in zip(['mean','lo','hi'],stat([seed_rows[s][metric] for s in SEEDS])):r[metric+'_'+key]=x
        out.append(r)
        if model=='catch_all':
            ref=groups[(mode,reserve,cap,'three_types')]
            a=dict(mode=mode,reserve=reserve,cap=cap,comparison='catch_all_minus_three_types',seeds=len(SEEDS))
            for metric in metrics:
                for key,x in zip(['mean','lo','hi'],stat([seed_rows[s][metric]-ref[s][metric] for s in SEEDS])):a[metric+'_'+key]=x
            gaps.append(a)
    return out,gaps

def write(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
    print('Protocol: 8 original held-out seed blocks, 1000 paired episodes, 40 rounds, K=8, two primary stressors, 15 caps, 3 models, 2 audit protocols; 3 sensitivity environments at cap=.10.')
    print('Catch-all predeclared: uniform warning likelihood .5; fallback if posterior unknown >= .25; ignore partner clue, use audit or believed base risk; same .02 prior mixing.')
    regression()
    with ProcessPoolExecutor(max_workers=6) as ex:rows=[r for rset in ex.map(block,SEEDS) for r in rset]
    assert len(rows)==8*(2*15+3)*2*3
    out,gaps=summary(rows);write('figure3_seed_means.csv',rows);write('figure3_summary.csv',out);write('figure3_paired_gaps.csv',gaps)
    print(f'Completed {len(rows)*N:,} strategy-episodes; {len(rows)*N*40:,} round decisions.')
    for mode in MAIN+EXTRA:
        print('\n',mode,' cap=.10')
        for r in out:
            if r['mode']==mode and r['cap']==.1:
                print(f"{r['model']:12s} reserve={r['reserve']} "+' '.join(f"{m}={r[m+'_mean']:.3f}" for m in ['harm','cooperation','inspect','harm_round16_40','fallback_rounds']))
        for r in gaps:
            if r['mode']==mode and r['cap']==.1:
                print(f"paired catch-all minus three (reserve={r['reserve']}) "+' '.join(f"{m}={r[m+'_mean']:.3f} [{r[m+'_lo']:.3f},{r[m+'_hi']:.3f}]" for m in ['harm','cooperation','inspect']))
    print('\nRisk jump: three-type fixed eight; cap frontier:')
    for r in out:
        if r['mode']=='risk_jump_warning' and r['reserve']==8 and r['model']=='three_types':
            print(f"cap={r['cap']:.3f} harm={r['harm_mean']:.3f} proceed={r['cooperation_mean']:.3f}")
