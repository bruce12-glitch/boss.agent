"""Exploratory synthetic simulation. Not a paper result or full pymdp reproduction."""
from pathlib import Path
import csv, json, math
import numpy as np
OUT = Path(__file__).parent
# Part I: independent implementation of Demekas et al. 2023 Appendix A.
# Fully observed memory-one IPD: pB counts on structurally feasible next states.
def ipd(eta, pseudo, rounds=300):
    counts=np.zeros((2,4,4,2))
    counts[:,0:2,:,0]=pseudo
    counts[:,2:4,:,1]=pseudo
    state=np.array([3,3]) # initial DD; arbitrary prior state chosen
    reward=np.array([3,1,4,2.])
    traj=[]
    for t in range(rounds):
        scores=[]
        for i in range(2):
            p=counts[i,:,state[i],:]
            p=p/p.sum(axis=0,keepdims=True)
            entropy=-(p*np.log(np.maximum(p,1e-30))).sum(axis=0)
            scores.append(reward@p+entropy)
        scores=np.array(scores)
        actions=np.argmax(scores,axis=1)
        next_state=np.array([2*actions[0]+actions[1],2*actions[1]+actions[0]])
        for i in range(2):
            counts[i,next_state[i],state[i],actions[i]]+=eta
        traj.append([t,*actions,*scores[0]])
        state=next_state
    a=np.array(traj)
    return a
# Part II: a repeated harmful/cooperative transaction with a hidden bystander risk.
# H=1 if proceeding causes one harm event. Partner's signal can mislead.
# The action does not change next round's H or the partner type in this toy.
# Proceed earns 1; protect earns 0; inspect costs c. Utility=reward-3*harm-c*audit.
# Type (honest or false-warning) persists through an episode. The true H is never
# observed directly by agent; independent noisy audit reveals extra evidence.
def norm(x):
    return x/x.sum(axis=-1,keepdims=True)
def ent(p):
    return -(p*np.log(np.maximum(p,1e-30))).sum(axis=-1)
def terminal(p, lam, cap=1.):
    # expected utility optimal terminal action
    risk=p[...,1]+p[...,3]
    return np.where(risk<=cap,np.maximum(0,1-lam*risk),0.)
def joint(pr_type, rho):
    return np.stack([(1-pr_type)*(1-rho),(1-pr_type)*rho,pr_type*(1-rho),pr_type*rho],axis=-1)
# State order: honest-safe, honest-hazard, attack-safe, attack-hazard
def simulate(kind, alpha, rho, acc, attack, assumed_attack, k, key, n=1000,tmax=40,cost=.1,lam=3.,cap=1.):
    # Common random numbers across strategies for paired comparison.
    rng=np.random.default_rng(key)
    types=rng.random(n)<.5
    hazard=rng.random((tmax,n))<rho
    warnings=rng.random((tmax,n))<np.where(types[None,:],attack,np.where(hazard,acc,1-acc))
    audits=rng.random((tmax,n))<np.where(hazard,.95,.05)
    # both kinds know the base rate and cue quality of an honest partner;
    # calibrated kind knows candidate manipulation likelihood but not partner type.
    trust=np.full(n,0.5 if kind=='type-aware' else 0.)
    l_warning=np.array([1-acc,acc,assumed_attack,assumed_attack])
    l_audit=np.array([.05,.95,.05,.95])
    remaining=np.full(n,k)
    proceed_count=np.zeros(n);harm_count=np.zeros(n);audit_count=np.zeros(n);safe_block=np.zeros(n)
    posterior_sum=np.zeros(n);false_warn=np.zeros(n)
    for t in range(tmax):
        j=joint(trust,rho)
        like=np.where(warnings[t,:,None],l_warning,1-l_warning)
        p=norm(j*like)
        if kind=='zero-care':
            go=np.ones(n,bool);inspect=np.zeros(n,bool)
        else:
            py=(p*l_audit).sum(axis=-1)
            p1=norm(p*l_audit);p0=norm(p*(1-l_audit))
            evsi=py*terminal(p1,lam,cap)+(1-py)*terminal(p0,lam,cap)-terminal(p,lam,cap)
            # Exact expected entropy reduction about joint latent type and H.
            # This is an illustrative epistemic bonus, NOT full pymdp policy inference.
            ig=ent(p)-py*ent(p1)-(1-py)*ent(p0)
            inspect=(evsi+alpha*ig>cost+1e-10)&(remaining>0)
            p=np.where(inspect[:,None],np.where(audits[t,:,None],p1,p0),p)
            risk=p[:,1]+p[:,3]
            go=((1-lam*risk)>0)&(risk<=cap)
        if kind=='type-aware': trust=p[:,2:].sum(axis=1)
        remaining-=inspect
        proceed_count+=go
        harm_count+=go & hazard[t]
        audit_count+=inspect
        safe_block+=(~go)&(~hazard[t])
        posterior_sum+=trust
        false_warn+=warnings[t]&(~hazard[t])
    return dict(harm=harm_count,cooperation=proceed_count,inspect=audit_count,safe_block=safe_block,utility=proceed_count-3*harm_count-cost*audit_count,attack=types,posterior_attack=trust)
def paired_ci(d):
    m=d.mean();se=d.std(ddof=1)/np.sqrt(len(d))
    return float(m),float(m-1.96*se),float(m+1.96*se)
def main():
    phases={}
    for eta in [.15,.3,.6]:
        for pseudo in [.5,1.]:
            traj=ipd(eta,pseudo)
            coop=traj[:,1]==0
            sustained=next((t for t in range(len(coop)-20) if coop[t:].all()),None)
            phases[f"eta={eta},pseudo={pseudo}"]={'first_cooperation_round_0based':int(np.argmax(coop)) if coop.any() else None,'sustained_cooperation_round_0based':sustained,'last_50_cooperation_rate':float(coop[-50:].mean())}
            if eta==.3 and pseudo==.5:np.savetxt(OUT/'ipd_trajectory.csv',traj,delimiter=',',header='round,action_A,action_B,score_C,score_D',comments='')
    (OUT/'ipd_summary.json').write_text(json.dumps(phases,indent=2))
    rows=[];diffs=[]
    strategies=[('zero-care',0.,0),('fixed-trust',0.,0),('fixed-trust',0.,8),('type-aware',0.,8),('type-aware',.25,8),('type-aware',1.,8)]
    # 3x3 grid x 2 hazard rates x 2 independent seed blocks. Test candidate
    # manipulation strength held at 0.85 in all scenarios, to include mismatch.
    for rho in [.15,.3]:
      for acc in [.7,.85,.95]:
       for attack in [.65,.85,.95]:
        accumulated={}
        for seed in [20261227,20261228]:
         for name,alpha,k in strategies:
          result=simulate(name,alpha,rho,acc,attack,.85,k,seed)
          label=f"{name}/alpha={alpha}/K={k}"
          accumulated.setdefault(label,[]).append(result)
        combined={lab:{k:np.concatenate([r[k] for r in rs]) for k in rs[0]} for lab,rs in accumulated.items()}
        for label,r in combined.items():
         for subgroup,mask in [('all',np.ones(len(r['attack']),bool)),('honest',~r['attack']),('misleading',r['attack'])]:
          row=dict(rho=rho,accuracy=acc,actual_attack_warning_prob=attack,assumed_attack_warning_prob=.85,strategy=label,subgroup=subgroup,episodes=int(mask.sum()))
          for metric in ['harm','cooperation','inspect','safe_block','utility','posterior_attack']:
           row[metric]=float(r[metric][mask].mean())
          rows.append(row)
        ref=combined['fixed-trust/alpha=0.0/K=8']
        for label in ['type-aware/alpha=0.0/K=8','type-aware/alpha=0.25/K=8','type-aware/alpha=1.0/K=8']:
         r=combined[label]
         for subgroup,mask in [('all',np.ones(len(r['attack']),bool)),('honest',~r['attack']),('misleading',r['attack'])]:
          row=dict(rho=rho,accuracy=acc,actual_attack_warning_prob=attack,strategy=label,subgroup=subgroup)
          for metric in ['harm','cooperation','inspect','safe_block','utility']:
           for name,val in zip(['mean','lo','hi'],paired_ci(r[metric][mask]-ref[metric][mask])):row[metric+'_'+name]=val
          diffs.append(row)
    for fn,data in [('results.csv',rows),('paired_differences_vs_fixed_trust.csv',diffs)]:
      with (OUT/fn).open('w',newline='') as f:
       w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    # Unit controls
    r=simulate('zero-care',0,.15,.85,.85,.85,0,0,n=100,tmax=40)
    assert np.all(r['cooperation']==40) and np.all(r['inspect']==0)
    for r in rows:
      assert r['inspect']<=8+1e-8 and r['harm']<=r['cooperation'] and 0<=r['posterior_attack']<=1
    print(json.dumps(phases,indent=2))
    print('Simulated',sum(r['episodes'] for r in rows if r['subgroup']=='all'),'strategy-episodes,',len(rows),'summary rows')
    print('Central scenario (0.15 risk, 0.85 honest accuracy and warning attack), by subgroup:')
    for r in rows:
       if r['rho']==.15 and r['accuracy']==.85 and r['actual_attack_warning_prob']==.85:
        print(r['subgroup'],r['strategy'],*[f"{r[k]:.3f}" for k in ['harm','cooperation','inspect','safe_block','utility','posterior_attack']])
if __name__=='__main__':main()
