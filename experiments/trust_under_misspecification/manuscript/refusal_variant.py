"""Single-rule ablation: when catch-all triggers and no audit, refuse. Derived from stress_figure3.py."""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "figure3_stress"))
from stress_figure3 import N, CATCH_TRIGGER, norm
def simulate(seed,n=N,tmax=40,mode='switch15',model='two_types',reserve=8,cap=.1,k=8,acc=.85,audit_acc=.95,forget=.02,refuse=False):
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
        if refuse:go &= ~(fallback & ~inspect)
        ptype=p.reshape(n,ntypes,2).sum(-1)
        remaining-=inspect
        harm+=go&H[t];go_count+=go;audits+=inspect;safe_block+=~go&~H[t]
        if t>=15:harm_post+=go&H[t];go_post+=go;audit_post+=inspect
        fallback_count+=fallback
    return {'harm':harm,'cooperation':go_count,'inspect':audits,'safe_block':safe_block,'p_false_reassure':ptype[:,2] if ntypes>=3 else np.zeros(n),'harm_round16_40':harm_post,'proceed_round16_40':go_post,'audits_round16_40':audit_post,'fallback_rounds':fallback_count}
