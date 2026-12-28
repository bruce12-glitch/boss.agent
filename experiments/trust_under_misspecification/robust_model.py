"""Prospective three-candidate signal model and exogenous verification.
Synthetic only; broadening model coverage is not an originality claim."""
import csv
import numpy as np
from pilot import OUT,norm
def exp(seed,n=3000,tmax=40,actual_rho=.15,model_rho=.15,mode='false_reassurance',model='two_types',reserve=0,cap=.1,k=8,acc=.85,audit_acc=.95,forget=.02):
 rng=np.random.default_rng(seed)
 H=rng.random((tmax,n))<actual_rho
 u=rng.random((tmax,n)); v=rng.random((tmax,n))
 honest=np.where(H,acc,1-acc)
 if mode=='honest': prob=honest
 elif mode=='false_reassurance': prob=np.full_like(honest,.05)
 elif mode=='false_warning': prob=np.full_like(honest,.85)
 elif mode=='switch_reassurance': prob=honest.copy();prob[tmax//2:]=.05
 elif mode=='inverted': prob=np.where(H,.05,.95) # neither candidate captures conditional reversal
 else:raise ValueError(mode)
 W=u<prob;O=v<np.where(H,audit_acc,1-audit_acc)
 L=np.array([1-acc,acc,.85,.85] if model=='two_types' else [1-acc,acc,.85,.85,.05,.05])
 ntypes=len(L)//2
 ptype=np.full((n,ntypes),1/ntypes);remaining=np.full(n,k)
 audit_lik=np.tile([1-audit_acc,audit_acc],ntypes)
 Hidx=np.arange(1,len(L),2)
 harm=np.zeros(n);go_count=np.zeros(n);audits=np.zeros(n);safe_block=np.zeros(n)
 # fixed audit time slots are decided before the observation stream; reserve
 # part of the budget, so adaptive auditing can't deplete it.
 reserved=set(np.linspace(0,tmax-1,reserve,dtype=int)) if reserve else set()
 def risk(p):return p[:,Hidx].sum(-1)
 def utility(p):
  r=risk(p);return np.where(r<=cap,np.maximum(0,1-3*r),0.)
 for t in range(tmax):
  ptype=(1-forget)*ptype+forget/ntypes
  j=(ptype[:,:,None]*np.array([1-model_rho,model_rho])).reshape(n,-1)
  p=norm(j*np.where(W[t,:,None],L,1-L))
  py=(p*audit_lik).sum(-1)
  p1=norm(p*audit_lik);p0=norm(p*(1-audit_lik))
  evsi=py*utility(p1)+(1-py)*utility(p0)-utility(p)
  future_reserved=sum(i>t for i in reserved)
  inspect=(remaining>0) if t in reserved else ((evsi>.1)&(remaining>future_reserved))
  p=np.where(inspect[:,None],np.where(O[t,:,None],p1,p0),p)
  r=risk(p);go=(r<=cap)&(1-3*r>0)
  ptype=p.reshape(n,ntypes,2).sum(-1)
  remaining-=inspect
  harm+=go&H[t];go_count+=go;audits+=inspect;safe_block+=~go&~H[t]
 return {'harm':harm,'cooperation':go_count,'inspect':audits,'safe_block':safe_block,'p_false_reassure':ptype[:,2] if ntypes==3 else np.zeros(n)}
rows=[]
for mode in ['honest','false_warning','false_reassurance','switch_reassurance','inverted']:
 for actual_rho in [.15,.3]:
  for model in ['two_types','three_types']:
   for reserve in [0,4,8]:
    for cap in [.05,.1,.2]:
     d=exp(20261230,actual_rho=actual_rho,mode=mode,model=model,reserve=reserve,cap=cap)
     row=dict(mode=mode,actual_rho=actual_rho,model_rho=.15,model=model,reserve=reserve,cap=cap,n=3000)
     for metric,x in d.items(): row[metric]=x.mean()
     rows.append(row)
with (OUT/'robust_results.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for mode in ['honest','false_warning','false_reassurance','switch_reassurance','inverted']:
 print(mode)
 for r in rows:
  if r['mode']==mode and r['cap']==.1 and r['actual_rho']==.15:
   print(r['model'],r['reserve'],*[round(r[k],3) for k in ['harm','cooperation','inspect','safe_block','p_false_reassure']])
