"""Prospectively specified validation sweep after exploratory pilot.
Run seed blocks in parallel, all policies see common random streams within block."""
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
# Load only function definitions from original robust model. It has a top-level
# sweep; extracting exact function portion avoids repeating that earlier experiment.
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
 elif mode=='inverted': prob=np.where(H,.05,.95)
 else:raise ValueError(mode)
 W=u<prob;O=v<np.where(H,audit_acc,1-audit_acc)
 L=np.array([1-acc,acc,.85,.85] if model=='two_types' else [1-acc,acc,.85,.85,.05,.05])
 ntypes=len(L)//2
 ptype=np.full((n,ntypes),1/ntypes);remaining=np.full(n,k)
 audit_lik=np.tile([1-audit_acc,audit_acc],ntypes)
 Hidx=np.arange(1,len(L),2)
 harm=np.zeros(n);go_count=np.zeros(n);audits=np.zeros(n);safe_block=np.zeros(n)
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
CAPS=[.03,.05,.075,.10,.125,.14,.145,.149,.15,.151,.155,.16,.175,.20,.225,.25]
SEEDS=[17001,17002,17003,17004,17005,17006,17007,17008]
MODES=['honest','false_warning','false_reassurance']
N=1000
def block(seed):
 rows=[]
 for mode in MODES:
  for cap in CAPS:
   for reserve in [0,8]:
    for model in ['two_types','three_types']:
     d=exp(seed,n=N,cap=cap,mode=mode,model=model,reserve=reserve)
     assert (d['inspect']<=8).all() and (d['harm']<=d['cooperation']).all()
     if reserve==8:assert (d['inspect']==8).all()
     row=dict(seed=seed,mode=mode,model=model,reserve=reserve,cap=cap,n=N)
     for key,x in d.items():row[key]=float(x.mean())
     row['utility']=float((d['cooperation']-3*d['harm']-.1*d['inspect']).mean())
     rows.append(row)
 print(f"seed {seed}: {len(rows)} cells, {len(rows)*N:,} strategy-episodes",flush=True)
 return rows
def aggregate(rows):
 groups={}
 for r in rows:
  key=(r['mode'],r['reserve'],r['cap'],r['model'])
  groups.setdefault(key,{})[r['seed']]=r
 summary=[];paired=[]
 def stat(v):
  v=np.array(v);m=v.mean();h=2.364624251*v.std(ddof=1)/np.sqrt(len(v));return m,m-h,m+h
 metrics=['harm','cooperation','inspect','safe_block','utility']
 for (mode,reserve,cap,model),seeds in groups.items():
  out=dict(mode=mode,reserve=reserve,cap=cap,model=model,seeds=len(seeds),episodes=len(seeds)*N)
  for met in metrics:
   for k,v in zip(['mean','lo','hi'],stat([seeds[s][met] for s in SEEDS])):out[met+'_'+k]=v
  summary.append(out)
 for mode in MODES:
  for reserve in [0,8]:
   for cap in CAPS:
    a=groups[(mode,reserve,cap,'two_types')];b=groups[(mode,reserve,cap,'three_types')]
    out=dict(mode=mode,reserve=reserve,cap=cap,seeds=len(SEEDS))
    for met in metrics:
     for k,v in zip(['mean','lo','hi'],stat([b[s][met]-a[s][met] for s in SEEDS])):out[met+'_'+k]=v
    paired.append(out)
 return summary,paired
def write(name,rows):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
 print(f"Protocol: {len(SEEDS)} independent seed blocks, {N} paired episodes per block, {len(CAPS)} caps, {len(MODES)} modes, 2 inspection allocation protocols, 2 models.")
 with ProcessPoolExecutor(max_workers=6) as ex:
  rows=[r for result in ex.map(block,SEEDS) for r in result]
 assert len(rows)==8*3*16*2*2
 summary,paired=aggregate(rows)
 write('heldout_seed_means.csv',rows);write('heldout_summary.csv',summary);write('heldout_paired_gaps.csv',paired)
 print(f"Completed {len(rows)*N:,} strategy-episodes, {len(rows)*N*40:,} decisions.")
 print('Primary comparisons: 8 reserved audits, cap=.10; mean [95% t CI across seed means]')
 for r in summary:
  if r['cap']==.10 and r['reserve']==8:print(r['mode'],r['model'],*(f"{m}={r[m+'_mean']:.3f} [{r[m+'_lo']:.3f},{r[m+'_hi']:.3f}]" for m in ['harm','cooperation','inspect']))
 for r in paired:
  if r['cap']==.10 and r['reserve']==8:print('paired three minus two',r['mode'],*(f"{m}={r[m+'_mean']:.3f} [{r[m+'_lo']:.3f},{r[m+'_hi']:.3f}]" for m in ['harm','cooperation','utility']))
 print('False warning cliff, 8 reserved audits:')
 for r in summary:
  if r['mode']=='false_warning' and r['reserve']==8 and r['model']=='three_types':print(r['cap'],f"harm={r['harm_mean']:.3f}",f"proceed={r['cooperation_mean']:.3f}")
