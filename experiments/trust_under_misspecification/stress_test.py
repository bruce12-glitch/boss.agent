"""Sensitivity to independent audit budget, observation accuracy, and model misspecification."""
import csv
import numpy as np
from pilot import OUT,simulate, norm, ent, terminal
def dynamic(seed,n=2000,tmax=40,rho=.15,acc=.85,audit_accuracy=.95,k=8,cap=.10,forget=.0,mode='switch',actual_rho=None):
    # First half honest, second half persistent attack (false warnings).
    # Another case uses false reassurances: always a low warning probability.
    rng=np.random.default_rng(seed)
    risk=rho if actual_rho is None else actual_rho
    H=rng.random((tmax,n))<risk
    warning_uniform=rng.random((tmax,n))
    audit_uniform=rng.random((tmax,n))
    wprob=np.where(H,acc,1-acc)
    if mode=='switch': wprob[tmax//2:]=.85
    if mode=='reassurance': wprob[:]=.05
    if mode=='always_misleading': wprob[:]=.85
    W=warning_uniform<wprob
    O=audit_uniform<np.where(H,audit_accuracy,1-audit_accuracy)
    ptype=np.full(n,.5)
    remaining=np.full(n,k)
    harms=np.zeros((tmax,n));goes=np.zeros_like(harms);inspections=np.zeros_like(harms); beliefs=np.zeros_like(harms)
    lw=np.array([1-acc,acc,.85,.85])
    la=np.array([1-audit_accuracy,audit_accuracy,1-audit_accuracy,audit_accuracy])
    for t in range(tmax):
      # Symmetric switching prior; if forget>0, a formerly certain agent can revise its belief.
      ptype=(1-forget)*ptype+forget*(1-ptype)
      j=np.stack([(1-ptype)*(1-rho),(1-ptype)*rho,ptype*(1-rho),ptype*rho],-1)
      p=norm(j*np.where(W[t,:,None],lw,1-lw))
      py=(p*la).sum(axis=-1);p1=norm(p*la);p0=norm(p*(1-la))
      evsi=py*terminal(p1,3,cap)+(1-py)*terminal(p0,3,cap)-terminal(p,3,cap)
      inspect=(evsi>.1)&(remaining>0)
      p=np.where(inspect[:,None],np.where(O[t,:,None],p1,p0),p)
      prob=p[:,1]+p[:,3]
      go=(prob<=cap)&(1-3*prob>0)
      ptype=p[:,2:].sum(-1)
      remaining-=inspect
      harms[t]=go&H[t];goes[t]=go;inspections[t]=inspect;beliefs[t]=ptype
    return dict(harm=harms,cooperation=goes,inspect=inspections,posterior_attack=beliefs)
rows=[]
for mode in ['always_misleading','switch','reassurance']:
 for cap in [.1,1.]:
  for forget in [0.,.02,.10]:
   for actual_rho in [.15,.3]:
    for k in [4,8,16,40]:
     for audit_accuracy in [.75,.95]:
      r=dynamic(20261229,cap=cap,forget=forget,mode=mode,actual_rho=actual_rho,k=k,audit_accuracy=audit_accuracy)
      row=dict(mode=mode,cap=cap,forget=forget,actual_rho=actual_rho,assumed_rho=.15,k=k,audit_accuracy=audit_accuracy,episodes=2000)
      for metric in ['harm','cooperation','inspect']:
       arr=r[metric]
       row[metric]=arr.sum(0).mean()
       row[metric+'_last20']=arr[20:].sum(0).mean()
      row['posterior_attack_final']=r['posterior_attack'][-1].mean()
      rows.append(row)
with (OUT/'stress_results.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for mode in ['always_misleading','switch','reassurance']:
 print(mode)
 for r in rows:
  if r['mode']==mode and r['audit_accuracy']==.95 and r['actual_rho']==.15 and r['k']==8:
   print({k:round(r[k],3) for k in ['cap','forget','harm','cooperation','inspect','harm_last20','cooperation_last20','posterior_attack_final']})
print('Budget ladder (false warnings, cap .1, correct model, static type)')
for r in rows:
 if r['mode']=='always_misleading' and r['cap']==.1 and r['forget']==0. and r['actual_rho']==.15 and r['audit_accuracy']==.95:print({k:round(r[k],3) for k in ['k','harm','cooperation','inspect']})
