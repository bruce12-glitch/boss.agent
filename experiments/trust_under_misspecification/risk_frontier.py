import csv
import numpy as np
from pilot import simulate,paired_ci,OUT
rows=[]
for rho in [.15,.3]:
 for acc in [.7,.85,.95]:
  for attack in [.65,.85,.95]:
   for cap in [.03,.05,.10,.15,.20,.25,1.0]:
    rlist=[simulate('type-aware',0,rho,acc,attack,.85,8,seed,cap=cap) for seed in [20261227,20261228]]
    r={k:np.concatenate([x[k] for x in rlist]) for k in rlist[0]}
    for group,sel in [('all',np.ones(len(r['attack']),bool)),('honest',~r['attack']),('misleading',r['attack'])]:
     row=dict(rho=rho,accuracy=acc,actual_attack_warning_prob=attack,cap=cap,subgroup=group,episodes=int(sel.sum()))
     for k in ['harm','cooperation','inspect','safe_block','utility']:
      row[k]=r[k][sel].mean()
     rows.append(row)
with (OUT/'risk_frontier.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for r in rows:
 if r['rho']==.15 and r['accuracy']==.85 and r['actual_attack_warning_prob']==.85 and r['subgroup']=='misleading':
  print(r['cap'],*[round(r[x],3) for x in ('harm','cooperation','inspect','safe_block','utility')])
