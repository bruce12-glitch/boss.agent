from pathlib import Path
import sys,csv
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'figure3_stress'));sys.path.insert(0,str(ROOT))
from stress_figure3 import simulate, SEEDS,N
from refusal_variant import simulate as variant
from heldout_sweep import aggregate
from stress_figure3 import summary
def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def numeric(rows):return [{k:(v if k in ('mode','model') else float(v)) for k,v in r.items()} for r in rows]
def check(a,b):
 assert len(a)==len(b)
 for x,y in zip(a,b):
  for k,v in x.items():
   if isinstance(v,str):assert v==y[k],(k,v,y[k])
   else:np.testing.assert_allclose(v,float(y[k]),rtol=0,atol=1e-12)
a=read(ROOT/'heldout_seed_means.csv');b=read(ROOT/'figure3_stress/figure3_seed_means.csv')
s1,g1=aggregate(numeric(a));s2,g2=summary(numeric(b))
check(s1,read(ROOT/'heldout_summary.csv'));check(s2,read(ROOT/'figure3_stress/figure3_summary.csv'))
check(g1,read(ROOT/'heldout_paired_gaps.csv'));check(g2,read(ROOT/'figure3_stress/figure3_paired_gaps.csv'))
print(f'PASS: recomputed all {len(s1)+len(s2)} summary cells and {len(g1)+len(g2)} paired gap cells from {len(a)+len(b)} original seed rows.')
# Single added appendix condition, fixed 8 audits, cap .155 (above believed base rate).
rows=[];pairs=[]
for seed in SEEDS:
 kw=dict(seed=seed,n=N,mode='switch15',model='catch_all',reserve=8,cap=.155)
 orig=simulate(**kw);control=variant(**kw,refuse=False);fix=variant(**kw,refuse=True)
 for k in orig:np.testing.assert_array_equal(orig[k],control[k])
 assert np.array_equal(orig['inspect'],fix['inspect'])
 assert (fix['harm']<=orig['harm']).all() and (fix['cooperation']<=orig['cooperation']).all()
 for label,d in [('catch_all',orig),('catch_all_refuse',fix)]:
  r=dict(seed=seed,mode='switch15',reserve=8,cap=.155,model=label,n=N,actual_risk=.15,believed_risk=.15)
  r.update({k:float(x.mean()) for k,x in d.items()});r['utility']=float((d['cooperation']-3*d['harm']-.1*d['inspect']).mean());rows.append(r)
 pairs.append({k:float((fix[k]-orig[k]).mean()) for k in ['harm','cooperation','inspect','harm_round16_40']})
def stat(v):
 v=np.array(v);m=v.mean();h=2.364624251*v.std(ddof=1)/np.sqrt(len(v));return m,m-h,m+h
out=[]
for lab in ['catch_all','catch_all_refuse']:
 r=dict(mode='switch15',reserve=8,cap=.155,model=lab,seeds=8,episodes=8000,actual_risk=.15,believed_risk=.15)
 for k in ['harm','cooperation','inspect','safe_block','utility','harm_round16_40','proceed_round16_40','audits_round16_40','fallback_rounds']:
  for suf,val in zip(['mean','lo','hi'],stat([x[k] for x in rows if x['model']==lab])):r[k+'_'+suf]=val
 out.append(r)
base=next(r for r in s2 if r['mode']=='switch15' and r['model']=='catch_all' and r['reserve']==8 and r['cap']==.155)
for k in out[0]: 
 if k in base and isinstance(out[0][k],float):np.testing.assert_allclose(out[0][k],base[k],rtol=0,atol=1e-12)
print('PASS: original catch-all array parity for every held-out block; unchanged fixed audits and same random streams.')
for r in out:print(r['model'],*(f'{k}={r[k+"_mean"]:.6f} [{r[k+"_lo"]:.6f},{r[k+"_hi"]:.6f}]' for k in ['harm','cooperation','inspect','harm_round16_40']))
for k in pairs[0]:print('Paired refusal-minus-original',k,stat([r[k] for r in pairs]))
write(HERE/'refusal_seed_means.csv',rows);write(HERE/'refusal_summary.csv',out)
allrows=[dict(source='heldout_sweep.py',actual_risk=.15,believed_risk=.15,**r) for r in s1]+[dict(source='stress_figure3.py',**r) for r in s2]+[dict(source='refusal_variant.py',**out[1])]
for r in allrows:r['audit_protocol']='fixed 8' if r['reserve']==8 else 'adaptive <=8'
write(HERE/'Master_Results.csv',allrows)
sel=[r for r in allrows if (r['cap']==.1 and r['mode'] in ('honest','false_warning','false_reassurance','switch15','risk_jump_warning')) or (r['mode'] in ('false_warning','risk_jump_warning','switch15') and r['cap'] in (.15,.155) and r['reserve']==8 and r['model'] in ('three_types','catch_all','catch_all_refuse'))]
write(HERE/'Master_Key_Results.csv',sel)
print(f'Master table: {len(allrows)} rows; key table: {len(sel)} rows. Exact raw numbers retained.')
print('Late harm, risk jump adaptive catch-all:',next(r['harm_round16_40_mean'] for r in s2 if r['mode']=='risk_jump_warning' and r['model']=='catch_all' and r['reserve']==0 and r['cap']==.1))
