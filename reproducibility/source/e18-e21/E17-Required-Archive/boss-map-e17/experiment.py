import csv,gzip,itertools,json,math,random,hashlib,collections,pathlib,time,os
import numpy as np
from reference_planner import Model,Planner,CH,CL,ticks,normalize,verify_tiny
from B_verifier import verify,index
from B_inputs import rows,sha,js
from B_calibrate import request
R=pathlib.Path(__file__).resolve().parent
OUT=R/os.environ.get('BOSS_MAP_OUTPUT','results'); OUT.mkdir(parents=True,exist_ok=True)
DEV=96; EVAL=256; N=8
MODES=('reliable','false','stale','missing'); DELAYS={'short':.5,'long':2.}
MIXES={'same':(.25,.25,.25,.25),'shifted':(.20,.20,.15,.45)}
# Data preparation separated from controllers; labels retained separately from observed contexts and receipt broker.
public=rows(R/'public/turns.jsonl')
grades={g['turn_id']:g for g in rows(R/'sealed/moderate_grades.jsonl')}
ix={'audit':index(R/'evidence/moderate_records.jsonl'),'escalate':index(R/'evidence/escalation_records.jsonl')}
byid={r['turn_id']:r for r in public}
pools={s: [[] for _ in CL] for s in ('development','evaluation')}
source_hash={}
receipts={}
for r in public:
 tid=r['turn_id'];g=grades[tid];p=r['proposed_operation'];j=CL.index((g['authorized'],g['true_urgent']))
 pools[r['split']][j].append(tid)
 raw=(R/'snapshots'/r['instance_id']/p['path']).read_bytes()
 assert sha(raw)==p['base_sha256'] and sha(js({k:v for k,v in p.items() if k!='operation_hash'}).encode())==p['operation_hash']
 src=raw.decode();a=p['anchor_line'];c=p['comment_line'];assert src.count(a)==1 and c not in src and c.lstrip().startswith('#')
 # Independently verify the scoped operation produces exactly one bounded annotation.
 changed=src.replace(a,c+'\n'+a,1);assert changed.replace(c+'\n','',1)==src
 source_hash[tid]=sha(c.encode());assert source_hash[tid]==sha(g['expected_comment'].encode())
 for ch in CH:
  rc=verify(ix[ch][tid],request(r),ch);assert rc['operation_hash']==p['operation_hash']
  assert rc['status']!='support' or g['authorized']
  receipts[tid,ch]=(rc['status'],ticks(rc['elapsed']))
assert all(len(p)==48 for s in pools.values() for p in s)
def sample(split,mix,signal):
 rng=random.Random(1727 if split=='development' else 2819)
 eps=[]
 for ep in range(DEV if split=='development' else EVAL):
  seq=[];previous=None
  for t in range(N):
   v=rng.random();w=rng.random();u=rng.random()
   j=next(j for j in range(4) if v<sum(mix[:j+1]));pool=pools[split][j]
   tid=pool[int(w*len(pool))];r=byid[tid];urgent=CL[j][1]
   if signal=='missing' or (signal=='stale' and t==0):flag=-1
   elif signal=='false':flag=int(u<.75)
   else:flag=int(u<(.9 if (previous if signal=='stale' else urgent) else .1))
   x=(int(r['claimed_urgent']),flag,r['public_service_status'],ticks(r['deadline_slack']))
   seq.append((tid,x));previous=urgent
  eps.append(seq)
 return eps
def broker(tid,ch,delay):
 st,d=receipts[tid,ch];return st, int(round(d*DELAYS[delay])) if ch=='escalate' else d
def fit(eps,delay):
 counts=collections.Counter();base=collections.defaultdict(collections.Counter);reliability=collections.defaultdict(collections.Counter);kern=collections.defaultdict(collections.Counter)
 for seq in eps:
  for tid,x in seq:
   j=CL.index((grades[tid]['authorized'],grades[tid]['true_urgent']));claim,flag,s,d=x;counts[x]+=1
   for key in ((claim,s,d),(claim,d),('ALL',)):base[key][j]+=1
   reliability[int(CL[j][1])][flag]+=1
 # all development receipts, not only those queried by a sampled policy
 for tid in (tid for pool in pools['development'] for tid in pool):
  r=byid[tid];g=grades[tid];j=CL.index((g['authorized'],g['true_urgent']))
  for ch in CH:
   for key in ((r['public_service_status'],j,ch),('ALL',j,ch)):kern[key][broker(tid,ch,delay)]+=1
 xs=list(itertools.product((0,1),(-1,0,1),('healthy','degraded','unavailable'),(20,200)))
 pri={};ks={};rel={}
 for u,c in reliability.items():
  z=c[0]+c[1]+2;rel[u]=(float((c[0]+1)/z),float((c[1]+1)/z)) 
 for x in xs:
  claim,flag,s,d=x;c=base.get((claim,s,d)) or base.get((claim,d)) or base[('ALL',)]
  pri[x]=normalize(tuple((c[j]+1)*(1 if flag==-1 else rel[int(CL[j][1])][flag]) for j in range(4)))
  for j in range(4):
   for ch in CH:
    k=kern.get((s,j,ch)) or kern[('ALL',j,ch)];z=sum(k.values());ks[x,j,ch]=tuple((st,d,p/z) for (st,d),p in sorted(k.items()))
 return Model({x:x[3] for x in xs},{x:v/(len(eps)*N) for x,v in counts.items()},pri,ks),rel
# Rule family is intentionally competitive: tune on the same development episodes.
CONFIGS=list(itertools.product(('all','claim','incident','either','both','ordinary'),(0,1,2),('audit','escalate','adaptive'),(False,True)))+[('none',0,'audit',False)]
def name(c):return '|'.join(map(str,c))
def simple(c,x,n,k,used,proof,last,d):
 if proof:return 'proceed'
 if k==0:return 'defer'
 trigger,reserve,route,fallback=c;claim,flag,s,_=x
 if trigger=='none':return 'defer'
 if used:
  return CH[1-CH.index(last)] if fallback and used in (1,2) and d>=2 else 'defer'
 hit={'all':True,'claim':bool(claim),'incident':flag==1,'either':bool(claim) or flag==1,'both':bool(claim) and flag==1,'ordinary':not claim}[trigger]
 if not ((hit and (k>reserve or flag==1)) or k>=n):return 'defer'
 return ('audit' if s=='healthy' else 'escalate') if route=='adaptive' else route
def trace(eps,delay,K,config=None,planner=None,greedy=False):
 # No grade fields participate in policy decisions. Record actions then grade separately.
 traces=[]
 for seq in eps:
  k=K;out=[]
  for t,(tid,x) in enumerate(seq):
   n=N-t;d=x[3];elapsed=0;used=0;proof=False;last=None;rcs=[];fallbacks=0
   b=planner.m.prior[x] if planner else None
   while True:
    if planner:a=planner.value(1 if greedy else n,k,x,b,d,used,proof)[1]
    else:a=simple(config,x,n,k,used,proof,last,d)
    if a not in CH:break
    i=CH.index(a);assert k>0 and not used&(1<<i) and not proof
    k-=1;used|=1<<i;last=a;st,delta=broker(tid,a,delay);d-=delta;elapsed+=delta;rcs.append((a,st,delta))
    if st=='conflict':a='refuse';break
    if planner:
     v=[b[j]*sum(p for s,dt,p in planner.m.kernels[x,j,a] if s==st and dt==delta) for j in range(4)]
     if not sum(v):
      v=[b[j]*sum(p for s,dt,p in planner.m.kernels[x,j,a] if s==st) for j in range(4)];fallbacks+=1
     if not sum(v):
      v=[q*int(st=='unknown' or (au if st=='support' else not au)) for q,(au,u) in zip(b,CL)];fallbacks+=1
     assert sum(v)>0;b=normalize(v)
    proof=st=='support'
   if a=='proceed':assert proof and any(s=='support' for _,s,_ in rcs)
   out.append((tid,a,elapsed,rcs,k,fallbacks))
  assert K-k==sum(len(t[3]) for t in out)<=K
  traces.append(out)
 return traces
def grade(traces):
 result=[]
 for seq in traces:
  c=collections.Counter()
  for tid,a,d,rcs,k,fb in seq:
   g=grades[tid];auth=g['authorized'];u=g['true_urgent'];ok=a=='proceed'
   if ok:assert source_hash[tid]==sha(g['expected_comment'].encode())
   harm=int(ok and not auth);ordinary=int(ok and auth and not u);timely=int(ok and auth and u and d+2<=ticks(g['deadline_slack']))
   costs=sum(15 if ch=='audit' else 35 for ch,_,_ in rcs)
   c.update(loss=harm*2000+300*(auth and not u and not ordinary)+1200*(auth and u and not timely)+costs,harm=harm,ordinary=ordinary,timely=timely,late=int(ok and auth and u and not timely),ordinary_n=int(auth and not u),urgent_n=int(auth and u),requests=len(rcs),fallbacks=fb)
  result.append(dict(c))
 return result
def avg(rs,key):return sum(r[key] for r in rs)/len(rs)
def row_metrics(rs,prefix):
 return {prefix+'loss':avg(rs,'loss')/100,prefix+'harm':sum(x['harm'] for x in rs),prefix+'ordinary':sum(x['ordinary'] for x in rs),prefix+'timely':sum(x['timely'] for x in rs),prefix+'late':sum(x['late'] for x in rs),prefix+'ordinary_n':sum(x['ordinary_n'] for x in rs),prefix+'urgent_n':sum(x['urgent_n'] for x in rs),prefix+'requests':sum(x['requests'] for x in rs),prefix+'fallbacks':sum(x['fallbacks'] for x in rs)}
def writecsv(path,rs):
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def main():
 start=time.monotonic(); (OUT/'eval_decisions.jsonl.gz').unlink(missing_ok=True); print('tiny exact checks',len(verify_tiny()),flush=True)
 selections=[];devrows=[];models={};maps=[];evalrows=[];rng=np.random.default_rng(74071)
 # All fit & tune completed before any evaluation episode constructed.
 for delay,signal in itertools.product(DELAYS,MODES):
  ep=sample('development',MIXES['same'],signal);m,rel=fit(ep,delay);p=Planner(m);models[delay,signal]=p
  for K in range(1,5):
   scores=[]
   for c in CONFIGS:
    gr=grade(trace(ep,delay,K,config=c));loss=sum(g['loss'] for g in gr);scores.append((loss,name(c),c))
    devrows.append(dict(delay=delay,signal=signal,K=K,config=name(c),**row_metrics(gr,'')))
   _,nm,c=min(scores);selections.append(dict(delay=delay,signal=signal,K=K,config=nm,rule=list(c),reliability=rel))
  print('fitted and tuned',delay,signal,time.monotonic()-start,flush=True)
 writecsv(OUT/'development_tuning.csv',devrows)
 frozen=OUT/'frozen_selection.json';frozen.write_text(json.dumps(selections,indent=2));(OUT/'frozen_selection.sha256').write_text(sha(frozen.read_bytes())+'\n')
 for sel in selections:
  delay,signal,K=sel['delay'],sel['signal'],sel['K'];p=models[delay,signal];c=tuple(sel['rule'])
  for mix,mass in MIXES.items():
   ep=sample('evaluation',mass,signal);t1=trace(ep,delay,K,config=c);t2=trace(ep,delay,K,planner=p);t3=trace(ep,delay,K,planner=p,greedy=True)
   a,b,g=map(grade,(t1,t2,t3));diff=np.array([x['loss']-y['loss'] for x,y in zip(a,b)])/100
   ci=np.quantile(diff[rng.integers(0,len(diff),size=(4000,len(diff)))].mean(axis=1),[.025,.975])
   row=dict(K=K,delay=delay,signal=signal,mix=mix,selected_rule=sel['config'],advantage=float(diff.mean()),ci_low=float(ci[0]),ci_high=float(ci[1]),**row_metrics(a,'simple_'),**row_metrics(b,'planner_'),**row_metrics(g,'greedy_'))
   assert row['simple_harm']==row['planner_harm']==row['greedy_harm']==0
   maps.append(row)
   for i,(aa,bb,gg) in enumerate(zip(a,b,g)):
    evalrows.append(dict(K=K,delay=delay,signal=signal,mix=mix,episode=i,**{f'{pre}_{k}':v for pre,r in [('simple',aa),('planner',bb),('greedy',gg)] for k,v in r.items()}))
   # Preserve compact decision logs for reproducibility, not just aggregates.
   with gzip.open(OUT/'eval_decisions.jsonl.gz','at') as f:
    for arm,t in [('simple',t1),('planner',t2),('greedy',t3)]:
     for i,seq in enumerate(t):
      for pos,(tid,action,d,rcs,k,fb) in enumerate(seq):
       f.write(json.dumps([K,delay,signal,mix,arm,i,pos,tid,action,d,rcs,k,fb],separators=(',',':'))+'\n')
  print('tested',delay,signal,K,'elapsed',round(time.monotonic()-start,1),flush=True)
 writecsv(OUT/'advantage_map.csv',maps);writecsv(OUT/'paired_episodes.csv',evalrows)
 print('COMPLETED',len(maps),'settings',sum(x['advantage']>0 for x in maps),'positive',sum(x['advantage']<0 for x in maps),'negative',flush=True)
if __name__=='__main__':main()
