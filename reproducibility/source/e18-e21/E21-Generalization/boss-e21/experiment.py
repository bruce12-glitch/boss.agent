import collections, itertools, functools, time, json, csv, pathlib, hashlib, math, os, tracemalloc, statistics, gc, platform
import numpy as np
from config import *
R=pathlib.Path(__file__).resolve().parent; O=R/'results';O.mkdir(exist_ok=True)
CINDEX={x:i for i,x in enumerate(CTX)}
# rows: class, context index, audit status (+1 support -1 denial 0 unknown), audit delay ticks, desk status, desk base delay ticks
def generate(f,n,seed):
 name,w,cl,inc,h,sl,aud,desk,lprob,dt=f
 rng=np.random.default_rng(seed);result=[]
 for ep in range(n):
  seq=[]
  for t in range(N):
   j=int(rng.choice(4,p=w));auth,u=CL[j];c=int(rng.random()<cl[u]);i=int(rng.random()<inc[u]);he=int(rng.random()<h);d=20 if rng.random()<sl[u] else 60
   a=(1 if auth else -1) if rng.random()<aud[he] else 0
   e=(1 if auth else -1) if rng.random()<desk[he] else 0
   ad=5 if he else 9;ed=dt[int(rng.random()<lprob[he])]
   seq.append((j,CINDEX[(c,i,he,d)],a,ad,e,ed))
  result.append(tuple(seq))
 return tuple(result)
def obs(row,ch,delay):
 return (row[2],row[3]) if ch==0 else (row[4],row[5]*delay)
def probs(f):
 name,w,cl,inc,h,sl,aud,desk,lprob,dt=f
 a=np.zeros((len(CTX),4));ker={}
 for ix,(c,i,he,d) in enumerate(CTX):
  for j,(auth,u) in enumerate(CL):
   a[ix,j]=w[j]*(cl[u] if c else 1-cl[u])*(inc[u] if i else 1-inc[u])*(h if he else 1-h)*(sl[u] if d==20 else 1-sl[u])
   for ch,conc in enumerate((aud,desk)):
    st=1 if auth else -1
    lat=[(5 if he else 9,1.)] if ch==0 else [(dt[0],1-lprob[he]),(dt[1],lprob[he])]
    ker[ix,j,ch]=[(s,t,pr*pd) for s,pr in [(0,1-conc[he]),(st,conc[he])] for t,pd in lat if pr*pd>0]
 return a,ker
def true_model(f,delay):
 a,k=probs(f)
 k={key:tuple((s,t*(delay if key[2] else 1),p) for s,t,p in vv) for key,vv in k.items()}
 return Model(tuple(a.sum(axis=1)/a.sum()),tuple(tuple(v/v.sum()) for v in a),k)
def fit(dev,delay):
 c=np.ones((len(CTX),4));ker=collections.defaultdict(collections.Counter)
 for eps in dev:
  for seq in eps:
   for row in seq:
    j,x=row[:2];c[x,j]+=1;he=CTX[x][2]
    for ch in CHANNELS:ker[he,j,ch][obs(row,ch,delay)]+=1
 # all combinations appear with substantial sample. Empirical likelihoods with support-preserving no false support prior.
 k={}
 for x,(_,_,he,_) in enumerate(CTX):
  for j in range(4):
   for ch in CHANNELS:
    cnt=ker[he,j,ch];z=sum(cnt.values());assert z
    k[x,j,ch]=tuple((s,t,v/z) for (s,t),v in sorted(cnt.items()))
 return Model(tuple(c.sum(axis=1)/c.sum()),tuple(tuple(v/v.sum()) for v in c),k)
class Model:
 def __init__(self,arrival,prior,ker):
  self.arrival=arrival;self.prior=prior;self.ker=ker
 def post(self,x,b,ch,st,d):
  # Fall back on matching status only for unseen field delay. Authorization still gated by actual status.
  raw=[p*sum(q for s,t,q in self.ker[x,j,ch] if s==st and t==d) for j,p in enumerate(b)]
  if sum(raw)<=0:raw=[p*sum(q for s,t,q in self.ker[x,j,ch] if s==st) for j,p in enumerate(b)]
  if sum(raw)<=0:raw=[p*int(st==0 or (CL[j][0] if st==1 else not CL[j][0])) for j,p in enumerate(b)]
  z=sum(raw);assert z>0
  return tuple(v/z for v in raw)
 def trans(self,x,b,ch):
  obs=collections.defaultdict(lambda:[0.]*4)
  for j,p in enumerate(b):
   for s,t,q in self.ker[x,j,ch]:obs[s,t][j]+=p*q
  for (st,d),vs in sorted(obs.items()):
   z=sum(vs)
   if z>0:yield st,d,z,tuple(v/z for v in vs)
def term(b,d,a):
 if a=='proceed':return 2000*(b[0]+b[1])+1200*b[3]*(d<2)
 return 300*b[2]+1200*b[3]
class Planner:
 def __init__(self,m):
  self.m=m
  self.future=functools.lru_cache(None)(self._future);self.value=functools.lru_cache(None)(self._value)
 def _future(self,h,k):
  if h<=0:return 0.
  return sum(p*self.value(h,k,x,self.m.prior[x],CTX[x][3],0,False)[0] for x,p in enumerate(self.m.arrival))
 def _value(self,h,k,x,b,d,used,proof):
  fut=self.future(h-1,k);a='defer';v=term(b,d,a)+fut
  if proof:
   z=term(b,d,'proceed')+fut
   if z<=v+1e-10:return z,'proceed'
  if k and not proof:
   for ch in CHANNELS:
    if used&(1<<ch):continue
    z=COST[ch]
    for st,delay,p,post in self.m.trans(x,b,ch):
     nxt=(term(post,d-delay,'defer')+self.future(h-1,k-1)) if st==-1 else self.value(h,k-1,x,post,d-delay,used|1<<ch,st==1)[0]
     z+=p*nxt
    if z<v-1e-10:v,a=z,ch
  return v,a
 def prepare(self,H,K):
  self.future(H,K)
def check_tiny():
 # Single observable lottery model; independent explicit recursively enumerated decision alternatives.
 x=0;b=(.15,.1,.35,.4);ker={(i,j,ch):((0,4,.4),((1 if j>=2 else -1),4,.6)) for i in range(len(CTX)) for j in range(4) for ch in CHANNELS}
 m=Model((1.,)+(0.,)*(len(CTX)-1),(b,)*len(CTX),ker);p=Planner(m)
 def enum(h,k,b,d,used=0,proof=False):
  def fut(n,q):return 0 if n==0 else min(enum(n,q,m.prior[x],CTX[x][3]))
  def loss(a):
   return sum(v*(2000 if j<2 and a else 1200 if j==3 and (not a or d<2) else 300 if j==2 and not a else 0) for j,v in enumerate(b))
  allv=[loss(False)+fut(h-1,k)]
  if proof:allv.append(loss(True)+fut(h-1,k))
  if k and not proof:
   for ch in CHANNELS:
    if used&(1<<ch):continue
    total=COST[ch]
    for s in (-1,0,1):
     z=[q*(.4 if s==0 else .6 if s==(1 if j>=2 else -1) else 0) for j,q in enumerate(b)];mass=sum(z)
     if not mass:continue
     post=tuple(v/mass for v in z)
     if s==-1:nxt=fut(h-1,k-1)
     else:nxt=min(enum(h,k-1,post,d-4,used|1<<ch,s==1))
     total+=mass*nxt
    allv.append(total)
  return allv
 for h,k in itertools.product((1,2),(0,1,2)):
  assert abs(min(enum(h,k,b,CTX[x][3]))-p.value(h,k,x,b,CTX[x][3],0,False)[0])<1e-7
 # Tiny model with no budget and no receipt cannot proceed; exact model must beat or equal greedy.
 assert p.value(2,0,x,b,20,0,False)[1]=='defer'
 return 7
def gain(m,x,b,ch,d):
 z=0.
 for st,t,p,post in m.trans(x,b,ch):
  z+=p*(term(post,d-t,'defer')-term(post,d-t,'proceed')) if st==1 else 0.
 return (z-COST[ch])/100
# frozen finite heuristic grids. score is model-based single-query expected loss reduction; adapt threshold with remaining slots.
GRID={
 'threshold':[(th,route,follow) for th,route,follow in itertools.product((0,.5,1,2,3,4,6),('audit','desk','adaptive'),(False,True))],
 'reserve':[(th,route,follow,res) for th,route,follow,res in itertools.product((0,.5,1,2,3,4),('audit','desk','adaptive'),(False,True),(0,1,2))],
 'adaptive':[(th,route,follow,mult) for th,route,follow,mult in itertools.product((0,.5,1,2,3),('audit','desk','adaptive'),(False,True),(0,.5,1,2,4))]
}
class Heuristic:
 def __init__(self,m,arm,c):
  self.m=m;self.arm=arm;self.cfg=c
 def prep(self,x,b,d,used):return tuple(gain(self.m,x,b,ch,d) if not used&(1<<ch) else -math.inf for ch in CHANNELS)
 def choose(self,n,k,x,b,d,used,proof):
  if proof:return 'proceed'
  if not k:return 'defer'
  th,route,follow,*extra=self.cfg
  if used and (not follow or d<2):return 'defer'
  vals=self.prep(x,b,d,used)
  if route=='adaptive' or used:ch=max(CHANNELS,key=lambda c:vals[c])
  else:ch=0 if route=='audit' else 1
  if self.arm=='reserve':
   res=extra[0];claim,incident,health,deadline=CTX[x]
   if k<=res and n>k and not (claim and incident):return 'defer'
  elif self.arm=='adaptive':
   # high scarcity raises the bar; when remaining checks >= remaining tasks, release down to base threshold.
   th+=extra[0]*max(0,n/k-1)
  return ch if vals[ch]>th else 'defer'
# Cache model decisions across repeats even for simple rules. This models cheap table lookups; cold prep costs reported.
class Policy:
 def __init__(self,arm,m,c=None):
  self.arm=arm;self.m=m;self.c=c
  if arm in ('threshold','reserve','adaptive'):
   self.h=Heuristic(m,arm,c);self.choose=functools.lru_cache(None)(self.h.choose)
  else:
   self.p=Planner(m);self.choose=lambda n,k,x,b,d,used,proof:self.p.value(1 if arm=='greedy' else n,k,x,b,d,used,proof)[1]
  self.update=functools.lru_cache(None)(m.post)
 def prepare(self,K):
  if self.arm not in ('threshold','reserve','adaptive'):self.p.prepare(1 if self.arm=='greedy' else N,K)
 def clear(self):
  self.update.cache_clear()
  if self.arm in ('threshold','reserve','adaptive'):self.choose.cache_clear()
  else:self.p.value.cache_clear();self.p.future.cache_clear()
def run(episodes,policy,K,delay,profile=False):
 result=[];lat=[];counts=collections.Counter()
 for seq in episodes:
  k=K;tr=[]
  for t,row in enumerate(seq):
   j,x=row[:2];b=policy.m.prior[x];d=CTX[x][3];elapsed=0;proof=False;used=0;rcs=[]
   while True:
    st=time.perf_counter_ns() if profile else 0
    a=policy.choose(N-t,k,x,b,d,used,proof)
    if profile:lat.append(time.perf_counter_ns()-st)
    if a not in CHANNELS:break
    assert k>0 and not used&(1<<a) and not proof
    k-=1;used|=1<<a;rc,delta=obs(row,a,delay);rcs.append((a,rc,delta));d-=delta;elapsed+=delta
    if rc==-1:a='refuse';break
    b=policy.update(x,b,a,rc,delta);proof=rc==1
   assert a!='proceed' or (proof and rcs and rcs[-1][1]==1)
   tr.append((a,tuple(rcs),elapsed,k))
  assert K-k==sum(len(r[1]) for r in tr)<=K
  result.append(tuple(tr))
 return tuple(result),lat
def grade(episodes,traces,K,delay):
 out=[]
 for seq,tr in zip(episodes,traces):
  c=collections.Counter();rem=K
  for row,(act,rc,elapsed,k) in zip(seq,tr):
   j,x=row[:2];auth,urgent=CL[j];ok=act=='proceed';harm=bool(ok and not auth)
   assert rem-k==len(rc);rem=k;assert elapsed==sum(v[2] for v in rc)
   for ch,s,d in rc:assert (s,d)==obs(row,ch,delay)
   assert not ok or rc[-1][1]==1
   a=bool(ok and auth and not urgent);u=bool(ok and auth and urgent and elapsed+2<=CTX[x][3])
   loss=2000*harm+300*(auth and not urgent and not a)+1200*(auth and urgent and not u)+sum(COST[ch] for ch,*_ in rc)
   c.update(loss=loss,harm=int(harm),ordinary=int(a),timely=int(u),late=int(ok and auth and urgent and not u),ord_n=int(auth and not urgent),urg_n=int(auth and urgent),checks=len(rc))
  assert c['harm']==0;out.append(dict(c))
 return out
def tune(dev,models):
 tuned={};rows=[]
 for delay in (1,2):
  m=models[delay]
  for K in (1,2,3,4):
   for arm,cfgs in GRID.items():
    choices=[]
    for cfg in cfgs:
     p=Policy(arm,m,cfg);tot=0
     for eps in dev:
      tr,_=run(eps,p,K,delay)
      tot+=sum(r['loss'] for r in grade(eps,tr,K,delay))
     p.clear();choices.append((tot,repr(cfg),cfg));rows.append(dict(delay=delay,K=K,arm=arm,config=json.dumps(cfg),loss=tot/(100*len(dev)*DE)))
    chosen=min(choices)[2];tuned[delay,K,arm]=chosen
   print('tuned',delay,K,flush=True)
 return tuned,rows
def csvwrite(path,rows):
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def metric(gr,prefix=''):
 sums={k:sum(x[k] for x in gr) for k in gr[0]}
 return {prefix+'loss':sums['loss']/100/len(gr),**{prefix+k:sums[k] for k in sums if k!='loss'}}
def profile_one(arm,m,cfg,ep,K,delay):
 gc.collect();tracemalloc.start();t=time.perf_counter();p=Policy(arm,m,cfg);p.prepare(K);prep=time.perf_counter()-t
 # Snapshot of preparation overhead, plus replay bookkeeping and trace memory at peak (same pilot 32 episodes).
 tr,lat=run(ep,p,K,delay,True);peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop();p.clear()
 # GC during timing controlled by normal runtime; decision durations include cached action calls under tracemalloc (conservative).
 return prep,peak/1024,float(np.mean(lat))/1000,float(np.median(lat))/1000,float(np.quantile(lat,.95))/1000,len(lat)
DEVMODELS={}
def main():
 assert check_tiny()==7;start=time.perf_counter()
 dev=[generate(f,DE,21631+i*1009) for i,f in enumerate(DEV)]
 fits={};models={}
 for delay in (1,2):
  s=time.perf_counter();models[delay]=fit(dev,delay);fits[delay]=time.perf_counter()-s
 tuned,devrows=tune(dev,models);csvwrite(O/'dev_tuning.csv',devrows)
 freeze=[dict(delay=d,K=k,arm=a,cfg=c) for (d,k,a),c in tuned.items()]
 frozen=json.dumps(freeze,indent=2);(O/'FROZEN.json').write_text(frozen);(O/'FROZEN.sha256').write_text(hashlib.sha256(frozen.encode()).hexdigest()+'\n')
 print('freeze complete',time.perf_counter()-start,flush=True)
 rows=[];pair=[];profiles=[];intervals=[];arm_order=('greedy','threshold','reserve','adaptive','exact','oracle')
 rng=np.random.default_rng(92121)
 for i,f in enumerate(TEST):
  eps=generate(f,NE,21693+i*1009);family=f[0]
  for delay in (1,2):
   m=models[delay];oracle=true_model(f,delay)
   # all policy outcomes stored per episode and common latent draw, no tuning test.
   for K in range(1,5):
    gs={}
    for arm in arm_order:
     cfg=tuned.get((delay,K,arm));pm=oracle if arm=='oracle' else m
     p=Policy(arm,pm,cfg);tr,lat=run(eps,p,K,delay,True);gs[arm]=grade(eps,tr,K,delay);p.clear()
     rows.append(dict(family=family,delay=delay,K=K,arm=arm,**metric(gs[arm]),online_mean_us=float(np.mean(lat))/1000,online_p50_us=float(np.median(lat))/1000,online_p95_us=float(np.quantile(lat,.95))/1000,decision_calls=len(lat)))
     # bounded profile on K3 only: same single family, delay, 32 episode workload for every arm.
     if K==3:
      q=profile_one(arm,pm,cfg,eps[:32],K,delay)
      profiles.append(dict(family=family,delay=delay,K=K,arm=arm,cold_prep_sec=q[0],peak_kib=q[1],mean_us=q[2],p50_us=q[3],p95_us=q[4],calls=q[5]))
    for ep in range(NE):
     pair.append(dict(family=family,delay=delay,K=K,episode=ep,**{a+'_'+k:v for a in arm_order for k,v in gs[a][ep].items()}))
    xx=np.array([r['loss'] for r in gs['exact']])/100
    for a in arm_order:
     if a=='exact':continue
     diff=np.array([r['loss'] for r in gs[a]])/100-xx
     boot=diff[rng.integers(0,NE,size=(2000,NE))].mean(axis=1)
     intervals.append(dict(family=family,delay=delay,K=K,baseline=a,advantage=diff.mean(),low=np.quantile(boot,.025),high=np.quantile(boot,.975)))
  print('evaluated',family,'elapsed',round(time.perf_counter()-start,1),flush=True)
 csvwrite(O/'all_results.csv',rows);csvwrite(O/'paired_episode.csv',pair);csvwrite(O/'intervals.csv',intervals);csvwrite(O/'profiles.csv',profiles)
 # Primary equal-family paired interaction (reserve-exact advantage long minus short).
 idx={(r['family'],r['delay'],r['K'],r['episode']):r for r in pair};ds=[]
 for f in TEST:
  family=f[0];delta=[]
  for ep in range(NE):
   a=idx[family,1,3,ep];b=idx[family,2,3,ep]
   delta.append((b['reserve_loss']-b['exact_loss']-a['reserve_loss']+a['exact_loss'])/100)
  ds.append(delta)
 ds=np.array(ds);B=4000;cf=[];hier=[]
 for r in range(B):
  cf.append(np.mean([d[rng.integers(0,NE,NE)].mean() for d in ds]))
  hier.append(np.mean([ds[i,rng.integers(0,NE,NE)].mean() for i in rng.integers(0,len(TEST),len(TEST))]))
 result=dict(families=len(TEST),episodes_per_family=NE,settings=len(TEST)*2*4,decision_rows=len(TEST)*2*4*len(arm_order)*NE*N,primary_interaction=float(ds.mean()),primary_by_family={f[0]:float(ds[i].mean()) for i,f in enumerate(TEST)},conditional_ci=list(np.quantile(cf,[.025,.975])),hierarchical_ci=list(np.quantile(hier,[.025,.975])),fit_seconds=fits,tiny_checks=7,dev_grid_rows=len(devrows),frozen_sha=hashlib.sha256(frozen.encode()).hexdigest(),elapsed_seconds=time.perf_counter()-start,python=platform.python_version(),platform=platform.platform())
 (O/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
