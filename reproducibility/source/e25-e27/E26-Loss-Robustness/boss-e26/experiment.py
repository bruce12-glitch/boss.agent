import sys,pathlib,os,time,math,json,csv,hashlib,collections,statistics,itertools,functools,gc
import numpy as np
R=pathlib.Path(__file__).resolve().parent;OUT=R/'results';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(R/'base'))
import e21_base as E
from config import CL,CTX,COST
from families import DEV,TEST
U=(6,12,18,24);O=(1,3,6,9);LC=(0,.25,.5);KSET=(1,2,3,4);OBJS=tuple(itertools.product(U,O,LC));ARMS=('exact','greedy','simple','oracle','fixed_exact','fixed_simple');N=8;ND=64;NE=96;METS=('harm','ordinary','timely','late','ord_n','urg_n','audit','desk')
# Metric vectors independent of loss. Same scalar costs for all grading.
def loss(v,obj):
 u,o,c=obj;v=np.asarray(v)
 return 2000*v[...,0]+o*100*(v[...,4]-v[...,1])+u*100*(v[...,5]-v[...,2]-c*v[...,3])+15*v[...,6]+35*v[...,7]
def generate(f,n,seed):
 name,w,cl,inc,h,sl,aud,desk,lprob,dt=f
 rng=np.random.default_rng(seed);shape=(n,N);j=rng.choice(4,size=shape,p=w);auth=j>=2;u=j%2
 claim=(rng.random(shape)<np.asarray(cl)[u]);incident=(rng.random(shape)<np.asarray(inc)[u]);he=(rng.random(shape)<h);short=(rng.random(shape)<np.asarray(sl)[u])
 x=claim.astype(int)*8+incident.astype(int)*4+he.astype(int)*2+(~short).astype(int)
 a=np.where(rng.random(shape)<np.asarray(aud)[he.astype(int)],np.where(auth,1,-1),0)
 e=np.where(rng.random(shape)<np.asarray(desk)[he.astype(int)],np.where(auth,1,-1),0)
 ad=np.where(he,5,9);ed=np.asarray(dt)[(rng.random(shape)<np.asarray(lprob)[he.astype(int)]).astype(int)]
 return np.stack([j,x,a,ad,e,ed],axis=2).astype(np.int16)
def terminal(b,d,a,obj):
 u,o,credit=obj
 if a=='proceed':return 2000*(b[0]+b[1])+u*100*(1-credit)*b[3]*(d<2)
 return o*100*b[2]+u*100*b[3]
class Planner:
 def __init__(self,m,obj):
  self.m=m;self.obj=obj;self.future=functools.lru_cache(None)(self._future);self.value=functools.lru_cache(None)(self._value);self.update=functools.lru_cache(None)(m.post)
 def _future(self,h,k):
  if h<=0:return 0.
  return sum(p*self.value(h,k,x,self.m.prior[x],CTX[x][3],0,False)[0] for x,p in enumerate(self.m.arrival) if p>0)
 def _value(self,h,k,x,b,d,used,proof):
  f=self.future(h-1,k);v=terminal(b,d,'defer',self.obj)+f;a='defer'
  if proof:
   q=terminal(b,d,'proceed',self.obj)+f
   if q<=v+1e-9:return q,'proceed'
  if k and not proof:
   for ch in (0,1):
    if used&(1<<ch):continue
    z=COST[ch]
    for st,delta,mass,post in self.m.trans(x,b,ch):
     nxt=terminal(post,d-delta,'defer',self.obj)+self.future(h-1,k-1) if st==-1 else self.value(h,k-1,x,post,d-delta,used|1<<ch,st==1)[0]
     z+=mass*nxt
    if z<v-1e-9:v,a=z,ch
  return v,a
 def clear(self):self.future.cache_clear();self.value.cache_clear();self.update.cache_clear()
def plan_replay(A,p,K,delay,greedy=False):
 # returns metric vectors, independently grade from hidden labels after actions fixed per entire episode.
 out=np.zeros((len(A),8),dtype=np.int16)
 for i,seq0 in enumerate(A):
  seq=seq0.tolist();k=K;trace=[]
  for t,row in enumerate(seq):
   j,x,*_=row;b=p.m.prior[x];d=CTX[x][3];elapsed=0;proof=False;used=0;rc=[]
   while True:
    a=p.value(1 if greedy else N-t,k,x,b,d,used,proof)[1]
    if a not in (0,1):break
    assert k>0 and not used&(1<<a) and not proof
    k-=1;used|=1<<a;st,delta=E.obs(row,a,delay);rc.append((a,st,delta));d-=delta;elapsed+=delta
    if st==-1:a='refuse';break
    b=p.update(x,b,a,st,delta);proof=(st==1)
   assert a!='proceed' or (proof and rc[-1][1]==1)
   trace.append((a,tuple(rc),elapsed,k))
  remain=K
  for t,(row,(a,rc,elapsed,kleft)) in enumerate(zip(seq,trace)):
   j,x,ast,adt,est,edt=row;auth,urgent=CL[j];ok=a=='proceed'
   assert remain-kleft==len(rc) and kleft>=0;remain=kleft;assert elapsed==sum(v[2] for v in rc)
   for ch,st,dt in rc:assert (st,dt)==((ast,adt) if ch==0 else (est,edt*delay))
   assert not ok or rc[-1][1]==1
   ordinary=int(ok and auth and not urgent);timely=int(ok and auth and urgent and elapsed+2<=CTX[x][3]);late=int(ok and auth and urgent and not timely)
   out[i]+=np.asarray([int(ok and not auth),ordinary,timely,late,int(auth and not urgent),int(auth and urgent),sum(int(ch==0) for ch,*_ in rc),sum(int(ch==1) for ch,*_ in rc)],dtype=np.int16)
 assert np.all(out[:,0]==0) and np.all(out[:,6]+out[:,7]<=K)
 return out
# 6 threshold levels x 3 routes x 2 fallback x 7 reservation/adaptive settings =252 configurations.
GRID=tuple((th,route,follow,mode,param) for th,route,follow,(mode,param) in itertools.product((0,.05,.1,.15,.25,.5),(0,1,2),(0,1), [('fixed',0),('reserve',1),('reserve',2),('adaptive',.25),('adaptive',.5),('adaptive',1),('adaptive',2)]))
def gain(m,x,b,ch,d,obj):
 z=0.
 for st,delta,mass,post in m.trans(x,b,ch):
  if st==1:z+=mass*(terminal(post,d-delta,'defer',obj)-terminal(post,d-delta,'proceed',obj))
 return (z-COST[ch])/100
class SimpleBatch:
 def __init__(self,arr,delay,m):
  self.A=arr;self.delay=delay;self.m=m
  self.context=arr[:,:,1];self.claim=self.context//8;self.incident=(self.context//4)%2
  self.deadline=np.asarray([x[3] for x in CTX])[self.context];self.st=arr[:,:,[2,4]].copy();self.dt=arr[:,:,[3,5]].copy();self.dt[:,:,1]*=delay
  self.state_keys=np.unique(np.stack([self.context,self.dt[:,:,0],self.dt[:,:,1]],axis=-1).reshape(-1,3),axis=0)
  self.keymap={(x,a,b):i for i,(x,a,b) in enumerate(self.state_keys)}
  self.post_key=np.asarray([self.keymap[tuple(row)] for row in np.stack([self.context,self.dt[:,:,0],self.dt[:,:,1]],axis=-1).reshape(-1,3)]).reshape(self.context.shape)
  self.post=[]
  for x,a,b in self.state_keys:
   self.post.append((m.post(x,m.prior[x],0,0,a),m.post(x,m.prior[x],1,0,b)))
 def prepare(self,obj):
  m=self.m
  self.g=np.asarray([[gain(m,x,m.prior[x],ch,CTX[x][3],obj) for ch in (0,1)] for x in range(len(CTX))])
  self.g_after=np.asarray([[gain(m,x,self.post[i][first],1-first,CTX[x][3]-dt,obj) for first,dt in enumerate((a,b))] for i,(x,a,b) in enumerate(self.state_keys)])
 def run(self,K,obj,cfgs,verify=True):
  # All policy actions only depend on public context, known budget/position, and requested receipt.
  # Hidden class array consulted exclusively by per-turn evaluator after selected action.
  arr=self.A;C=len(cfgs);Eps=len(arr);q=np.full((C,Eps),K,dtype=np.int16);out=np.zeros((C,Eps,8),dtype=np.int16)
  th=np.asarray([c[0]*obj[0] for c in cfgs])[:,None];route=np.asarray([c[1] for c in cfgs])[:,None];follow=np.asarray([c[2] for c in cfgs])[:,None]>0;reserve=np.asarray([c[4] if c[3]=='reserve' else 0 for c in cfgs])[:,None];adapt=np.asarray([c[4]*obj[0]/12 if c[3]=='adaptive' else 0 for c in cfgs])[:,None]
  for t in range(N):
   n=N-t;x=self.context[:,t];g=self.g[x,:];auto=(g[:,1]>g[:,0]).astype(np.int8)[None,:];ch=np.where(route==2,auto,route)
   score=np.where(ch==0,g[:,0][None,:],g[:,1][None,:])
   threshold=th+adapt*np.maximum(0,n/np.maximum(1,q)-1)
   permit=(q>reserve)|(n<=q)|(self.claim[:,t]&self.incident[:,t])[None,:].astype(bool)
   a=(q>0)&permit&(score>threshold);st=np.where(ch==0,self.st[:,t,0][None,:],self.st[:,t,1][None,:]);dt=np.where(ch==0,self.dt[:,t,0][None,:],self.dt[:,t,1][None,:])
   q-=a;first_support=a&(st==1);fallback_gain=self.g_after[self.post_key[:,t],:]
   score2=np.where(ch==0,fallback_gain[:,0][None,:],fallback_gain[:,1][None,:]);threshold2=th+adapt*np.maximum(0,n/np.maximum(1,q)-1)
   b=a&(st==0)&follow&(q>0)&(score2>threshold2);q-=b;st2=np.where(ch==0,self.st[:,t,1][None,:],self.st[:,t,0][None,:]);dt2=np.where(ch==0,self.dt[:,t,1][None,:],self.dt[:,t,0][None,:]);second_support=b&(st2==1)
   executed=first_support|second_support;elapsed=a*dt+b*dt2;auth=(arr[:,t,0]>=2)[None,:];urgent=(arr[:,t,0]%2==1)[None,:];timely=executed&auth&urgent&(elapsed+2<=self.deadline[:,t][None,:]);ordinary=executed&auth&~urgent;late=executed&auth&urgent&~timely
   out[:,:,0]+=executed&~auth;out[:,:,1]+=ordinary;out[:,:,2]+=timely;out[:,:,3]+=late;out[:,:,4]+=auth&~urgent;out[:,:,5]+=auth&urgent;out[:,:,6]+=((a&(ch==0))|(b&(ch==1)));out[:,:,7]+=((a&(ch==1))|(b&(ch==0)))
   if verify:assert np.all(q>=0) and np.all(~executed|first_support|second_support)
  assert np.all(out[:,:,0]==0) and np.array_equal(out[:,:,6]+out[:,:,7],K-q)
  return out
def writecsv(path,rows):
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 t0=time.perf_counter();inputs={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (R/'PROTOCOL.md',R/'families.py',R/'experiment.py',R/'base/e21_base.py',R/'base/config.py')};(OUT/'INPUT_SHA.json').write_text(json.dumps(inputs,indent=2))
 # Create development only. All test generation deferred until selections frozen below.
 d=[generate(f,ND,26051+i*1601) for i,f in enumerate(DEV)];models={delay:E.fit([q.tolist() for q in d],delay) for delay in (1,2)}
 # Two development families per delay; known regime, no evaluation inputs.
 devb={delay:SimpleBatch(np.concatenate([q for i,q in enumerate(d) if i%2+1==delay],axis=0),delay,models[delay]) for delay in (1,2)}
 tuned=[];devloss=[];tune={}
 for obj in OBJS:
  for delay,batch in devb.items():
   batch.prepare(obj)
   for K in KSET:
    metrics=batch.run(K,obj,GRID);losses=loss(metrics,obj).sum(axis=1);checks=metrics[:,:,6:8].sum(axis=(1,2));idx=min(range(len(GRID)),key=lambda i:(losses[i],checks[i],i));tune[obj,K,delay]=idx
    tuned.append(dict(U=obj[0],O=obj[1],late=obj[2],K=K,delay=delay,index=idx,config=list(GRID[idx]),development_loss=float(losses[idx]/100/metrics.shape[1]),checks=int(checks[idx])))
    devloss.append(np.stack([losses,checks],axis=1))
 frozen=json.dumps(tuned,indent=2);(OUT/'FROZEN.json').write_text(frozen);(OUT/'FROZEN.sha256').write_text(hashlib.sha256(frozen.encode()).hexdigest()+'\n');np.savez_compressed(OUT/'dev_grid_scores.npz',grid=np.asarray(GRID,dtype=str),objectives=np.asarray(OBJS),scores=np.asarray(devloss),row_order='objective in file order, then delay1/2, then K1/2/3/4; last dim summed cents, checks')
 print('frozen dev',len(tuned),'selections',len(devloss)*len(GRID),'candidates secs',time.perf_counter()-t0,flush=True)
 test=[generate(f,NE,26931+i*1709) for i,f in enumerate(TEST)];test_batches=[SimpleBatch(q,i%2+1,models[i%2+1]) for i,q in enumerate(test)]
 # Canonical objective actual replay once, before all alternate regrades.
 old=(12,3,0);fixed={};fixed_simple={}
 for i,arr in enumerate(test):
  delay=i%2+1;m=models[delay];p=Planner(m,old);batch=test_batches[i];batch.prepare(old)
  for K in KSET:
   fixed[i,K]=plan_replay(arr,p,K,delay);cfg=GRID[tune[old,K,delay]];fixed_simple[i,K]=batch.run(K,old,[cfg])[0]
  p.clear()
 scenarios=[];family_rows=[];paired=[]
 for obidx,obj in enumerate(OBJS):
  empirical={delay:Planner(models[delay],obj) for delay in (1,2)};res=collections.defaultdict(list);byK=collections.defaultdict(list)
  for i,(arr,fac,batch) in enumerate(zip(test,TEST,test_batches)):
   delay=i%2+1;p=empirical[delay];op=Planner(E.true_model(fac,delay),obj);batch.prepare(obj)
   for K in KSET:
    exact=plan_replay(arr,p,K,delay);greedy=plan_replay(arr,p,K,delay,True);simple=batch.run(K,obj,[GRID[tune[obj,K,delay]]])[0];oracle=plan_replay(arr,op,K,delay)
    arms=[exact,greedy,simple,oracle,fixed[i,K],fixed_simple[i,K]]
    assert all(np.array_equal(a[:,4:6],exact[:,4:6]) and np.all(a[:,0]==0) and np.all(a[:,6]+a[:,7]<=K) for a in arms)
    vals=np.stack(arms,axis=1);byK[K].append(vals)
    for arm,v in zip(ARMS,arms):
     sums=v.sum(axis=0);family_rows.append(dict(U=obj[0],O=obj[1],late_credit=obj[2],K=K,family=fac[0],delay=delay,arm=arm,loss=float(loss(v,obj).mean()/100),**dict(zip(METS,map(int,sums)))))
   op.clear()
  for K in KSET:
   vals=np.stack(byK[K]);paired.append(vals)
   for j,arm in enumerate(ARMS):
    v=vals[:,:,j,:];sums=v.sum(axis=(0,1));scenarios.append(dict(U=obj[0],O=obj[1],late_credit=obj[2],K=K,arm=arm,loss=float(loss(v,obj).mean()/100),ordinary_rate=float(sums[1]/sums[4]),timely_rate=float(sums[2]/sums[5]),late_rate=float(sums[3]/sums[5]),**dict(zip(METS,map(int,sums)))))
  for p in empirical.values():p.clear()
  if (obidx+1)%4==0:print('finished',obidx+1,'/48 objectives',round(time.perf_counter()-t0,1),flush=True)
 writecsv(OUT/'all_results.csv',scenarios);writecsv(OUT/'family_results.csv',family_rows)
 P=np.asarray(paired);assert P.shape==(192,6,NE,len(ARMS),8)
 np.savez_compressed(OUT/'paired_episode_metrics.npz',metrics=P,families=np.asarray([f[0] for f in TEST]),cells=np.asarray([(*obj,K) for obj in OBJS for K in KSET]),arms=np.asarray(ARMS),metric_names=np.asarray(METS))
 (OUT/'manifest.json').write_text(json.dumps(dict(cells=192,dev_families=len(DEV),test_families=len(TEST),development_unique_episodes=ND*len(DEV),test_unique_episodes=NE*len(TEST),evaluated_reoptimized_task_decisions=192*len(TEST)*NE*N*4,canonical_fixed_task_decisions=4*len(TEST)*NE*N*2,dev_tuned_candidates=len(devloss)*len(GRID),frozen_configs=len(tuned),elapsed_seconds=time.perf_counter()-t0),indent=2))
 print('all complete',round(time.perf_counter()-t0,1),flush=True)
if __name__=='__main__':main()
