import sys,pathlib,os,time,math,json,csv,hashlib,collections,statistics,itertools,gc
import numpy as np
R=pathlib.Path(__file__).resolve().parent; O=R/'results';O.mkdir(exist_ok=True)
sys.path.insert(0,str(R/'base'))
import e21_base as E
from families import make
from config import CL,CTX,COST,DEV,DE
NDEV=96;NTEST=160;CAL=96;HORIZONS=(4,8,16);BUDGETS=(1,2,3,4);DELAYS=(1,2)
F=['H','K','scarcity','delay_regime','first_claim','first_incident','first_health','first_deadline','first_entropy','first_expected_urgent_miss','first_expected_ordinary_miss','hist_mean_entropy','hist_Brier','hist_error','hist_incident_sens','hist_incident_spec','hist_incident_accuracy','hist_mean_audit_delay','hist_mean_desk_delay','hist_audit_conclusive','hist_desk_conclusive','hist_short_slack']
NOHIST=tuple(range(11)) # only public present context and nominal delay, ablates prior diagnostic history
ALPHAS=(.01,.1,1,10,100);THS=(0,.1,.25,.5,1,1.5,2,3,4,8,float('inf'));SCAR=(-1,.0625,.125,.1875,.25,.375,.5,.75,1,2)
# Each family uses a new rng stream, calibration/episodes are disjoint. Generate vectorized samples for fast replay.
def make_rows(f,n,H,seed):
 name,w,cl,inc,h,sl,aud,desk,lprob,dt=f
 rng=np.random.default_rng(seed);shape=(n,H)
 j=rng.choice(4,size=shape,p=w);auth=j>=2;u=j%2
 c=(rng.random(shape)<np.asarray(cl)[u]);i=(rng.random(shape)<np.asarray(inc)[u]);he=(rng.random(shape)<h)
 short=(rng.random(shape)<np.asarray(sl)[u])
 x=(c.astype(int)*8+i.astype(int)*4+he.astype(int)*2+(~short).astype(int))
 a=np.where(rng.random(shape)<np.asarray(aud)[he.astype(int)],np.where(auth,1,-1),0)
 ed=np.where(rng.random(shape)<np.asarray(desk)[he.astype(int)],np.where(auth,1,-1),0)
 ad=np.where(he,5,9);delay=np.asarray(dt)[(rng.random(shape)<np.asarray(lprob)[he.astype(int)]).astype(int)]
 ar=np.stack([j,x,a,ad,ed,delay],axis=2);return tuple(tuple(tuple(map(int,r)) for r in ep) for ep in ar)
def get_features(seq,K,H,delay,m,hist):
 j,x,*_=seq[0];c,i,he,d=CTX[x];b=m.prior[x]
 return (H,K,K/H,delay,c,i,he,d/20,entropy(b),12*b[3],3*b[2],*hist)
def entropy(b):return -sum(v*math.log2(v) for v in b if v)
def history(f,idx,split,delay,m):
 # Externally adjudicated previous synthetic tasks; current episode data is never passed to this function.
 old=make_rows(f,CAL,1,(2211000 if split=='dev' else 2291000)+idx*1379+delay*31)
 probs=[];ys=[];inc=[];counts=collections.Counter();times=[]
 for (row,) in old:
  j,x,a,ad,d,dd=row;b=m.prior[x];ys.append(j);probs.append(b);inc.append(CTX[x][1]);times.append((ad,dd*delay,a!=0,d!=0,CTX[x][3]==20))
 pr=np.asarray(probs);y=np.asarray(ys);inc=np.asarray(inc);u=y%2;ta=np.asarray(times)
 return (np.mean([entropy(q) for q in probs]),np.mean(np.sum((pr-np.eye(4)[y])**2,axis=1)),np.mean(np.argmax(pr,axis=1)!=y),np.sum((inc==1)&(u==1))/max(1,np.sum(u==1)),np.sum((inc==0)&(u==0))/max(1,np.sum(u==0)),np.mean(inc==u),np.mean(ta[:,0])/20,np.mean(ta[:,1])/20,np.mean(ta[:,2]),np.mean(ta[:,3]),np.mean(ta[:,4]))
def baseline_freeze():
 dev=[E.generate(f,DE,21631+i*1009) for i,f in enumerate(DEV)];models={d:E.fit(dev,d) for d in DELAYS}
 groups=collections.defaultdict(list)
 for r in csv.DictReader(open(R/'base/dev_tuning.csv')):
  groups[int(r['delay']),int(r['K'])].append((float(r['loss']),r['arm'],r['config']))
 chosen={}
 for key,rows in groups.items():
  loss,arm,cfg=min(rows);chosen[key]=(arm,tuple(json.loads(cfg)),loss)
 # Verify all choices differ from / match prior frozen configs by chosen arm.
 frozen={(r['delay'],r['K'],r['arm']):tuple(r['cfg']) for r in json.loads((R/'base/FROZEN.json').read_text())}
 for (d,K),(arm,cfg,_) in chosen.items():assert cfg==frozen[d,K,arm] or any(v==cfg for _,a,v in [])
 return models,chosen
class Controllers:
 def __init__(self,models,cfg):
  self.models=models;self.cfg=cfg;self.planners={};self.simples={}
 def get(self,mode,d,K):
  if mode=='plan':
   if d not in self.planners:self.planners[d]=E.Policy('exact',self.models[d])
   return self.planners[d]
  if (d,K) not in self.simples:
   arm,cfg,_=self.cfg[d,K];self.simples[d,K]=E.Policy(arm,self.models[d],cfg)
  return self.simples[d,K]
 def close(self):
  for p in list(self.planners.values())+list(self.simples.values()):p.clear()
def one(seq,p,K,delay):
 rem=K;trace=[]
 for t,row in enumerate(seq):
  j,x=row[:2];b=p.m.prior[x];d=CTX[x][3];elapsed=0;proof=False;used=0;receipts=[]
  while True:
   a=p.choose(len(seq)-t,rem,x,b,d,used,proof)
   if a not in (0,1):break
   assert rem>0 and not used&(1<<a) and not proof
   rem-=1;used|=1<<a;st,delta=E.obs(row,a,delay);receipts.append((a,st,delta));d-=delta;elapsed+=delta
   if st==-1:a='refuse';break
   b=p.update(x,b,a,st,delta);proof=st==1
  assert a!='proceed' or (receipts and receipts[-1][1]==1)
  trace.append((a,tuple(receipts),elapsed,rem))
 # Separate evaluator computes losses from labels only after policy commits actions.
 loss=harm=ordinary=timely=ord_n=urg_n=checks=late=0;remaining=K
 for row,(a,rc,elapsed,k) in zip(seq,trace):
  j,x,ast,adt,est,edt=row;auth,urgent=CL[j];ok=a=='proceed'
  assert remaining-k==len(rc);remaining=k;assert elapsed==sum(v[2] for v in rc)
  assert all((s,dt)==(ast,adt) if ch==0 else (s,dt)==(est,edt*delay) for ch,s,dt in rc)
  assert not ok or rc[-1][1]==1
  bad=int(ok and not auth);o=int(ok and auth and not urgent);u=int(ok and auth and urgent and elapsed+2<=CTX[x][3])
  harm+=bad;ordinary+=o;timely+=u;ord_n+=int(auth and not urgent);urg_n+=int(auth and urgent);late+=int(ok and auth and urgent and not u);checks+=len(rc);loss+=2000*bad+300*(auth and not urgent and not o)+1200*(auth and urgent and not u)+sum(COST[ch] for ch,*_ in rc)
 assert harm==0 and checks<=K
 return (loss,harm,ordinary,timely,ord_n,urg_n,late,checks)
MET=('loss','harm','ordinary','timely','ord_n','urg_n','late','checks')
def seed(split,i,d,H,K):return (2220000 if split=='dev' else 2299000)+i*100003+d*10007+H*503+K*61
def build(split,models,cfg,n):
 fs=make(split);ctrl=Controllers(models,cfg)
 data=[];features=[];simple=[];plan=[];seeds=[];hist_log=[];time_hist=0;exec_times=collections.Counter()
 for i,f in enumerate(fs):
  for d in DELAYS:
   s=time.perf_counter();hist=history(f,i,split,d,models[d]);time_hist+=time.perf_counter()-s;hist_log.append(dict(family=f[0],delay=d,**dict(zip(F[11:],map(float,hist)))))
   for H,K in itertools.product(HORIZONS,BUDGETS):
    eps=make_rows(f,n,H,seed(split,i,d,H,K));ps=ctrl.get('simple',d,K);pp=ctrl.get('plan',d,K)
    for ep,seq in enumerate(eps):
     features.append(get_features(seq,K,H,d,models[d],hist));data.append((i,f[0],d,H,K,ep));s0=time.perf_counter_ns();a=one(seq,ps,K,d);exec_times['simple']+=time.perf_counter_ns()-s0
     s0=time.perf_counter_ns();b=one(seq,pp,K,d);exec_times['plan']+=time.perf_counter_ns()-s0;simple.append(a);plan.append(b)
  print('built',split,f[0],len(data),flush=True)
 ctrl.close()
 return (data,np.asarray(features),np.asarray(simple),np.asarray(plan),hist_log,dict(exec_times),time_hist)
def ridge(X,y,alpha):
 mu=X.mean(axis=0);sd=X.std(axis=0);sd=np.where(sd<1e-9,1.,sd);z=(X-mu)/sd;ym=y.mean()
 beta=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(y-ym))
 return dict(mu=mu.tolist(),sd=sd.tolist(),beta=beta.tolist(),intercept=float(ym),alpha=alpha)
def predict(model,X):
 return (X-np.asarray(model['mu']))/np.asarray(model['sd'])@np.asarray(model['beta'])+model['intercept']
def fit_selector(X,y,g,simple,plan,indices):
 X=X[:,indices];fam=np.unique(g);fold={f:i%6 for i,f in enumerate(fam)};alphas=[];oofs={}
 for alpha in ALPHAS:
  yp=np.zeros(len(y))
  for cv in range(6):
   te=np.array([fold[v]==cv for v in g]);assert set(g[te]).isdisjoint(g[~te])
   yp[te]=predict(ridge(X[~te],y[~te],alpha),X[te])
  mse=float(np.mean((yp-y)**2));alphas.append((mse,alpha));oofs[alpha]=yp
 _,alpha=min(alphas);yp=oofs[alpha]
 opts=[]
 for th in THS:
  choose=yp>th;loss=np.where(choose,plan,simple).mean();opts.append((float(loss),float(choose.mean()),th))
 l,rate,threshold=min(opts);m=ridge(X,y,alpha);m.update(indices=list(map(int,indices)),threshold=None if math.isinf(threshold) else threshold,cv_mse=min(alphas)[0],oof_loss=l,oof_plan_share=rate,threshold_grid=[dict(threshold=None if math.isinf(t) else t,loss=a,plan_share=b) for a,b,t in opts])
 return m,yp
def threshold_val(m):return float('inf') if m['threshold'] is None else m['threshold']
def model_choice(m,X):return predict(m,X[:,m['indices']])>threshold_val(m)
def csvwrite(path,rs):
 with open(path,'w',newline='') as h:
  w=csv.DictWriter(h,list(rs[0]));w.writeheader();w.writerows(rs)
def freeze(models,cfg,dev):
 data,X,S,P,h,exec_t,hist_t=dev;y=(S[:,0]-P[:,0])/100;g=np.asarray([r[0] for r in data]);s=time.perf_counter()
 m,oof=fit_selector(X,y,g,S[:,0]/100,P[:,0]/100,tuple(range(len(F))));ab,aoof=fit_selector(X,y,g,S[:,0]/100,P[:,0]/100,NOHIST)
 const=[]
 for q in SCAR:
  c=X[:,2]<=q;const.append((np.where(c,P[:,0],S[:,0]).mean()/100,c.mean(),q))
 best_const=min(const);fixed='plan' if P[:,0].mean()<S[:,0].mean() else 'simple'
 fit_sec=time.perf_counter()-s
 f=dict(features=F,model=m,ablation=ab,constant_scarcity_threshold=best_const[2],fixed=fixed,base_configs=[dict(delay=d,K=k,arm=a,config=c,dev_loss=l) for (d,k),(a,c,l) in sorted(cfg.items())],dev_families=sorted(set(r[1] for r in data)),dev_episodes=len(data),dev_mean_loss_simple=S[:,0].mean()/100,dev_mean_loss_plan=P[:,0].mean()/100,fit_sec=fit_sec)
 b=json.dumps(f,indent=2,allow_nan=False);(O/'FROZEN.json').write_text(b);(O/'FROZEN.sha256').write_text(hashlib.sha256(b.encode()).hexdigest()+'\n')
 np.savez_compressed(O/'development.npz',features=X,simple=S,plan=P,groups=g,oof=oof,ablation_oof=aoof,conditions=np.asarray(data,dtype=str))
 csvwrite(O/'dev_calibration.csv',h)
 return f
def evaluate_routed(test,freeze,models,cfg):
 data,X,S,P,*_=test
 fs=make('test');routes={};pred={}
 p=freeze['model'];ab=freeze['ablation'];s=time.perf_counter();pred['selector']=predict(p,X[:,p['indices']]);pred['no_history']=predict(ab,X[:,ab['indices']]);pred_sec=time.perf_counter()-s
 routes['selector']=pred['selector']>threshold_val(p);routes['no_history']=pred['no_history']>threshold_val(ab)
 routes['constant']=X[:,2]<=freeze['constant_scarcity_threshold'];routes['fixed']=np.full(len(X),freeze['fixed']=='plan');routes['always_plan']=np.ones(len(X),dtype=bool);routes['always_simple']=np.zeros(len(X),dtype=bool);routes['hindsight']=P[:,0]<S[:,0]
 # Execute committed selector/ablation/constant/fixed strategies on actual entire sequence, not splice. 
 # Always-plan/simple outcomes already executed in build.
 # Predictor itself timed one row at a time for deployment; this includes numpy dot and no future planning; models initially cold.
 outputs={};runtime={};plan_counts={}
 for arm in ('selector','no_history','constant','fixed'):
  ctrl=Controllers(models,cfg);out=[];start=time.perf_counter();decision_ns=0;policy_ns=0;idx=0
  if arm in ('selector','no_history'):
   m=p if arm=='selector' else ab;mu=np.array(m['mu']);sd=np.array(m['sd']);coef=np.array(m['beta']);ii=np.asarray(m['indices']);thr=threshold_val(m)
  for i,f in enumerate(fs):
   for d,H,K in itertools.product(DELAYS,HORIZONS,BUDGETS):
    epseq=make_rows(f,NTEST,H,seed('test',i,d,H,K))
    for ep,seq in enumerate(epseq):
     st=time.perf_counter_ns()
     if arm in ('selector','no_history'):ch=(float(((X[idx,ii]-mu)/sd)@coef)+m['intercept'])>thr
     elif arm=='constant':ch=X[idx,2]<=freeze['constant_scarcity_threshold']
     else:ch=freeze['fixed']=='plan'
     decision_ns+=time.perf_counter_ns()-st;assert ch==routes[arm][idx]
     st=time.perf_counter_ns();v=one(seq,ctrl.get('plan' if ch else 'simple',d,K),K,d);policy_ns+=time.perf_counter_ns()-st
     assert tuple(v)==tuple((P if ch else S)[idx]);out.append(v);idx+=1
  ctrl.close();outputs[arm]=np.asarray(out);runtime[arm]=dict(route_ns=decision_ns,policy_ns=policy_ns,wall_sec=time.perf_counter()-start);plan_counts[arm]=int(routes[arm].sum())
  print('executed',arm,plan_counts[arm],runtime[arm],flush=True)
 outputs['always_plan']=P;outputs['always_simple']=S;outputs['hindsight']=np.where(routes['hindsight'][:,None],P,S)
 return outputs,routes,pred,runtime,pred_sec
def summarize(test,fr,outputs,routes,pred,runtime,dev_runtime,test_runtime):
 data,X,S,P,h,exec_t,hist_t=test;y=(S[:,0]-P[:,0])/100;groups=np.array([r[0] for r in data]);family_names=sorted(set(r[1] for r in data));fs=make('test')
 arms=('always_simple','always_plan','fixed','constant','selector','no_history','hindsight')
 def metrics(out,ix):
  v=out[ix];tot=v.sum(axis=0);return dict(mean_loss=tot[0]/len(v)/100,harm=int(tot[1]),ordinary_rate=tot[2]/tot[4],timely_rate=tot[3]/tot[5],ordinary=int(tot[2]),ordinary_n=int(tot[4]),timely=int(tot[3]),urgent_n=int(tot[5]),checks=int(tot[7]))
 rows=[];ix_all=np.arange(len(X));conditions=collections.defaultdict(list);fams=collections.defaultdict(list)
 for i,r in enumerate(data):conditions[r[1:5]].append(i);fams[r[1]].append(i)
 for cond,ix in conditions.items():
  for a in arms:rows.append(dict(family=cond[0],delay=cond[1],H=cond[2],K=cond[3],arm=a,plan_rate=float(routes[a][ix].mean()),**metrics(outputs[a],ix)))
 csvwrite(O/'all_conditions.csv',rows)
 family_rows=[]
 for f,ix in fams.items():
  for a in arms:family_rows.append(dict(family=f,arm=a,plan_rate=float(routes[a][ix].mean()),**metrics(outputs[a],ix)))
 csvwrite(O/'family_results.csv',family_rows);csvwrite(O/'test_calibration.csv',h)
 metrics_all={a:dict(plan_rate=float(routes[a].mean()),regret_to_hindsight=float((outputs[a][:,0]-outputs['hindsight'][:,0]).mean()/100),**metrics(outputs[a],ix_all)) for a in arms}
 qual={};non=y!=0
 for a,yhat in pred.items():
  fm=np.array([y[fams[f]].mean() for f in fams]);fp=np.array([yhat[fams[f]].mean() for f in fams])
  qual[a]=dict(MAE=float(np.mean(np.abs(y-yhat))),RMSE=float(np.sqrt(np.mean((y-yhat)**2))),bias=float(np.mean(yhat-y)),non_tie_episodes=int(non.sum()),sign_accuracy=float(np.mean((y[non]>0)==(yhat[non]>0))),corr=float(np.corrcoef(y,yhat)[0,1]),family_mean_sign_correct=int(np.sum((fm>0)==(fp>0))),families=len(fm),family_mean_corr=float(np.corrcoef(fm,fp)[0,1]))
 # Two-stage bootstrap (family resampling then episodes within selected families), and within-fixed-family sensitivity.
 rng=np.random.default_rng(22881);B=4000;cis={}
 for comparator in ('always_simple','always_plan','fixed','constant','no_history'):
  dif=(outputs[comparator][:,0]-outputs['selector'][:,0])/100;by=[dif[ix] for ix in fams.values()];n=len(by[0]);assert all(len(x)==n for x in by)
  # Vectorized per-family bootstraps; outer replicate chooses family indices with replacement.
  bank=np.array([np.array(x)[rng.integers(0,n,size=(B,n))].mean(axis=1) for x in by]);fi=rng.integers(0,len(by),size=(B,len(by)));selected=bank[fi,np.arange(B)[:,None]].mean(axis=1)
  cis[comparator]=dict(advantage=float(dif.mean()),fixed_family_ci=np.quantile(bank.mean(axis=0),[.025,.975]).tolist(),family_episode_ci=np.quantile(selected,[.025,.975]).tolist(),positive_families=int(sum(x.mean()>0 for x in by)),families=len(by))
 family_adv=[dict(family=f,mean_advantage=float(y[ix].mean()),predicted_advantage=float(pred['selector'][ix].mean()),selector_adoption=float(routes['selector'][ix].mean()),selector_gain_vs_simple=float((S[ix,0]-outputs['selector'][ix,0]).mean()/100),selector_gain_vs_plan=float((P[ix,0]-outputs['selector'][ix,0]).mean()/100)) for f,ix in fams.items()]
 csvwrite(O/'family_advantage.csv',family_adv)
 np.savez_compressed(O/'final_paired_episodes.npz',conditions=np.asarray(data,dtype=str),features=X,**{a+'_outcomes':out for a,out in outputs.items()},**{a+'_choice':v for a,v in routes.items()},**{a+'_prediction':v for a,v in pred.items()})
 # JSON sufficient to independently aggregate everything without model fits.
 result=dict(test_families=len(fams),family_conditions=len(conditions),test_episodes=len(data),unique_turns=sum(r[3] for r in data),potential_decisions=2*sum(r[3] for r in data),selected_replays_decisions=4*sum(r[3] for r in data),train_episodes=fr['dev_episodes'],train_families=len(fr['dev_families']),feature_names=F,threshold=fr['model']['threshold'],alpha=fr['model']['alpha'],selected_features=fr['model']['indices'],constant_threshold=fr['constant_scarcity_threshold'],fixed=fr['fixed'],frozen_sha=(O/'FROZEN.sha256').read_text().strip(),metrics=metrics_all,prediction=qual,paired_uncertainty=cis,planner_wins_cells=int(sum((S[ix,0]-P[ix,0]).mean()>0 for ix in conditions.values())),planner_loses_cells=int(sum((S[ix,0]-P[ix,0]).mean()<0 for ix in conditions.values())),planner_ties_cells=int(sum((S[ix,0]-P[ix,0]).mean()==0 for ix in conditions.values())),family_advantages=family_adv,execution_seconds=runtime,always_policy_ns=exec_t,calibration_feature_seconds=hist_t,fit_selector_seconds=fr['fit_sec'],all_replays_match_potential=True)
 (O/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ('family_advantages',)},indent=2))
def main():
 # hash inputs and protocol before any generator call.
 manifest={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (R/'PROTOCOL.md',R/'families.py',R/'experiment.py',R/'base/e21_base.py',R/'base/config.py',R/'base/dev_tuning.csv',R/'base/FROZEN.json')}
 (O/'INPUT_SHA.json').write_text(json.dumps(manifest,indent=2))
 models,cfg=baseline_freeze();print('base frozen',cfg,flush=True)
 dev=build('dev',models,cfg,NDEV);fr=freeze(models,cfg,dev);print('selector frozen',fr['model']['alpha'],fr['model']['threshold'],fr['constant_scarcity_threshold'],fr['fixed'],flush=True)
 test=build('test',models,cfg,NTEST);out,route,pred,rt,ps=evaluate_routed(test,fr,models,cfg);summarize(test,fr,out,route,pred,rt,dev[-2],test[-2])
if __name__=='__main__':main()
