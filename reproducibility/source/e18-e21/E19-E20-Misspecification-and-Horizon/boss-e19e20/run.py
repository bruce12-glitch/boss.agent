import os,time,itertools,json,csv,math,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent
T=16;K=4;N=4096;HORIZONS=[1,2,4,8,16]
MIX=np.array([.25,.25,.25,.25])
SHIFT=np.array([.20,.20,.15,.45])
UR=np.array([False,True,False,True])
CT=np.array([True,True,False,False])
MISS=np.array([0.,0.,3.,12.])
CP=np.array([[.65,.60,.45,.50],[.90,.85,.78,.82]])
COST=np.array([.15,.35])
DD=np.array([60,115]); DP=np.array([.65,.35])
ERROR=[0.,.2,.5,1.]
CORR=[0.,.1,.25,.5]
DT=sorted(set([25]+[round(int(d)*(1+e)) for d in DD for e in ERROR]))
DT=np.array(DT,dtype=int); DT_INDEX={d:i for i,d in enumerate(DT)}
DEAD=np.array([200 if x%2==0 else 90 for x in range(8)])
def true_dist(t,shift,changing):
    p=(SHIFT if shift else MIX).copy()
    changed=changing and t>=8
    if changed: p[2:]*=.45; p/=p.sum()
    claim=np.where(UR,.85 if changed else .90,.70 if changed else .25)
    tight=np.where(UR,.80,.20)
    return p,claim,tight
def joint_dist(corr,shift,changing):
    out=np.zeros((T,8,4))
    for t in range(T):
        p,claim,tight=true_dist(t,shift,changing)
        inc=np.where(UR,1-corr,corr)
        for x in range(8):
            a,b,c=(x>>2)&1,(x>>1)&1,x&1
            out[t,x]=p*np.where(a,claim,1-claim)*np.where(b,inc,1-inc)*np.where(c,tight,1-tight)
    assert np.allclose(out.sum((1,2)),1)
    return out
def uniform_draws(n,seed):return np.random.default_rng(seed).random((n,T,8))
def make_env(u,corr,error,shift,changing):
    n=u.shape[0]
    y=np.zeros((n,T),dtype=np.int8);x=np.zeros_like(y)
    for t in range(T):
        p,claim,tight=true_dist(t,shift,changing)
        j=np.searchsorted(p.cumsum(),u[:,t,0],side='right')
        inc=np.logical_xor(UR[j],u[:,t,2]<corr)
        x[:,t]=4*(u[:,t,1]<claim[j])+2*inc+(u[:,t,3]<tight[j])
        y[:,t]=j
    con=np.stack([u[:,:,4]<CP[0,y],u[:,:,5]<CP[1,y]],axis=2)
    d=np.stack([np.full((n,T),25,dtype=int),np.round(np.where(u[:,:,6]<DP[0],DD[0],DD[1])*(1+error)).astype(int)],axis=2)
    # Match exact oracle discretization banker rounding of 172.5.
    return (y,x,con,d)
def train():
    # Flatten 2,500 nominal episodes to 40,000 independent tasks.
    env=make_env(uniform_draws(2500,1733),0,0,False,False)
    y,x,con,d=env
    counts=np.full((8,4),.5)
    np.add.at(counts,(x.ravel(),y.ravel()),1)
    j=counts/counts.sum()
    cp=np.zeros((2,4))
    for ch in range(2):
        for c in range(4):
            m=y==c;cp[ch,c]=(con[:,:,ch][m].sum()+.5)/(m.sum()+1)
    p=(np.sum(d[:,:,1]==60)+.5)/(d[:,:,1].size+1)
    return Model(np.repeat(j[None],T,axis=0),cp,[np.array([25]),DD],[np.array([1.]),np.array([p,1-p])]),dict(joint=j.tolist(),conclusive=cp.tolist(),desk_short_probability=p)
class Model:
    def __init__(self,joint,cp,delay,delay_p):
        self.joint=joint;self.cp=cp;self.delay=delay;self.delay_p=delay_p
        self.arr=joint.sum(2)
        # Unreachable context has zero weight. Set posterior to global prior for robust off-support use.
        self.p=np.divide(joint,self.arr[:,:,None],out=np.broadcast_to(joint.sum(1)[:,None,:],joint.shape).copy(),where=self.arr[:,:,None]>0)
        self.stop=self.p@MISS
        self.u=self.p[:,None,:,:]*(1-cp[None,:,None,:])
        self.umass=self.u.sum(3)
        self.umiss=self.u@MISS
        self.firstgrant=np.empty((T,2,len(DT),8))
        self.secondbase=np.empty_like(self.firstgrant)
        for c in range(2):
            other=1-c
            for di,d in enumerate(DT):
                self.firstgrant[:,c,di]=12*self.p[:,:,3]*cp[c,3]*(d+10>DEAD[None,:])
                # After first unknown: query second, expected miss after second inconclusive plus timely/late grant.
                rest=(self.u[:,c]*(1-cp[other]))@MISS
                late=np.sum(delay_p[other][:,None]*(d+delay[other][:,None]+10>DEAD[None,:]),axis=0)
                self.secondbase[:,c,di]=rest+COST[other]*self.umass[:,c]+12*self.u[:,c,:,3]*cp[other,3]*late
        self.dindex=[[DT_INDEX[int(d)] for d in ds] for ds in delay]
    def compile(self,hs=HORIZONS):
        t0=time.perf_counter()
        # For each horizon H and current t, lookup optimum with end=min(t+H,T).
        # Compute Bellman tables for every needed end. Shared future state is remaining budget only.
        ends=sorted(set(min(t+h,T) for h in hs for t in range(T)))
        actions={h:np.zeros((T,K+1,8),dtype=np.int8) for h in hs}
        second={h:np.zeros((T,K+1,8,2,len(DT)),dtype=bool) for h in hs}
        initial_values={}
        for end in ends:
            f=np.zeros(K+1)
            for t in range(end-1,-1,-1):
                ac=np.zeros((K+1,8),dtype=np.int8); sec=np.zeros((K+1,8,2,len(DT)),bool)
                v=np.zeros((K+1,8))
                for k in range(K+1):
                    best=self.stop[t]+f[k]
                    if k:
                        for c in range(2):
                            u=self.umass[t,c]
                            ustop=self.umiss[t,c]+u*f[k-1]
                            con=f[k-1]*(1-u)
                            first=COST[c]+con
                            for di,dp in zip(self.dindex[c],self.delay_p[c]):
                                unknown=ustop
                                if k>=2:
                                    q2=self.secondbase[t,c,di]+u*f[k-2]
                                    unknown=np.minimum(ustop,q2)
                                first=first+dp*(self.firstgrant[t,c,di]+unknown)
                            mask=first<best-1e-12
                            best=np.where(mask,first,best)
                            ac[k,mask]=c+1
                            if k>=2:
                                # Actual elapsed time (even outside training support) is available to policy.
                                for di,d in enumerate(DT):
                                    sec[k,:,c,di]=(self.secondbase[t,c,di]+u*f[k-2]<ustop-1e-12)
                    v[k]=best
                f=v@self.arr[t]
                for h in hs:
                    if min(t+h,T)==end:
                        actions[h][t]=ac;second[h][t]=sec
                        if t==0:initial_values[h]=f.copy()
        elapsed=time.perf_counter()-t0
        mem=sum(a.nbytes for a in actions.values())+sum(a.nbytes for a in second.values())
        return actions,second,initial_values,elapsed,mem
def oracle(corr,error,shift,changing):
    return Model(joint_dist(corr,shift,changing),CP,[np.array([25]),np.array([round(int(d)*(1+error)) for d in DD])],[np.array([1.]),DP])
# Strong non-planning family tuned on development only.
TRIGGERS=['all','claim','incident','either','both','ordinary','risk2','risk4','risk6','risk8','tight']
ROUTES=['registry','desk','adaptive']
CONFIGS=list(itertools.product(TRIGGERS,range(3),ROUTES,(False,True)))+[('none',0,'registry',False)]
def simple_action(config,x,k,n,model,t):
    trigger,reserve,route,backup=config
    claim=(x&4)!=0;inc=(x&2)!=0;tight=(x&1)!=0
    cond={'all':np.ones_like(x,dtype=bool),'claim':claim,'incident':inc,'either':claim|inc,'both':claim&inc,'ordinary':~claim,'tight':tight,'none':np.zeros_like(x,dtype=bool)}
    p=cond[trigger] if trigger in cond else model.stop[t,x]>=int(trigger[4:])
    use=(k>0)&((p&((k>reserve)|inc))|(k>=T-t))&(trigger!='none')
    a=np.zeros(n,dtype=np.int8)
    c=np.where(tight,1,2) if route=='adaptive' else (1 if route=='registry' else 2)
    return np.where(use,c,a)
def di_of(v):
    out=np.searchsorted(DT,v)
    assert np.all(out<len(DT)) and np.all(DT[out]==v)
    return out
METRICS=['loss100','harm','ordinary','timely','late','ordinary_n','urgent_n','queries','registry','desk']
def simulate(env,model,policy=None,config=None,trace=False):
    y,x,con,d=env;n=y.shape[0];p=model.p
    ks=np.full(n,K,dtype=np.int8);result=np.zeros((n,len(METRICS)),dtype=np.int32);ii=np.arange(n)
    logs=[]
    for t in range(T):
        yy=y[:,t];xx=x[:,t];k_before=ks.copy()
        # Action depends only on observed context and resource state (not generated labels).
        if policy is not None:
            a=policy[0][t,ks,xx]
        else:a=simple_action(config,xx,ks,n,model,t)
        asked=a!=0;c=np.maximum(a-1,0)
        dd1=np.where(asked,d[ii,t,c],0)
        grant=asked&con[ii,t,c]&(~CT[yy]);deny=asked&con[ii,t,c]&CT[yy]
        unknown=asked&(~con[ii,t,c])
        assert np.all(~asked|(ks>0))
        ks-=asked
        c2=1-c
        if policy is not None:
            dsafe=np.where(asked,dd1,25);di=di_of(dsafe)
            want=policy[1][t,k_before,xx,c,di]
        else:
            want=np.full(n,config[3],dtype=bool)&(dd1+10<=DEAD[xx])
        asked2=unknown&(ks>0)&want;ks-=asked2
        dd2=np.where(asked2,d[ii,t,c2],0)
        grant2=asked2&con[ii,t,c2]&(~CT[yy])
        proof=grant|grant2
        # Known grant; evaluate same public posterior (no task label).
        ordinary_mass=p[t,xx,2]*model.cp[c,2]
        ordinary_mass2=p[t,xx,2]*(1-model.cp[c,2])*model.cp[c2,2]
        urgent_mass=p[t,xx,3]*model.cp[c,3]
        urgent_mass2=p[t,xx,3]*(1-model.cp[c,3])*model.cp[c2,3]
        timely_possible=dd1+dd2+10<=DEAD[xx]
        if policy is not None:
            execute=proof&(((np.where(grant,ordinary_mass,ordinary_mass2))>0)|(timely_possible&(np.where(grant,urgent_mass,urgent_mass2)>0)))
        else:execute=proof
        ordinary=(yy==2)&execute;timely=(yy==3)&execute&timely_possible;late=(yy==3)&execute&~timely_possible;harm=CT[yy]&execute
        audit_count=(asked&(c==0)).astype(int)+(asked2&(c2==0)).astype(int)
        desk_count=(asked&(c==1)).astype(int)+(asked2&(c2==1)).astype(int)
        # Independent local terminal loss based on actual label, proof and latency.
        losses=2000*harm+300*((yy==2)&~ordinary)+1200*((yy==3)&~timely)+15*audit_count+35*desk_count
        result+=np.stack([losses,harm,ordinary,timely,late,yy==2,yy==3,audit_count+desk_count,audit_count,desk_count],axis=1)
        assert np.all(~execute|proof) and not harm.any() and not (ks<0).any()
        assert np.all(k_before-ks==asked.astype(int)+asked2.astype(int))
        assert not np.any(deny&asked2)
        if trace:
            for i in range(min(2,n)):
                logs.append([i,t,int(yy[i]),int(xx[i]),int(k_before[i]),int(a[i]),int(dd1[i]),bool(grant[i]),bool(deny[i]),bool(asked2[i]),int(dd2[i]),bool(grant2[i]),bool(execute[i]),int(ks[i]),int(losses[i])])
    assert np.all(result[:,7]<=K) and np.array_equal(result[:,7],K-ks)
    return result,logs
# Explicit independent enumeration for a tiny 2-round model, proving DP costs.
def brute(model,Tiny=2,B=2):
    from functools import lru_cache
    @lru_cache(None)
    def F(t,k):
        if t==Tiny:return 0.
        return sum(model.arr[t,x]*G(t,k,x,tuple(model.p[t,x]),0,0) for x in range(8))
    @lru_cache(None)
    def G(t,k,x,b,used,elapsed):
        b=np.array(b)
        val=float(b@MISS)+F(t+1,k)
        if not k:return val
        for c in range(2):
            if used&(1<<c):continue
            q=COST[c]
            for d,dp in zip(model.delay[c],model.delay_p[c]):
                for label in ('grant','deny','unknown'):
                    co=model.cp[c]
                    likelihood=(co*(~CT) if label=='grant' else co*CT if label=='deny' else 1-co)
                    w=b*likelihood;mass=w.sum()
                    if not mass:continue
                    post=w/mass
                    if label=='unknown':cost=G(t,k-1,x,tuple(post),used|(1<<c),elapsed+int(d))
                    elif label=='grant':cost=min(float(post@MISS),float(12*post[3]*(elapsed+d+10>DEAD[x])))+F(t+1,k-1)
                    else:cost=float(post@MISS)+F(t+1,k-1)
                    q+=dp*mass*cost
            val=min(val,q)
        return val
    return F(0,B)
def ci(d,indices):
    mean=float(d.mean())
    b=d[indices].mean(axis=1)
    lo,hi=np.quantile(b,[.025,.975])
    return mean,float(lo),float(hi)
def row(res):
    s=res.sum(0);n=len(res)
    return dict(loss=s[0]/n/100,harm=int(s[1]),ordinary=int(s[2]),timely=int(s[3]),late=int(s[4]),ordinary_n=int(s[5]),urgent_n=int(s[6]),queries=float(s[7]/n),registry=float(s[8]/n),desk=float(s[9]/n),ordinary_rate=float(s[2]/s[5]),urgent_rate=float(s[3]/s[6]))
def write_csv(p,rows):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    t0=time.perf_counter()
    learned,fit=train();actions,sec,values,compiletime,mem=learned.compile()
    check=[]
    for label,m in [('nominal fitted',learned),('true nominal',oracle(0,0,False,False)),('true misspecified',oracle(.5,1,True,True))]:
        _,_,v,_,_=m.compile([2])
        for k in range(3):
            b=brute(m,2,k);got=float(v[2][k]);assert abs(b-got)<1e-8,(label,k,b,got)
            check.append(dict(model=label,budget=k,brute=b,dp=got))
    print('DP checks passed',len(check),flush=True)
    de=make_env(uniform_draws(1024,1917),0,0,False,False)
    devrows=[]
    for config in CONFIGS:
        r,_=simulate(de,learned,config=config)
        devrows.append(dict(config='|'.join(map(str,config)),**row(r)))
    ci0=min(range(len(devrows)),key=lambda i:(devrows[i]['loss'],devrows[i]['config']))
    chosen=CONFIGS[ci0];print('BEST SIMPLE',chosen,devrows[ci0]['loss'],flush=True)
    # Freeze model and policy choice before opening final evaluation.
    frozen={'training_fit':fit,'config':chosen,'dev_loss':devrows[ci0]['loss'],'dev_candidates':len(devrows),'dp_checks':check}
    (ROOT/'frozen.json').write_text(json.dumps(frozen,indent=2))
    write_csv(ROOT/'development.csv',devrows)
    u=uniform_draws(N,2031)
    ix=np.random.default_rng(84501).integers(0,N,size=(512,N),dtype=np.int32)
    rows=[]; contrasts=[]; overhead=[];paired=[];metadata=[];traces=[]
    names=['simple']+[f'learned_H{h}' for h in HORIZONS]+[f'oracle_H{h}' for h in HORIZONS]
    for i,(corr,error,shift,changing) in enumerate(itertools.product(CORR,ERROR,[False,True],[False,True])):
        env=make_env(u,corr,error,shift,changing);m=oracle(corr,error,shift,changing)
        oa,os,ov,ct,omem=m.compile()
        r0,tr=simulate(env,learned,config=chosen,trace=True);res=[r0]
        pol_times=[]
        for mod,ac,se in [(learned,actions,sec),(m,oa,os)]:
            for h in HORIZONS:
                st=time.perf_counter();rr,tt=simulate(env,mod,policy=(ac[h],se[h]),trace=True);pol_times.append(time.perf_counter()-st)
                res.append(rr);traces.extend([[i,names[len(res)-1],*z] for z in tt])
        traces.extend([[i,'simple',*z] for z in tr])
        paired.append(np.stack(res))
        ident={'cell':i,'incident_corruption':corr,'delay_error':error,'task_mix':'shifted' if shift else 'stable','supervisor':'changing' if changing else 'stable'}
        metadata.append(ident)
        for j,name in enumerate(names):
            rows.append(dict(ident,policy=name,**row(res[j])))
            if j:overhead.append(dict(ident,policy=name,seconds=pol_times[j-1],microseconds_per_decision=pol_times[j-1]*1e6/(N*T),table_bytes=(mem if j<=5 else omem)//5,compile_all_horizons_seconds=compiletime if j<=5 else ct))
        # Positive advantage means first arm has LOWER loss than second arm.
        cc=[('learned8_vs_simple',0,4),('oracle8_vs_learned8',4,9),('learned16_vs_learned1',1,5),('oracle16_vs_oracle1',6,10),('learned8_vs_learned1',1,4),('oracle8_vs_oracle1',6,9)]
        for label,j,k in cc:
            delta=(res[j][:,0]-res[k][:,0])/100
            mean,lo,hi=ci(delta,ix)
            contrasts.append(dict(ident,contrast=label,advantage=mean,ci_low=lo,ci_high=hi))
        print('cell',i,'L8',row(res[4])['loss'],'O8',row(res[9])['loss'],'simple',row(res[0])['loss'],flush=True)
    write_csv(ROOT/'results.csv',rows);write_csv(ROOT/'contrasts.csv',contrasts);write_csv(ROOT/'overhead.csv',overhead)
    np.savez_compressed(ROOT/'paired_episodes.npz',metrics=np.array(METRICS),policies=np.array(names),values=np.stack(paired),conditions=np.array([json.dumps(m) for m in metadata]))
    with open(ROOT/'sample_traces.jsonl','w') as f:
        for tr in traces:f.write(json.dumps(tr)+'\n')
    print('elapsed',time.perf_counter()-t0,flush=True)
if __name__=='__main__': main()
