"""E27: exact finite macro kernels, value/optimal-regret integration, budget-aware certificates.
Requires only Python/NumPy plus included, frozen E19 reference. No new random sampling.
"""
import csv,json,hashlib,itertools,time,math,sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import e19_reference as ref
ROOT=Path(__file__).resolve().parent
T,K=ref.T,ref.K
HS=ref.HORIZONS
ALLH=list(range(1,T+1))
D=np.array(ref.DT);ND=len(D)
X,Y,CA,CD,DI=np.indices((8,4,2,2,ND)).reshape(5,-1)
AZ=np.arange(len(X))
AD=25; DD=D[DI]
PROOF_MASK=np.array([0,0,1,1])
EPS=1e-8
def weights(m):
    """P_t(X,Y, potential audit conclusive, desk conclusive, desk duration)."""
    q=np.zeros(ND)
    for d,p in zip(m.delay[1],m.delay_p[1]):q[ref.DT_INDEX[int(d)]]=p
    w=(m.joint[:,:,:,None,None,None]*
       np.stack([1-m.cp[0],m.cp[0]],axis=1)[None,None,:,:,None,None]*
       np.stack([1-m.cp[1],m.cp[1]],axis=1)[None,None,:,None,:,None]*
       q[None,None,None,None,None,:])
    assert np.allclose(w.sum((1,2,3,4,5)),1)
    return w

def split_conclusive(y):
    return [('grant',y*PROOF_MASK),('deny',y*(1-PROOF_MASK))]
def branches(w):
    """Exact branch class masses for maximal allowed observation tree.
    Branch list (channel,d1, fixed grant/deny class masses, unknown class masses,
    list (second elapsed, status, class masses)).
    Every mass retains t and public context axes."""
    out=[]
    y=w[:,:,:,1,:,:].sum((3,4))
    u=w[:,:,:,0,:,:].sum((3,4))
    follow=[]
    for j,d in enumerate(D):
        follow += [(AD+int(d),st,z) for st,z in split_conclusive(w[:,:,:,0,1,j])]
        follow.append((AD+int(d),'unknown',w[:,:,:,0,0,j]))
    out.append((0,AD,split_conclusive(y),u,follow))
    for j,d in enumerate(D):
        y=w[:,:,:,:,1,j].sum(3);u=w[:,:,:,:,0,j].sum(3)
        follow=[(int(d)+AD,st,z) for st,z in split_conclusive(w[:,:,:,1,0,j])]
        follow.append((int(d)+AD,'unknown',w[:,:,:,0,0,j]))
        out.append((1,int(d),split_conclusive(y),u,follow))
    return dict(stop=w.sum((3,4,5)),b=out)

class Tree:
    """Exact maximum of signed expectation g(P)-g(Q) + offsets(P,Q,q).
    For objective gain, g=avoided loss minus query cost; for loss, g=missed loss+checks.
    One macro action consists of arbitrary legal deterministic contingent choices.
    """
    def __init__(self,bp,bq,objective):
        self.bp=bp;self.bq=bq;self.objective=objective
        S=bp['stop'].shape[:2]
        self.stop=np.zeros(S+(3,));self.fixed=np.zeros(S+(2,3))
        # columns base, P mass, Q mass. Unknown branch final q=1 vs q=2.
        self.skip=np.zeros(S+(2,ND,3));self.ask=np.zeros(S+(2,ND,3))
        def leaf(p,q,cost,elapsed,proof):
            diff=p-q;pm=p.sum(2);qm=q.sum(2)
            if objective=='gain':base=-cost*(pm-qm);sign=1
            elif objective=='loss':base=diff@ref.MISS+cost*(pm-qm);sign=-1
            else:raise ValueError(objective)
            if proof:
                benefit=3*diff[:,:,2]+12*diff[:,:,3]*(int(elapsed)+10<=ref.DEAD[None,:])
                base=base+np.maximum(0,sign*benefit)
            return np.stack([base,pm,qm],axis=-1)
        self.stop=leaf(bp['stop'],bq['stop'],0,0,False)
        for (c,d,ff,up,fup),(c2,d2,gg,uq,fuq) in zip(bp['b'],bq['b']):
            assert c==c2 and d==d2;j=ref.DT_INDEX[d]
            for (st,p),(st2,q) in zip(ff,gg):
                assert st==st2
                self.fixed[:,:,c] += leaf(p,q,ref.COST[c],d,st=='grant')
            self.skip[:,:,c,j]=leaf(up,uq,ref.COST[c],d,False)
            for (el,st,p),(el2,st2,q) in zip(fup,fuq):
                assert el==el2 and st==st2
                self.ask[:,:,c,j]+=leaf(p,q,ref.COST.sum(),el,st=='grant')
            assert np.allclose(self.skip[:,:,c,j,1:],self.ask[:,:,c,j,1:])
    def max(self,t,k,fp=None,fq=None):
        # fp/fq are arrays B×3 of continuation offsets indexed by number of spent checks.
        if fp is None:fp=np.zeros((1,3))
        if fq is None:fq=np.zeros((1,3))
        fp=np.atleast_2d(fp);fq=np.atleast_2d(fq)
        assert fp.shape==fq.shape and fp.shape[1]==3
        def adj(arr,q):
            # shape B × X × route × delay or subset
            shape=(len(fp),)+(1,)*(arr.ndim-1)
            return arr[None,...,0]+fp[:,q].reshape(shape)*arr[None,...,1]+fq[:,q].reshape(shape)*arr[None,...,2]
        stop=adj(self.stop[t],0)
        if k==0:return stop.sum(1)
        fixed=adj(self.fixed[t],1)
        ustop=adj(self.skip[t],1)
        u=np.maximum(ustop,adj(self.ask[t],2)) if k>=2 else ustop
        routes=fixed+u.sum(-1)
        return np.maximum(stop,routes.max(-1)).sum(1)

def transcript_tv(bp,bq):
    """Uniform actual TV of public transcript and resulting remaining k (deterministic from trace).
    Relative to a fixed macro rule; maximum over the same rule tree.
    """
    d0=np.abs((bp['stop']-bq['stop']).sum(2))
    db=np.zeros(d0.shape+(2,))
    db2=np.zeros_like(db)
    for (c,d,ff,up,fup),(c2,d2,gg,uq,fuq) in zip(bp['b'],bq['b']):
        assert c==c2 and d==d2
        fixed=sum(np.abs((p-q).sum(2)) for (_,p),(_,q) in zip(ff,gg))
        unknown=np.abs((up-uq).sum(2))
        follow=sum(np.abs((p-q).sum(2)) for (_,_,p),(_,_,q) in zip(fup,fuq))
        assert np.all(follow+EPS>=unknown)
        db[:,:,c]+=fixed+unknown
        db2[:,:,c]+=fixed+follow
    vals=np.stack([d0,np.maximum(d0,db.max(2)),np.maximum(d0,db2.max(2))],2).sum(1)*.5
    return vals[:,[0,1,2,2,2]]

def evaluate_policy_steps(model,comp,pgen):
    """Independent atom scorer; all h,t,k values; output expected one-stage loss and next-budget transition.
    The action/execution semantics match simulate but no hidden labels enter decision table.
    """
    actions,second,_,_,_=comp
    P=pgen.reshape(T,-1)
    l=np.zeros((T,T,K+1));pr=np.zeros((T,T,K+1,3))
    for t in range(T):
        ac=np.stack([actions[h][t] for h in ALLH]) # h,k,x
        se=np.stack([second[h][t] for h in ALLH]) # h,k,x,ch,delay
        # all horizon × budget × atom branches
        a=ac[:,:,X];c=np.maximum(a-1,0)
        asked=a!=0
        d1=np.where(asked,np.where(c==0,AD,DD),0);con1=np.where(c==0,CA,CD).astype(bool)
        grant=asked&con1&(Y>=2);unk=asked&(~con1)
        dind=np.searchsorted(D,np.where(asked,d1,AD))
        want=se[np.arange(T)[:,None,None],np.arange(K+1)[None,:,None],X[None,None,:],c,dind]
        asked2=unk&(np.arange(K+1)[None,:,None]>=2)&want
        c2=1-c;d2=np.where(asked2,np.where(c2==0,AD,DD),0)
        con2=np.where(c2==0,CA,CD).astype(bool);grant2=asked2&con2&(Y>=2)
        proof=grant|grant2;totalq=asked.astype(np.int8)+asked2.astype(np.int8)
        # Exact public execution rule in ref.simulate: feasibility under the policy model's posterior.
        p=model.p[t]
        om1=p[X,2]*model.cp[c,2];om2=p[X,2]*(1-model.cp[c,2])*model.cp[c2,2]
        um1=p[X,3]*model.cp[c,3];um2=p[X,3]*(1-model.cp[c,3])*model.cp[c2,3]
        timely=d1+d2+10<=ref.DEAD[X]
        ex=proof&((np.where(grant,om1,om2)>0)|(timely&(np.where(grant,um1,um2)>0)))
        assert np.all(~ex|(Y>=2))
        reward=3*((Y==2)&ex)+12*((Y==3)&ex&timely)
        cost=ref.COST[c]*asked+ref.COST[c2]*asked2
        loss=ref.MISS[Y]-reward+cost
        assert np.all(totalq<=np.arange(K+1)[None,:,None])
        l[t]=np.sum(loss*P[t],axis=-1)
        for q in range(3):pr[t,:,:,q]=np.sum((totalq==q)*P[t],axis=-1)
    assert np.allclose(pr.sum(3),1)
    return l,pr

def continuation(steps,H,rolling=False):
    """Backward integrate true expected cost; rolling H covers T stages; otherwise exactly H stages."""
    l,p=steps
    end=T if rolling else H
    v=np.zeros(K+1)
    for t in range(end-1,-1,-1):
        hh=H if rolling else H-t
        q=np.zeros(K+1)
        for k in range(K+1):q[k]=l[t,hh-1,k]+sum(p[t,hh-1,k,i]*v[k-i] for i in range(min(k,2)+1))
        v=q
    return float(v[K])

def zeros_branches(w):
    return branches(np.zeros_like(w))
def offsets(v,k):
    return np.array([v[max(k-i,0)] for i in range(3)])
def gains_range(bp,bz,H):
    """Exact min/max model gain over Markov macro policies."""
    mx=Tree(bp,bz,'gain');mn=Tree(bz,bp,'gain')
    U=np.zeros((H+1,K+1));L=np.zeros_like(U)
    for t in range(H-1,-1,-1):
        for k in range(1,K+1):
            up=offsets(U[t+1],k)[None,:];lo=offsets(L[t+1],k)[None,:]
            U[t,k]=mx.max(t,k,up,np.zeros_like(up))[0]
            L[t,k]=-mn.max(t,k,np.zeros_like(lo),-lo)[0]
    return L,U

def directional(tre,Lp,Up,Lq,Uq,H):
    """D^+ bounds G_P^pi-G_Q^pi for any common Markov macro policy.
    Envelope recursion maximizes signed current gain + P-weighted D_next + endpoint
    choices for Q's future value. Both models' current transcript distributions implicit.
    """
    dp=np.zeros((H+1,K+1))
    for t in range(H-1,-1,-1):
        for k in range(1,K+1):
            l=offsets(Lq[t+1],k);u=offsets(Uq[t+1],k);dr=offsets(dp[t+1],k)
            # q>k impossible, endpoint duplicates harmless.
            z=np.array(list(itertools.product(*zip(l,u))))
            d=float(tre.max(t,k,z+dr[None,:],-z).max())
            span=Up[t,k]-Lq[t,k] # exact possible gain ranges
            dp[t,k]=max(0,min(d,span))
    return dp

def tiny_verify():
    """Exact Fraction brute enumerate all deterministic legal action trees for one context,
    independently enumerate transcript distribution and expected losses.
    """
    # Use one tight context x=1; both models have two possible desk durations 60,115.
    # Rational exogenous laws, nontrivial differences in classes, conclusive and delay.
    clsP=[F(1,10),F(1,5),F(3,10),F(2,5)];clsQ=[F(1,4)]*4
    ap=[F(1,2),F(1,3),F(3,4),F(2,3)];aq=[F(3,5),F(1,2),F(1,2),F(3,4)]
    dp=[F(4,5),F(3,4),F(2,3),F(5,6)];dq=[F(3,4),F(2,3),F(3,4),F(4,5)]
    dprobP=[F(2,5),F(3,5)];dprobQ=[F(3,5),F(2,5)]
    atoms=[];wP=np.zeros((T,8,4,2,2,ND));wQ=np.zeros_like(wP)
    for y,ca,cd,i in itertools.product(range(4),range(2),range(2),range(2)):
        d=[60,115][i]
        p=clsP[y]*(ap[y] if ca else 1-ap[y])*(dp[y] if cd else 1-dp[y])*dprobP[i]
        q=clsQ[y]*(aq[y] if ca else 1-aq[y])*(dq[y] if cd else 1-dq[y])*dprobQ[i]
        a=(y,ca,cd,d,p,q);atoms.append(a)
        wP[:,1,y,ca,cd,ref.DT_INDEX[d]]=float(p);wQ[:,1,y,ca,cd,ref.DT_INDEX[d]]=float(q)
    bp,bq=branches(wP),branches(wQ)
    tv=transcript_tv(bp,bq)
    tp=Tree(bp,bq,'loss');tq=Tree(bq,bp,'loss')
    def branch(z,c):
        y,ca,cd,d,p,q=z;co=ca if c==0 else cd
        return (('G' if y>=2 else 'D') if co else 'U',25 if c==0 else d)
    def terminal(a,q,cost,el,execute,trace):
        # list records by atom. loss fraction and common transcript symbol.
        result=[]
        for z in a:
            y,*_=z
            base=F(int(ref.MISS[y]))
            b=F(3) if y==2 and execute else F(12) if y==3 and execute and el+10<=90 else F(0)
            result.append((z,trace+(execute,q),base+cost-b))
        return result
    def group(a,c):
        g={}
        for z in a:g.setdefault(branch(z,c),[]).append(z)
        return g
    def enumerate_all(k):
        yield terminal(atoms,0,F(0),0,False,("stop",))
        if k==0:return
        for c in (0,1):
            cost=[F(15,100),F(35,100)][c]
            alternatives=[]
            for (st,d),aa in sorted(group(atoms,c).items()):
                tr=(c,st,d)
                opts=[terminal(aa,1,cost,d,False,tr)]
                if st=="G":opts.append(terminal(aa,1,cost,d,True,tr))
                if st=="U" and k>=2:
                    nextopts=[]
                    for (st2,d2),bb in sorted(group(aa,1-c).items()):
                        tr2=tr+(1-c,st2,d2)
                        v=[terminal(bb,2,F(1,2),d+d2,False,tr2)]
                        if st2=="G":v.append(terminal(bb,2,F(1,2),d+d2,True,tr2))
                        nextopts.append(v)
                    opts.extend([sum((r for r in z),[]) for z in itertools.product(*nextopts)])
                alternatives.append(opts)
            for z in itertools.product(*alternatives):yield sum((r for r in z),[])
    results=[]
    for k in range(3):
        mtv=F(0);md=F(0);cnt=0
        for policy in enumerate_all(k):
            dist={};diff=F(0)
            assert len(policy)==len(atoms)
            for a,tr,loss in policy:
                pp,qq=a[-2:];dist[tr]=dist.get(tr,F(0))+pp-qq;diff+=(pp-qq)*loss
            mtv=max(mtv,sum(map(abs,dist.values()),F(0))/2);md=max(md,abs(diff));cnt+=1
        got=max(tp.max(0,k)[0],tq.max(0,k)[0])
        assert abs(float(mtv)-tv[0,k])<1e-10 and abs(float(md)-got)<1e-10,(k,mtv,tv[0,k],md,got)
        results.append(dict(k=k,policies=cnt,exact_tv=str(mtv),optimized_tv=float(tv[0,k]),exact_delta=str(md),optimized_delta=float(got)))
    return results

def read_csv(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def write_csv(path,rows):
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def close(a,b,tol=1e-7):
    assert abs(a-b)<tol,(a,b)
def main():
    st=time.perf_counter();tiny=tiny_verify();print('tiny',tiny,flush=True)
    learned,fit=ref.train()
    saved=json.loads((ROOT/'e19_frozen.json').read_text())['training_fit']
    for k in saved:assert np.allclose(fit[k],saved[k],rtol=0,atol=1e-14)
    lc=learned.compile(ALLH);q=weights(learned);bq=branches(q);bz=zeros_branches(q)
    fit_self=evaluate_policy_steps(learned,lc,q)
    for h in HS:close(continuation(fit_self,h),lc[2][h][K])
    fit_lims={h:gains_range(bq,bz,h) for h in HS}
    # Cross-check exact constrained policy range maximum equals estimated optimizer gain.
    nominal_base=q.sum((3,4,5))@ref.MISS;nominal_loss=nominal_base.sum(1)
    for h in HS:close(fit_lims[h][1][0,K],nominal_loss[:h].sum()-continuation(fit_self,h))
    actual_rows=[];bounds_rows=[];roll_rows=[];kernel_rows=[];range_checks=0;all_checks=0
    sampled={(int(r['cell']),r['policy']):r for r in read_csv(ROOT/'e19_sampled_results.csv')}
    for i,(cor,err,shift,change) in enumerate(itertools.product(ref.CORR,ref.ERROR,(False,True),(False,True))):
        op=ref.oracle(cor,err,shift,change);oc=op.compile(ALLH)
        p=weights(op);bp=branches(p)
        # Exact public transcript TV and loss/gain discrepancy.
        fulltv=.5*np.abs(p-q).sum((1,2,3,4,5));tv=transcript_tv(bp,bq)
        tl=Tree(bp,bq,'loss');trl=Tree(bq,bp,'loss')
        tg=Tree(bp,bq,'gain');trg=Tree(bq,bp,'gain')
        delta=np.zeros((T,K+1));dg=np.zeros_like(delta)
        for t in range(T):
            for k in range(K+1):
                delta[t,k]=max(tl.max(t,k)[0],trl.max(t,k)[0]);dg[t,k]=max(tg.max(t,k)[0],trg.max(t,k)[0])
                assert tv[t,k]<=fulltv[t]+EPS and delta[t,k]<=12.5*fulltv[t]+EPS and delta[t,k]>=-EPS
                kernel_rows.append(dict(cell=i,turn=t,budget=k,incident_corruption=cor,delay_error=err,shifted=int(shift),changing=int(change),uniform_transcript_tv=tv[t,k],uniform_stage_loss_delta=delta[t,k],uniform_stage_gain_delta=dg[t,k],full_latent_tv=fulltv[t]))
        ls=evaluate_policy_steps(learned,lc,p);os=evaluate_policy_steps(op,oc,p);oq=evaluate_policy_steps(op,oc,q)
        true_base=(p.sum((3,4,5))@ref.MISS).sum(1)
        configs={}
        for h in HS:
            # exact truncated H-stage optima
            Lfit_true=continuation(ls,h);Lfit_hat=continuation(fit_self,h);Lora_true=continuation(os,h);Lora_hat=continuation(oq,h)
            close(Lora_true,oc[2][h][K]);close(Lfit_hat,lc[2][h][K])
            reg=Lfit_true-Lora_true;assert reg>=-EPS
            maxeps=tv[:h].max(1);maxdel=delta[:h].max(1)
            B0=maxdel.sum()+12.5*np.dot(maxeps,np.arange(h-1,-1,-1))
            B=min(12.5*h,B0)
            generic=min(12.5*h,2*B)
            for e in (Lfit_true-Lfit_hat,Lora_true-Lora_hat):assert abs(e)<=B+EPS
            assert reg<=generic+EPS
            gainspan=.35*min(K,2*h)+11.85*min(K,h)
            coupl_p=1-np.prod(1-fulltv[:h])
            coupl_fixed=gainspan*coupl_p
            coupling_bound=min(gainspan,2*coupl_fixed)
            # Exact model ranges, directional budget-aware bound.
            Lp,Up=gains_range(bp,bz,h);Lq,Uq=fit_lims[h]
            close(Up[0,K],true_base[:h].sum()-Lora_true)
            Dpq=directional(tg,Lp,Up,Lq,Uq,h);Dqp=directional(trg,Lq,Uq,Lp,Up,h)
            struct_raw=Dpq[0,K]+Dqp[0,K]
            struct_clip=min(gainspan,Up[0,K]-Lp[0,K],struct_raw)
            Gfit_true=true_base[:h].sum()-Lfit_true;Gora_true=true_base[:h].sum()-Lora_true
            Gfit_hat=nominal_loss[:h].sum()-Lfit_hat;Gora_hat=nominal_loss[:h].sum()-Lora_hat
            for e in (Gfit_true-Gfit_hat,Gora_true-Gora_hat):
                assert abs(e)<=coupl_fixed+EPS,e
                assert e<=Dpq[0,K]+EPS and -e<=Dqp[0,K]+EPS,(i,h,e,Dpq[0,K],Dqp[0,K])
            best_bound=min(generic,coupling_bound,struct_clip)
            assert reg<=best_bound+EPS,(i,h,reg,best_bound)
            configs[h]=dict(Dpq=float(Dpq[0,K]),Dqp=float(Dqp[0,K]),range_true=float(Up[0,K]-Lp[0,K]),gainspan=gainspan,coupl=coupling_bound)
            ident=dict(cell=i,incident_corruption=cor,delay_error=err,shifted=int(shift),changing=int(change),H=h)
            actual_rows.append(dict(ident,learned_true_loss=Lfit_true,learned_fitted_loss=Lfit_hat,oracle_true_loss=Lora_true,oracle_fitted_loss=Lora_hat,expected_true_regret=max(reg,0),learned_fixed_policy_value_gap=Lfit_true-Lfit_hat,oracle_fixed_policy_value_gap=Lora_true-Lora_hat,learned_gain_gap=Gfit_true-Gfit_hat,oracle_gain_gap=Gora_true-Gora_hat))
            bounds_rows.append(dict(ident,uniform_max_tv=float(maxeps.max()),uniform_max_delta=float(maxdel.max()),generic_fixed_error_unclipped=B0,generic_fixed_error_bound=B,generic_regret_bound=generic,full_draw_max_tv=float(fulltv[:h].max()),gain_span=gainspan,coupling_divergence_prob=coupl_p,budget_coupling_fixed_error_bound=coupl_fixed,budget_coupling_regret_bound=coupling_bound,true_exact_gain_range=Up[0,K]-Lp[0,K],directional_true_minus_fit=Dpq[0,K],directional_fit_minus_true=Dqp[0,K],struct_regret_raw=struct_raw,struct_regret_bound=struct_clip,best_regret_bound=best_bound,actual_regret=max(reg,0),ratio=max(reg,0)/best_bound if best_bound>EPS else float('nan')))
            range_checks+=2;all_checks+=1
        # Actual E19 rolling policies over full T; optimization gap eta in fitted full objective.
        full_oracle=continuation(os,T,True);full_fit=continuation(fit_self,T,True)
        full= configs[T]
        for h in HS:
            ltrue=continuation(ls,h,True);lhat=continuation(fit_self,h,True);otrue=continuation(os,h,True)
            eta=lhat-full_fit;reg=ltrue-full_oracle;assert eta>=-EPS and reg>=-EPS
            cert=min(full['range_true'],full['gainspan'],full['Dpq']+full['Dqp']+eta)
            assert reg<=cert+EPS
            a=sampled[i,f'learned_H{h}'];b=sampled[i,f'oracle_H{h}'];c=sampled[i,'oracle_H16']
            roll_rows.append(dict(cell=i,incident_corruption=cor,delay_error=err,shifted=int(shift),changing=int(change),H=h,eval_horizon=T,learned_true_expected=ltrue,learned_fitted_expected=lhat,oracle_same_h_true_expected=otrue,oracle_H16_true_optimum=full_oracle,expected_same_h_oracle_gap=ltrue-otrue,expected_true_regret_vs_H16=max(reg,0),fitted_full_opt_gap_eta=max(eta,0),budget_directional_regret_certificate=cert,learned_sample_loss=float(a['loss']),oracle_same_h_sample_loss=float(b['loss']),oracle_H16_sample_loss=float(c['loss']),sample_gap_same_h=float(a['loss'])-float(b['loss']),sample_gap_vs_H16=float(a['loss'])-float(c['loss'])))
        if i%4==0: print('cell',i,'H16 true regret',actual_rows[-1]['expected_true_regret'],'generic',bounds_rows[-1]['generic_regret_bound'],'struct',bounds_rows[-1]['struct_regret_bound'],'elapsed',time.perf_counter()-st,flush=True)
    write_csv(ROOT/'macro_kernels.csv',kernel_rows)
    write_csv(ROOT/'truncated_expected_values.csv',actual_rows)
    write_csv(ROOT/'bounds.csv',bounds_rows)
    write_csv(ROOT/'rolling_expected_values.csv',roll_rows)
    summary=dict(cells=64,horizons=HS,macro_kernel_rows=len(kernel_rows),truncated_rows=len(actual_rows),rolling_rows=len(roll_rows),range_checks=range_checks,bound_rows_verified=all_checks,exact_training_fit_reproduced=True,independent_tiny= tiny,elapsed_seconds=time.perf_counter()-st)
    (ROOT/'verification.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':main()

