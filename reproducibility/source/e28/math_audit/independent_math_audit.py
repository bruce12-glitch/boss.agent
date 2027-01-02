#!/usr/bin/env python3
"""Independent CPU-only audit: no archive code imported or executed.
Exact rational toy tests and independent recalculation of archived CSV summaries."""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
from pathlib import Path
import csv,io,zipfile,json,random,statistics,math
ROOT=Path(__file__).resolve().parent
A=ROOT/'Boss-Agent-E22-E24-Full-Reproducibility.zip'
B=ROOT/'Boss-Agent-E25-E27-Full-Reproducibility.zip'
rng=random.Random(836155)
def avg(x): return sum(x)/len(x)
def rows(z,n):
    with zipfile.ZipFile(z) as q:return list(csv.DictReader(io.StringIO(q.read(n).decode())))
def check(a,b,tol=2e-7):
    assert abs(a-b)<=tol,(a,b)
def rat():return F(rng.randrange(0,9),8)
def dist():
    p=rat();return (p,1-p)
# P1: dynamic local policies under independent heterogeneous allocations. Context
# transition is exogenous/context-dependent, so even dependent future context does not
# break separability provided current action/receipts don't alter its law.
sep=0
for trial in range(80):
    H=4
    costs=[[[F(rng.randrange(50),10) for a in range(3)] for x in range(2)] for t in range(H)]
    p=[[dist() for x in range(2)] for t in range(H)]
    local=[[min(range(3),key=lambda a:costs[t][x][a]) for x in range(2)] for t in range(H)]
    v=[F(0)]*2;w=v[:]
    for t in reversed(range(H)):
        tv=[];tw=[]
        for x in range(2):
            future=sum(p[t][x][j]*v[j] for j in range(2))
            fixed=sum(p[t][x][j]*w[j] for j in range(2))
            q=[costs[t][x][a]+future for a in range(3)]
            assert q[local[t][x]]==min(q)
            tv.append(min(q)); tw.append(costs[t][x][local[t][x]]+fixed);sep+=1
        v,w=tv,tw
    assert v==w
# P2: alternate exact rational two-state, two-action models; enumerate all
# deterministic policy tables (3 stages x 2 states, 64 policies).
mdp_fixed=mdp_reg=mdp_viol=0
maxratio=F(0)
H=3
for trial in range(80):
    P=[[[dist() for a in range(2)] for s in range(2)] for t in range(H)]
    Q=[[[dist() for a in range(2)] for s in range(2)] for t in range(H)]
    C=[[[F(rng.randrange(21),4) for a in range(2)] for s in range(2)] for t in range(H)]
    D=[[[F(rng.randrange(21),4) for a in range(2)] for s in range(2)] for t in range(H)]
    delta=[max(abs(C[t][s][a]-D[t][s][a]) for s,a in product(range(2),repeat=2)) for t in range(H)]
    tv=[max(abs(P[t][s][a][0]-Q[t][s][a][0]) for s,a in product(range(2),repeat=2)) for t in range(H)]
    spans=[max(c for cost in (C,D) for row in cost[t] for c in row)-min(c for cost in (C,D) for row in cost[t] for c in row) for t in range(H)]
    b=sum(delta)+sum(tv[t]*sum(spans[t+1:]) for t in range(H-1))
    b=min(b,sum(spans))
    def score(tab,model,cost):
        # Forward state occupancy instead of Bellman recursion.
        mu=[F(1,3),F(2,3)];v=F(0)
        for t in range(H):
            nu=[F(0),F(0)]
            for s in range(2):
                a=tab[2*t+s];v+=mu[s]*cost[t][s][a]
                for j in range(2):nu[j]+=mu[s]*model[t][s][a][j]
            mu=nu
        return v
    pay=[]
    for tab in product(range(2),repeat=2*H):
        x=score(tab,P,C);y=score(tab,Q,D);pay.append((x,y))
        assert abs(x-y)<=b;mdp_fixed+=1
        if b:maxratio=max(maxratio,abs(x-y)/b)
    true=min(x for x,y in pay)
    fitted=min(y for x,y in pay)
    for x,y in pay:
        if y==fitted:
            assert 0<=x-true<=min(sum(spans),2*b);mdp_reg+=1
            mdp_viol+=x>true
# E27 budget-aware independent explicit macro enumeration; 3 classes: deny/ordinary/urgent,
# channels with distinct costs and timing. Query B is too late for urgent. No hidden label
# used by a policy. Policy actions on grant may defer or execute. Unknown may ask remaining
# channel if budget permits. Enumerate all common Markov policy trees over 2 tasks.
def probs():
    x,y,z=[rng.randrange(1,8) for _ in range(3)]
    return [F(i,x+y+z) for i in (x,y,z)]
def make_law():
    w=probs(); cp=[[rat() for y in range(3)] for a in range(2)]
    law={}
    for y,c0,c1 in product(range(3),range(2),range(2)):
        law[(y,c0,c1)]=w[y]* (cp[0][y] if c0 else 1-cp[0][y])*(cp[1][y] if c1 else 1-cp[1][y])
    return law
def macro_tables(k):
    yield ('stop',0,0,0)
    if not k:return
    for c in range(2):
        for g in range(2):
            yield ('ask',c,g,0)
            if k>=2:
                for g2 in range(2):yield ('ask2',c,g,g2)
def outcome(policy,z):
    act,c,g,g2=policy;y,c0,c1=z;co=[c0,c1];fees=[F(15,100),F(35,100)]
    if act=='stop':return F(0),0
    n=1;paid=fees[c];channels=[c];finish=False
    if co[c]:finish=bool(y and g)
    elif act=='ask2':
        n+=1;paid+=fees[1-c];channels.append(1-c)
        finish=bool(co[1-c] and y and g2)
    # B channel or two channels breaches urgent deadline; proof still required.
    benefit=(F(3) if y==1 else F(12) if y==2 and channels==[0] else F(0)) if finish else F(0)
    return benefit-paid,n
def kernel(law,pol):
    G=F(0);p=[F(0)]*3
    for z,prob in law.items():
        gain,n=outcome(pol,z);p[n]+=prob;G+=prob*gain
    return G,p
def vp(ks,k,cont):
    g,p=ks;return g+sum(p[n]*cont[k-n] for n in range(k+1))
def limits(A,H,K):
    L=[[F(0)]*(K+1) for _ in range(H+1)]
    U=[[F(0)]*(K+1) for _ in range(H+1)]
    for t in reversed(range(H)):
        for k in range(K+1):
            L[t][k]=min(vp(a,k,L[t+1]) for a in A[t][k])
            U[t][k]=max(vp(a,k,U[t+1]) for a in A[t][k])
    return L,U
def directional(A,B,La,Ua,Lb,Ub,H,K):
    D=[[F(0)]*(K+1) for _ in range(H+1)]
    for t in reversed(range(H)):
        for k in range(K+1):
            options=[]
            for (g,p),(h,q) in zip(A[t][k],B[t][k]):
                # explicitly enumerate endpoint choices; unlike original optimizing local tree.
                for w in product(*[(Lb[t+1][k-n],Ub[t+1][k-n]) for n in range(k+1)]):
                    options.append(g-h+sum(p[n]*D[t+1][k-n]+(p[n]-q[n])*w[n] for n in range(k+1)))
            D[t][k]=max(F(0),min(max(options),Ua[t][k]-Lb[t][k]))
    return D
macro_fixed=macro_reg=macro_trials=macro_positive=0
max_reg_to_cert=F(0);strict_range_improvement=0
for trial in range(30):
    H=2;K=2
    laws=[[make_law() for t in range(H)] for m in range(2)]
    ks=[[[[kernel(laws[m][t],a) for a in macro_tables(k)] for k in range(K+1)] for t in range(H)] for m in range(2)]
    p,q=ks
    lp,up=limits(p,H,K);lq,uq=limits(q,H,K)
    dpq=directional(p,q,lp,up,lq,uq,H,K);dqp=directional(q,p,lq,uq,lp,up,H,K)
    fulltv=[sum(abs(laws[0][t][z]-laws[1][t][z]) for z in laws[0][t])/2 for t in range(H)]
    R=F(35,100)*min(K,2*H)+F(1185,100)*min(K,H)
    coupling=R*(1-math.prod(1-u for u in fulltv))
    cert=min(R,up[0][K]-lp[0][K],dpq[0][K]+dqp[0][K])
    strict_range_improvement+=cert<up[0][K]-lp[0][K]
    # Enumerate all possible current actions and independently chosen future actions at each budget.
    v=[]
    for actions in product(*(range(len(p[1][k])) for k in range(K+1))):
        sp=[p[1][k][a][0] for k,a in enumerate(actions)]
        sq=[q[1][k][a][0] for k,a in enumerate(actions)]
        for a,b in zip(p[0][K],q[0][K]):
            gp=vp(a,K,sp);gq=vp(b,K,sq);v.append((gp,gq))
            assert gp-gq<=dpq[0][K] and gq-gp<=dqp[0][K]
            assert abs(gp-gq)<=coupling
            macro_fixed+=1
    assert max(x for x,y in v)==up[0][K] and min(x for x,y in v)==lp[0][K]
    assert max(y for x,y in v)==uq[0][K] and min(y for x,y in v)==lq[0][K]
    for gp,gq in v:
        if gq==uq[0][K]:
            reg=up[0][K]-gp
            assert 0<=reg<=cert;macro_reg+=1;macro_positive+=reg>0
            if cert:max_reg_to_cert=max(max_reg_to_cert,reg/cert)
    macro_trials+=1
# E22 selector sign regret identity, weighted finite support.
route_checks=0
for _ in range(300):
    d=[F(rng.randrange(-40,41),10) for i in range(7)]
    dh=[F(rng.randrange(-40,41),10) for i in range(7)]
    w=[F(rng.randrange(1,12)) for i in range(7)];w=[x/sum(w) for x in w]
    reg=sum(w[i]*(max(d[i],0)-(d[i] if dh[i]>0 else 0)) for i in range(7))
    direct=sum(w[i]*abs(d[i]) for i in range(7) if (d[i]>0)!=(dh[i]>0))
    mae=sum(w[i]*abs(d[i]-dh[i]) for i in range(7));mse=sum(w[i]*(d[i]-dh[i])**2 for i in range(7))
    assert reg==direct and reg<=mae and mae*mae<=mse;route_checks+=1
# independently recompute all saved report aggregates and certificates from archive rows
prefix='E27-Bound-Tightness/'
br=rows(B,prefix+'bounds.csv');tr=rows(B,prefix+'truncated_expected_values.csv');rr=rows(B,prefix+'rolling_expected_values.csv');kr=rows(B,prefix+'macro_kernels.csv')
idx=lambda r:(int(r['cell']),int(r['H']))
tt={idx(r):r for r in tr};bb={idx(r):r for r in br};rl={idx(r):r for r in rr}
per=defaultdict(list)
for r in kr:
    per[int(r['cell']),int(r['turn'])].append(r)
    assert float(r['uniform_transcript_tv'])<=float(r['full_latent_tv'])+1e-8
    assert float(r['uniform_stage_loss_delta'])<=12.5*float(r['full_latent_tv'])+1e-8
assert len(per)==64*16 and all(len(x)==5 for x in per.values())
arith=0
for (cell,h),r in bb.items():
    g=lambda k:float(r[k])
    m=[per[cell,t] for t in range(h)]
    maxd=[max(float(x['uniform_stage_loss_delta']) for x in y) for y in m]
    maxt=[max(float(x['uniform_transcript_tv']) for x in y) for y in m]
    full=[float(y[0]['full_latent_tv']) for y in m]
    b0=sum(maxd)+12.5*sum((h-1-t)*maxt[t] for t in range(h))
    Bfixed=min(12.5*h,b0);G=min(12.5*h,2*Bfixed)
    R=.35*min(4,2*h)+11.85*min(4,h);div=1-math.prod(1-v for v in full)
    coup=R*div;cb=min(R,2*coup)
    d=g('directional_true_minus_fit')+g('directional_fit_minus_true')
    sb=min(R,g('true_exact_gain_range'),d)
    v=tt[cell,h]; reg=float(v['learned_true_loss'])-float(v['oracle_true_loss'])
    for a,b in [(b0,g('generic_fixed_error_unclipped')),(Bfixed,g('generic_fixed_error_bound')),(G,g('generic_regret_bound')),(R,g('gain_span')),(div,g('coupling_divergence_prob')),(coup,g('budget_coupling_fixed_error_bound')),(cb,g('budget_coupling_regret_bound')),(d,g('struct_regret_raw')),(sb,g('struct_regret_bound')),(min(G,cb,sb),g('best_regret_bound')),(reg,g('actual_regret'))]:
        check(a,b);arith+=1
    for k in ['learned','oracle']:
        x=float(v[k+'_fixed_policy_value_gap']);y=float(v[k+'_gain_gap'])
        assert abs(x)<=Bfixed+1e-8 and abs(y)<=coup+1e-8
        assert y<=g('directional_true_minus_fit')+1e-8 and -y<=g('directional_fit_minus_true')+1e-8
    assert -1e-8<=reg<=min(G,cb,sb)+1e-8
    r2=rl[cell,h];full=bb[cell,16];fullroll=rl[cell,16]
    eta=float(r2['learned_fitted_expected'])-float(fullroll['learned_fitted_expected'])
    rrreg=float(r2['learned_true_expected'])-float(fullroll['learned_true_expected'])+float(fullroll['expected_true_regret_vs_H16'])
    cert=min(float(full['gain_span']),float(full['true_exact_gain_range']),float(full['struct_regret_raw'])+eta)
    check(eta,float(r2['fitted_full_opt_gap_eta']));check(rrreg,float(r2['expected_true_regret_vs_H16']));check(cert,float(r2['budget_directional_regret_certificate']))
    assert rrreg<=cert+1e-8
by_h={}
for h in (1,2,4,8,16):
    group=[r for (c,H),r in bb.items() if H==h]
    by_h[str(h)]={k:avg([float(r[k]) for r in group]) for k in ['actual_regret','generic_regret_bound','budget_coupling_regret_bound','struct_regret_bound']}
h16=[r for (c,H),r in bb.items() if H==16]
h16_clipped=sum(abs(float(r['struct_regret_bound'])-float(r['true_exact_gain_range']))<1e-8 for r in h16)
# Break-even independently from raw E21 excerpts
first=rows(A,'E23-Theory/e21_first32_k3_excerpt.csv');pr=rows(A,'E23-Theory/e21_profile_k3_excerpt.csv')
gain=avg([(float(r['adaptive_loss'])-float(r['exact_loss']))/100 for r in first])
# loss units stored as integer centi-units
def prof(arm): return [r for r in pr if r['arm']==arm]
prep=avg([float(r['cold_prep_sec']) for r in prof('exact')])-avg([float(r['cold_prep_sec']) for r in prof('adaptive')])
online=avg([float(r['mean_us'])*float(r['calls'])/32e6 for r in prof('exact')])-avg([float(r['mean_us'])*float(r['calls'])/32e6 for r in prof('adaptive')])
threshold=gain/(prep/32+online)
# exact counterexample
p=F(1,10);p_hat=F(4,5);fee=F(15,100)
spend=lambda p:fee+12*p
reserve=lambda p:3+fee*p
assert spend(p)<reserve(p) and spend(p_hat)>reserve(p_hat)
result={
    'scope':'Independent exact rational toy checks + arithmetic audit of archived CSVs; no original simulator executed; no field safety inference.',
    'separability_state_checks':sep,'generic_fixed_policy_checks':mdp_fixed,'generic_optimal_regret_checks':mdp_reg,'generic_positive_regret_cases':mdp_viol,'generic_max_error_to_bound':float(maxratio),
    'directional_budget_model_pairs':macro_trials,'directional_fixed_policy_checks':macro_fixed,'directional_optimal_regret_checks':macro_reg,'directional_positive_regret_cases':macro_positive,'directional_strictly_below_true_range_cases':strict_range_improvement,
    'directional_max_actual_regret_to_certificate':float(max_reg_to_cert),
    'selector_sign_identity_checks':route_checks,'kernel_rows_checked':len(kr),'truncated_rows_checked':len(br),'rolling_rows_checked':len(rr),'recomputed_certificate_field_checks':arith,
    'E27_horizon_summary':by_h,'H16_directional_clipped_at_true_range':h16_clipped,
    'E21_matched_gain':gain,'E21_online_increment_seconds':online,'E21_setup_increment_seconds':prep,'E21_break_even_loss_units_per_second':threshold,
    'two_task_true_regret':float(reserve(p)-spend(p)),'two_task_estimated_advantage':float(spend(p_hat)-reserve(p_hat)),
    'status':'PASS (conditional mathematical claims only; not real-world/general superiority)'
}
print(json.dumps(result,indent=2))
