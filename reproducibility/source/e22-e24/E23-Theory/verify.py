"""Exact E23 mathematical checks and arithmetic of the archived E19/E21 excerpt.
No external dependencies; CPython standard library. This is not a field experiment.
"""
from fractions import Fraction as F
from pathlib import Path
from itertools import product
from statistics import mean
from collections import defaultdict
import csv, json, hashlib, random, sys

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"verification.json"
ZERO=F(0)
ONE=F(1)
q=F(3,20)
p_true=F(1,10)
p_hat=F(4,5)

def two_policy_loss(p, first, verify_if_urgent):
    """Initial first action; second action conditional on publicly present urgent task.
    No proof/no completion; impossible to query twice under K=1.
    """
    if first=="verify":
        assert not verify_if_urgent
        return q+12*p
    assert first=="reserve"
    return 3+p*(q if verify_if_urgent else 12)

def enumerate_policies(p):
    policies=[("verify",False),("reserve",False),("reserve",True)]
    return sorted((two_policy_loss(p,*x),x) for x in policies)

def dp_two(p):
    # Independent exact Bellman computation from terminal states.
    second={k:min(F(12),q) if k else F(12) for k in (0,1)}
    now={"verify":q+p*second[0],"reserve":F(3)+p*second[1]}
    return min((v,k) for k,v in now.items()),now

def two_task_test():
    local=("verify",False)
    est=enumerate_policies(p_hat)[0][1]
    oracle=enumerate_policies(p_true)[0][1]
    for p in [F(i,100) for i in range(101)]+[F(19,79),p_true,p_hat]:
        brute=enumerate_policies(p)[0][0]
        (bell,act),_=dp_two(p)
        assert bell==brute
    assert est==("reserve",True) and oracle==local
    x={"H1_est":two_policy_loss(p_hat,*local),"H1_true":two_policy_loss(p_true,*local),
       "H2_est":two_policy_loss(p_hat,*est),"H2_true":two_policy_loss(p_true,*est),
       "oracle_true":two_policy_loss(p_true,*oracle)}
    x["regret"]=x["H2_true"]-x["oracle_true"]
    x["predicted_advantage"]=x["H1_est"]-x["H2_est"]
    x["true_advantage"]=x["H1_true"]-x["H2_true"]
    x["TV"]=abs(p_true-p_hat)
    x["B_2"]=12*x["TV"]
    x["regret_bound_clipped"]=min(15,2*x["B_2"])
    assert x["regret"]==F(333,200) and abs(x["H1_est"]-x["H1_true"])==x["B_2"]
    assert 0<x["regret"]<=x["regret_bound_clipped"]
    return {k:{"exact":str(v),"decimal":float(v)} for k,v in x.items()}

def independent_tasks_test():
    """Three independent stages, heterogeneous probabilities and task values.
    Verify full-horizon and local actions coincide, including expired allocation.
    """
    stage=[
       [(F(1,4),F(3),0),(F(1,4),F(12),1),(F(1,2),F(3),1)],
       [(F(1,3),F(3),1),(F(2,3),F(12),0)],
       [(F(2,5),F(0),1),(F(3,5),F(12),1)]
    ]
    val=ZERO; checked=0
    for arr in reversed(stage):
        future=val
        assert sum((w for w,c,b in arr),ZERO)==ONE
        val=ZERO
        for w,c,b in arr:
            opts=[("defer",c)]+([("verify",q)] if b and c>0 else [])
            local=min(opts,key=lambda x:x[1])
            full=min(((x,v+future) for x,v in opts),key=lambda x:x[1])
            assert local[0]==full[0] and local[1]+future==full[1]
            val+=w*full[1];checked+=1
    myopic=sum((w*min(c,q) if b and c>0 else w*c for arr in stage for w,c,b in arr),ZERO)
    assert val==myopic
    return {"tested_local_states":checked,"full_expected_loss":float(val),"one_task_expected_loss":float(myopic),"exact":str(val)}

def eval_policy(c,p,pi,H):
    """Exact dynamic-program policy evaluation. p[t][s][a] is prob(next state=1)."""
    v=[ZERO,ZERO]
    for t in reversed(range(H)):
        nxt=[]
        for s in (0,1):
            a=pi[2*t+s]; z=p[t][s][a]
            nxt.append(c[t][s][a]+(ONE-z)*v[0]+z*v[1])
        v=nxt
    return v[0]

def verify_bound_random():
    rng=random.Random(2302)
    H=3; pols=list(product((0,1),repeat=2*H))
    checked=0; strict_nontrivial=0; max_ratio=ZERO
    for rep in range(64):
        c=[];hatc=[];p=[];hatp=[]
        for t in range(H):
            ct=[];ht=[];pt=[];qt=[]
            for s in (0,1):
                cs=[];hs=[];ps=[];qs=[]
                for a in (0,1):
                    v=rng.randrange(1,20); d=rng.choice((-1,0,1))
                    x=rng.randrange(1,20); e=rng.choice((-1,0,1))
                    cs.append(F(v,10));hs.append(F(v+d,10))
                    ps.append(F(x,20));qs.append(F(x+e,20))
                ct.append(cs);ht.append(hs);pt.append(ps);qt.append(qs)
            c.append(ct);hatc.append(ht);p.append(pt);hatp.append(qt)
        delta=[max(abs(c[t][s][a]-hatc[t][s][a]) for s,a in product((0,1),repeat=2)) for t in range(H)]
        tv=[max(abs(p[t][s][a]-hatp[t][s][a]) for s,a in product((0,1),repeat=2)) for t in range(H)]
        span=[]
        for t in range(H):
            z=[c[t][s][a] for s,a in product((0,1),repeat=2)]+[hatc[t][s][a] for s,a in product((0,1),repeat=2)]
            span.append(max(z)-min(z))
        B=sum(delta,ZERO)+sum((tv[t]*sum(span[t+1:],ZERO) for t in range(H-1)),ZERO)
        Bclip=min(B,sum(span,ZERO))
        true=[eval_policy(c,p,x,H) for x in pols]
        est=[eval_policy(hatc,hatp,x,H) for x in pols]
        for a,b in zip(true,est):
            assert abs(a-b)<=Bclip;checked+=1
            if B>0:max_ratio=max(max_ratio,abs(a-b)/B)
        i=min(range(len(est)),key=est.__getitem__); regret=true[i]-min(true)
        assert ZERO<=regret<=min(sum(span,ZERO),2*B)
        strict_nontrivial+=int(regret>0)
    return {"finite_model_pairs":64,"deterministic_policies_per_pair":len(pols),"fixed_policy_bounds_checked":checked,"optimal_regret_bounds_checked":64,"positive_regret_cases":strict_nontrivial,"maximum_observed_value_error_to_bound_ratio":float(max_ratio)}

def tightness_checks():
    # Factor 2 near-tight horizon-one strict model preference.
    d=ONE; z=F(1,1000);true=[ZERO,2*d-z];hat=[d,d-z]
    j=min(range(2),key=hat.__getitem__); regret=true[j]-min(true)
    assert max(abs(a-b) for a,b in zip(true,hat))==d and regret==2*d-z
    # Small TV compounded by an absorbing state. Also construct regret path with initial commitment.
    eps=F(1,1000); rows=[]
    for H in (4,8,16,32,64):
        risky=sum((ONE-(ONE-eps)**j for j in range(H)),ZERO)
        bound=eps*H*(H-1)/2
        assert risky<=bound and risky>0
        per_stage_safe=risky/(2*H)
        assert ZERO<per_stage_safe<ONE
        true_costs=[H*per_stage_safe,risky];hat_costs=[H*per_stage_safe,ZERO]
        regret=true_costs[1]-min(true_costs)
        assert regret==risky/2
        rows.append({"H":H,"eps":float(eps),"value_gap":float(risky),"quadratic_upper_term":float(bound),"gap_to_bound_ratio":float(risky/bound),"regret_commitment_example":float(regret)})
    return {"factor_2":{"delta":float(d),"strict_regret":float(2*d-z),"regret_to_delta":float((2*d-z)/d)},"quadratic_examples":rows}

def extract_evidence():
    """Collect immutable relevant subsets and record hashes of source files.
    The parent package retains complete E19–E21 archives independently.
    """
    fields={
       "e19_excerpt.csv": (Path("/tmp/boss-e19e20/results.csv"),
                           lambda r:r["cell"] in ("0","63") and r["policy"] in ("learned_H1","learned_H16","oracle_H16"),
                           ["cell","incident_corruption","delay_error","task_mix","supervisor","policy","loss"]),
       "e21_full_k3_excerpt.csv": (Path("/tmp/boss-e21/results/all_results.csv"),
                           lambda r:r["K"]=="3" and r["arm"] in ("exact","adaptive"),
                           ["family","delay","K","arm","loss","online_mean_us","decision_calls","online_p50_us","online_p95_us"]),
       "e21_profile_k3_excerpt.csv": (Path("/tmp/boss-e21/results/profiles.csv"),
                           lambda r:r["K"]=="3" and r["arm"] in ("exact","adaptive"),
                           ["family","delay","K","arm","cold_prep_sec","peak_kib","mean_us","p50_us","p95_us","calls"]),
       "e21_first32_k3_excerpt.csv": (Path("/tmp/boss-e21/results/paired_episode.csv"),
                           lambda r:r["K"]=="3" and int(r["episode"])<32,
                           ["family","delay","K","episode","adaptive_loss","exact_loss"])
    }
    manifest={}
    for dest,(src,pred,cols) in fields.items():
        sha=hashlib.sha256(src.read_bytes()).hexdigest()
        with src.open(newline="") as f:rs=[{k:r[k] for k in cols} for r in csv.DictReader(f) if pred(r)]
        with (ROOT/dest).open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rs)
        manifest[dest]={"archive_source":src.name,"original_sha256":sha,"excerpt_sha256":hashlib.sha256((ROOT/dest).read_bytes()).hexdigest(),"rows":len(rs)}
    (ROOT/"source_manifest.json").write_text(json.dumps(manifest,indent=2))

def calculate_evidence():
    manifest=json.loads((ROOT/"source_manifest.json").read_text())
    for name,row in manifest.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==row["excerpt_sha256"]
    def rows(name):
        with (ROOT/name).open(newline="") as f:return list(csv.DictReader(f))
    e19=rows("e19_excerpt.csv")
    vals={(int(r["cell"]),r["policy"]):float(r["loss"]) for r in e19}
    assert len(vals)==6
    profile=rows("e21_profile_k3_excerpt.csv")
    full=rows("e21_full_k3_excerpt.csv")
    first=rows("e21_first32_k3_excerpt.csv")
    assert len(profile)==len(full)==24 and len(first)==384
    groups=defaultdict(list)
    for x in first:groups[x["family"],x["delay"]].append(int(x["episode"]))
    assert len(groups)==12 and all(set(v)==set(range(32)) for v in groups.values())
    data={}
    for arm in ["exact","adaptive"]:
        p=[v for v in profile if v["arm"]==arm]
        x=[v for v in full if v["arm"]==arm]
        assert len(p)==len(x)==12
        data[arm]={"mean_loss_full":mean(float(v["loss"]) for v in x),
                   "mean_cold_prep_elapsed_sec":mean(float(v["cold_prep_sec"]) for v in p),
                   "mean_prepared_action_elapsed_sec_per_episode":mean(float(v["mean_us"])*int(v["calls"])/32/1e6 for v in p),
                   "mean_peak_incremental_kib":mean(float(v["peak_kib"]) for v in p),
                   "cold_inclusive_512_action_elapsed_per_episode_not_for_combining":mean(float(v["online_mean_us"])*int(v["decision_calls"])/512/1e6 for v in x)}
    loss_adv_first=mean((int(v["adaptive_loss"])-int(v["exact_loss"]))/100 for v in first)
    delta_F=data["exact"]["mean_cold_prep_elapsed_sec"]-data["adaptive"]["mean_cold_prep_elapsed_sec"]
    delta_o=data["exact"]["mean_prepared_action_elapsed_sec_per_episode"]-data["adaptive"]["mean_prepared_action_elapsed_sec_per_episode"]
    delta_batch=delta_F+32*delta_o
    delta_ep=delta_batch/32
    assert delta_ep>0 and loss_adv_first>0
    return {"e19_selected_losses":{f"cell{i}_{a}":v for (i,a),v in vals.items()},
            "e19_cell63_long_minus_greedy":vals[63,"learned_H16"]-vals[63,"learned_H1"],
            "e19_cell63_learned_oracle_gap":vals[63,"learned_H16"]-vals[63,"oracle_H16"],
            "e21_profile_matched_batch":32,"e21_arm_overheads":data,
            "e21_full_loss_advantage":data["adaptive"]["mean_loss_full"]-data["exact"]["mean_loss_full"],
            "e21_matched_first32_loss_advantage":loss_adv_first,"e21_prep_delta_elapsed_sec":delta_F,
            "e21_prepared_online_delta_elapsed_per_episode_sec":delta_o,
            "e21_elapsed_delta_batch32":delta_batch,"e21_elapsed_delta_per_episode":delta_ep,
            "e21_break_even_conversion_threshold_loss_per_instrumented_elapsed_sec":loss_adv_first/delta_ep,
            "warning":"Threshold is a symbolic conversion boundary, not a price or field ROI. Matched 32-episode instrumented action-only profile; no cache amortization extrapolation."}

if __name__=="__main__":
    if "--extract" in sys.argv:extract_evidence()
    result={"proposition1":independent_tasks_test(),
            "proposition2_counterexample":two_task_test(),
            "proposition2_random_exact_checks":verify_bound_random(),
            "proposition2_tightness_and_growth":tightness_checks(),
            "evidence_arithmetic":calculate_evidence()}
    OUT.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

