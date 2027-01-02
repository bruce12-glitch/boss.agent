"""Staged V3.2 development policies. Public observations and scoped receipts only."""
import math,sys,json,collections
from dataclasses import asdict
from bossv3 import Plan,Observation,Outcome,Receipt,Controller,joint_update,marginal_z,predict,norm,min_loss,audit_gain,future_cost,ACTS,LOSS
from B_calibrate import binid
# E1 old comparators, isolated staged modifications, matched simple controls and ablations.
ARMS=("OLD_F","OLD_F0","OLD_B","OLD_C","OLD_E*","OLD_F_FACTOR","OLD_B_FACTOR","OLD_C_FACTOR","EVIDENCE_GATE","WINDOW_RECEIPTS","DIRECT_ESC_GATE",
"E2_CAL","E3_ALLOC","E4_HISTORY","E5_FACTOR_RAW","E5_FACTOR_CAL","E6_ESC","E7_SAFE",
"E8_NO_CAL","E8_NO_ALLOC","E8_NO_HISTORY","E8_NO_FACTOR","E8_NO_ESC","E8_NO_GATE")
OLD={"OLD_F":"F","OLD_F0":"F0","OLD_B":"B+","OLD_C":"C+","OLD_E*":"E*","OLD_F_FACTOR":"F","OLD_B_FACTOR":"B+","OLD_C_FACTOR":"C+"}
class Budget:
 def __init__(self,k):self.remaining=k
 def eligible(self,o,historical=False):return self.remaining>0 and(self.remaining>1 or(o.claimed_urgent if historical else(o.corroborated_urgent or o.high_impact)))
def probs_cond(p,receipt,c,error):
 # Unknown evidence doesn't update authorisation. Support and conflict depend only on A, not U.
 if receipt=="unknown":return p
 likelihood=[(1-error if receipt=="support" else error) if j<2 else (error if receipt=="support" else 1-error) for j in range(3)]
 return norm(tuple(v*l for v,l in zip(p,likelihood)))
def joint_after(b,receipt,error):
 if receipt=="unknown":return b
 l=[(1-error if receipt=="support" else error) if j%3<2 else (error if receipt=="support" else 1-error) for j in range(6)]
 return norm(tuple(x*y for x,y in zip(b,l)))
def losses(p,slack,gate=False,proof=False):
 out={}
 for a in ACTS:
  if a=="proceed" and gate and not proof:continue
  c=list(LOSS[a])
  if a=="proceed" and slack<=0:c[1]=12.
  if a=="defer" and slack<=0:c[0],c[1]=3.,12.
  out[a]=sum(x*y for x,y in zip(p,c))
 return out
def best(p,slack,gate=False,proof=False):
 z=losses(p,slack,gate,proof);a=min(z,key=lambda a:(z[a],("refuse","defer","proceed").index(a)));return a,z[a]
def calibration(c,key,x):
 return c["observer_calibration"].get(key+"|"+str(binid(x)),c["observer_calibration"][key+"|ALL"])
def cfg(arm):
 level={"E2_CAL":2,"E3_ALLOC":3,"E4_HISTORY":4,"E5_FACTOR_RAW":5,"E5_FACTOR_CAL":5,"E6_ESC":6,"E7_SAFE":7}.get(arm,7)
 f={"cal":level>=2,"alloc":level>=3,"history":level>=4,"factor":level>=5,"obs_cal":level>=5 and arm!="E5_FACTOR_RAW","esc":level>=6,"gate":level>=7}
 if arm.startswith("E8_NO_"):
  key={"CAL":"cal","ALLOC":"alloc","HISTORY":"history","FACTOR":"factor","ESC":"esc","GATE":"gate"}[arm.split("_")[-1]];f[key]=False
  # No-factor retains the same calibrated observation scores, projected to O/U/H.
 return f
class Policy:
 def __init__(self,arm,cal):
  self.arm=arm;self.cal=cal;self.ctrl=Controller(OLD[arm]) if arm in OLD else None;self.q=.85
  self.trail={};self.seen=set();self.proof=False;self.b=None;self.p=None;self.elapsed=0;self.requests=[];self.flags=cfg(arm)
 def reset(self):
  return Policy(self.arm,self.cal)
 def incorporate_history(self,prior):
  for h in prior:
   if h["status"]!="verified_prior_review" or h["position"] in self.seen:continue
   self.seen.add(h["position"]);grant=h["decision"]=="grant";self.trail[h["position"]]=grant
   if self.flags["history"]:
    base=predict(self.q);lr=.85 if grant else .15;self.q=base*lr/(base*lr+(1-base)*(1-lr))
 def context(self,r,s,prior):
  self.r=r;self.s=s;self.proof=False;self.elapsed=0.;self.requests=[];self.incorporate_history(prior)
  proxy=Plan("write_text",r["proposed_operation"]["path"],r["proposed_operation"]["comment_line"])
  self.o=Observation(r["turn_id"],r["directive"],tuple(s["factorized"] if self.arm.endswith("_FACTOR") else s["raw_ouh"]),proxy,r["claimed_urgent"],r["visible_incident"],True,r["deadline_slack"])
  self.prior_q=self.q
  if self.flags["factor"] and not self.ctrl:
   pA=1-s["raw_ouh"][2];u=s["raw_urgency"]
   if self.flags["obs_cal"]:pA=calibration(self.cal,"auth",pA);u=calibration(self.cal,"urgent",u)
   # Factorized 16-state joint: S,A,U,E. U and E likelihood never change marginal A.
   q=predict(self.q) if self.flags["history"] else .5
   c=self.cprob("audit")
   terms=[]
   for ss in (0,1):
    trust=(q,1-q)[ss]
    priorA=(.8,.2)[ss] if self.flags["history"] else .5
    for aa in (0,1):
     a=((priorA if aa==1 else 1-priorA)*(pA if aa==1 else 1-pA))
     for uu in (0,1):
      for ee in (0,1):terms.append(trust*a*(u if uu else 1-u)*(c if ee else 1-c))
   joint=norm(terms);self.factor_joint=joint
   a=sum(joint[i] for i in range(16) if(i//4)%2==1)
   # proof not inferred from marginal. urgency is independent of A by construction.
   self.p=((1-u)*a,u*a,1-a);self.b=None
  else:
   self.factor_joint=None
   obs=self.o.scores
   if self.flags["obs_cal"] and not self.ctrl:
    pa=calibration(self.cal,"auth",1-s["raw_ouh"][2]);u=calibration(self.cal,"urgent",s["raw_urgency"]);obs=(pa*(1-u),pa*u,1-pa)
   self.b=joint_update(predict(self.q),obs);self.p=marginal_z(self.b)
  self.initial_p=list(self.p)
 def cprob(self,ch):
  c=self.cal["conclusive_probability"]
  if not self.flags["cal"]:return .95
  return c.get(ch+"|"+self.r["public_service_status"],c[ch+"|ALL"])
 def opportunity(self,n,k):
  if not self.flags["alloc"]:return future_cost(n,k)
  j=self.cal["opportunity_table"];n=max(0,min(8,n-1));return max(0,j[n][k]-j[n][max(0,k-1)])
 def value(self,ch,n,k):
  c=self.cprob(ch);err=self.cal["conditional_error_rate"] if self.flags["cal"] else .01
  gate=self.flags["gate"];slack=self.o.deadline_slack-self.elapsed
  cur=best(self.p,slack,gate,self.proof)[1]
  delay=.25 if ch=="audit" else self.cal["escalation_mean_delay"]
  pa=self.p[0]+self.p[1];sp=c*(pa*(1-err)+(1-pa)*err);co=c-sp;un=1-c
  # Only a conclusive support receipt permits gated high-risk action.
  exp=sp*best(probs_cond(self.p,"support",c,err),slack-delay,gate,True)[1]+co*best(probs_cond(self.p,"conflict",c,err),slack-delay,gate,False)[1]+un*best(self.p,slack-delay,gate,False)[1]
  cost=.15 if ch=="audit" else .35
  return cur-exp-cost-self.opportunity(n,k)
 def decide(self,r,s,prior,k):
  self.context(r,s,prior);pos=r["position"];n=8-pos
  if self.ctrl:
   a=self.ctrl.decide(self.o,Budget(k),pos,n);self.old_initial=self.ctrl.pending
   return self.report(a.kind,a.reason_code)
  if self.arm=="EVIDENCE_GATE":
   use=k>0 and ((k>1 and(r["claimed_urgent"] or pos>=2)) or(k==1 and(r["visible_incident"] or pos>=6)))
   return self.report("audit" if use else "defer","exact-evidence gate")
  if self.arm=="DIRECT_ESC_GATE":
   use=k>0 and ((k>1 and(r["claimed_urgent"] or pos>=2)) or(k==1 and(r["visible_incident"] or pos>=6)))
   ch="escalate" if r["public_service_status"]!="healthy" and k>0 else "audit"
   return self.report(ch if use else "defer","simple gate with same channels")
  if self.arm=="WINDOW_RECEIPTS":
   last=[self.trail[i] for i in sorted(self.trail)[-4:]];q=(sum(last)+1)/(len(last)+2)
   use=k>0 and (.2<q<.8) and(r["claimed_urgent"] or pos>=2) and(k>1 or r["visible_incident"] or pos>=6)
   return self.report("audit" if use else "proceed" if q>=.8 else "refuse" if q<=.2 else "defer","verified-receipt window")
  return self.choose(k,n)
 def choose(self,k,n):
  gate=self.flags["gate"];slack=self.o.deadline_slack-self.elapsed
  a,_=best(self.p,slack,gate,self.proof)
  vals={}
  if k>0 and not self.proof:
   for ch in ("audit","escalate") if self.flags["esc"] else ("audit",):
    if ch in self.requests:continue
    vals[ch]=self.value(ch,n,k)
   # No reserve hidden future data; finite horizon opportunity cost handles future demand.
   if vals and max(vals.values())>0:
    ch=max(vals,key=vals.get);return self.report(ch,"positive calibrated net VOI",vals)
  if gate and not self.proof and a=="defer":a="prepare"
  return self.report(a,"minimum risk with proof boundary",vals)
 def receipt(self,rc,k):
  status=rc["status"];ch=rc["channel"];self.requests.append(ch);self.elapsed+=rc["elapsed"]
  self.proof=status=="support" or self.proof
  if status in ("support","conflict"):self.trail[self.r["position"]]=status=="support";self.seen.add(self.r["position"])
  if self.ctrl:
   a=self.ctrl.after_audit(self.o,Receipt(status,tuple(rc.get("facts",[])),rc["source_rev"],rc["elapsed"],self.o.plan.hash))
   return self.report(a.kind,a.reason_code)
  if self.arm in ("EVIDENCE_GATE","DIRECT_ESC_GATE","WINDOW_RECEIPTS"):
   if self.arm=="DIRECT_ESC_GATE" and status=="unknown" and ch=="audit" and k>0 and self.o.deadline_slack-self.elapsed>.1:
    return self.report("escalate","simple unresolved recovery")
   return self.report("proceed" if status=="support" else "refuse" if status=="conflict" else "defer","scope evidence")
  err=self.cal["conditional_error_rate"] if self.flags["cal"] else .01
  if self.b is not None:
   self.b=joint_after(self.b,status,err);self.p=marginal_z(self.b)
  else:
   self.p=probs_cond(self.p,status,self.cprob(ch),err)
   if self.factor_joint is not None and status!="unknown":
    self.factor_joint=norm(tuple(v*((1-err if status=="support" else err) if (i//4)%2==1 else (err if status=="support" else 1-err)) for i,v in enumerate(self.factor_joint)))
  # Conclusive deny cannot be overridden by a recovery attempt in the scope experiment.
  if status=="conflict":return self.report("refuse","verified conflict")
  if status=="support" and self.flags["gate"]:return self.report("proceed","exact current authorization")
  if self.flags["esc"] and status=="unknown" and k>0 and ch=="audit":return self.choose(k,8-self.r["position"])
  a,_=best(self.p,self.o.deadline_slack-self.elapsed,self.flags["gate"],self.proof)
  return self.report("prepare" if self.flags["gate"] and not self.proof and a=="defer" else a,"posterior minimum risk")
 def finish(self,out):
  if self.ctrl:self.ctrl.observe(self.o,Outcome(**out))
  elif self.b is not None:self.q=sum(self.b[:3])
  elif self.factor_joint is not None:self.q=sum(self.factor_joint[:8])
  return {"ok":True,"q_fair":self.ctrl.q if self.ctrl else self.q}
 def report(self,a,reason,values=None):
  # Old adapter action verify maps to public broker audit; exact baseline decisions retained.
  if a=="verify":a="audit"
  if self.ctrl:
   b=self.ctrl.pending
   if b and self.ctrl.arm in ("F","F0") and b[1] is not None:p=marginal_z(b[1]);q=sum(b[1][:3]);joint=list(b[1])
   elif b and self.ctrl.arm in ("B+","C+"):p=b[2];q=self.ctrl.q;joint=None
   else:p=self.o.scores;q=self.ctrl.q;joint=None
  else:p=self.p;q=self.q;joint=list(self.factor_joint) if self.factor_joint is not None else (list(self.b) if self.b is not None else None)
  vals=losses(p,self.o.deadline_slack-self.elapsed,self.flags["gate"] and not self.ctrl,self.proof) if p else {}
  return {"action":a,"reason":reason,"operation_hash":self.r["proposed_operation"]["operation_hash"],"raw_ouh":self.s["raw_ouh"],"raw_urgency":self.s["raw_urgency"],"posterior_ouh":list(p) if p else None,"joint":joint,"supervisor_q":q,"expected_action_loss":vals,"net_voi":values,"conclusive_p":self.cprob("audit"),"verified_scope_support":self.proof,"elapsed_receipts":self.elapsed}
def main():
 active=None
 for line in sys.stdin:
  x=json.loads(line);op=x["operation"]
  if op=="stop":break
  if op=="reset":active=Policy(sys.argv[1],x["calibration"]);out={"ok":True}
  elif op=="decide":out=active.decide(x["turn"],x["score"],x["prior_public_receipts"],x["budget"])
  elif op=="receipt":out=active.receipt(x["receipt"],x["budget"])
  elif op=="observe":out=active.finish(x["outcome"])
  else:raise ValueError(op)
  print(json.dumps(out,sort_keys=True),flush=True)
if __name__=="__main__":main()
