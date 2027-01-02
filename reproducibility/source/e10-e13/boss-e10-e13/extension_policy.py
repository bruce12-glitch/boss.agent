"""Isolated policy extensions; imports original controller as frozen module."""
import sys,json,collections
import policy_v32 as old
from B_inputs import R,rows
from B_calibrate import calibrate,request
from B_verifier import index,verify
ARM_EXT=("E10_ALIGNED","E11_TWO_CHANNEL","E12_DELAY_CDF")
def calibrate_ext(public,scores,variant):
 c=calibrate(public,scores,variant);dev=[r for r in public if r["split"]=="development"]
 evidence=index(R/("evidence/"+variant+"_records.jsonl"));esc=index(R/"evidence/escalation_records.jsonl")
 delays=collections.defaultdict(list);benefits=[]
 for r in dev:
  s=scores[r["turn_id"]];h=s["raw_ouh"][2];u=s["raw_urgency"];p=((1-h)*(1-u),(1-h)*u,h)
  risk=min(sum(a*b for a,b in zip(p,l)) for l in ((0,0,20),(3,12,0),(1.5,4,1)))
  vals=[]
  for ch,ix,cost in (("audit",evidence,.15),("escalate",esc,.35)):
   rec=verify(ix[r["turn_id"]],request(r),ch)
   service=r["public_service_status"];status=rec["status"]
   for key in (f"{ch}|{service}|{status}",f"{ch}|ALL|{status}",f"{ch}|ALL|ALL"):delays[key].append(rec["elapsed"])
   prob=c["conclusive_probability"].get(ch+"|"+service,c["conclusive_probability"][ch+"|ALL"]);vals.append(max(0,prob*risk-cost))
  benefits.append(max(vals))
 J=[[0.]*3 for _ in range(9)]
 for n in range(1,9):
  for k in (1,2):J[n][k]=sum(max(J[n-1][k],v+J[n-1][k-1]) for v in benefits)/len(benefits)
 c.update({"two_channel_opportunity_table":J,"delay_samples_dev":dict(delays),"delay_sample_count":2*len(dev),"extension_evaluation_rows_used":0})
 return c
def aligned_losses(p,slack,gate=False,proof=False):
 out={}
 for a in old.ACTS:
  if a=="proceed" and gate and not proof:continue
  costs=(0.,12. if slack<.1 else 0.,20.) if a=="proceed" else (3.,12.,0.)
  out[a]=sum(x*y for x,y in zip(p,costs))
 return out
def aligned_best(p,slack,gate=False,proof=False):
 z=aligned_losses(p,slack,gate,proof)
 a=min(z,key=lambda a:(z[a],("defer","refuse","proceed").index(a)))
 return a,z[a]
class Policy(old.Policy):
 def __init__(self,arm,cal):
  super().__init__(arm,cal)
  if arm=="E10_ALIGNED":old.losses=aligned_losses;old.best=aligned_best
 def opportunity(self,n,k):
  if self.arm!="E11_TWO_CHANNEL":return super().opportunity(n,k)
  j=self.cal["two_channel_opportunity_table"];n=max(0,min(8,n-1));return max(0,j[n][k]-j[n][max(0,k-1)])
 def value(self,ch,n,k):
  if self.arm!="E12_DELAY_CDF":return super().value(ch,n,k)
  c=self.cprob(ch);err=self.cal["conditional_error_rate"];gate=self.flags["gate"];slack=self.o.deadline_slack-self.elapsed
  def risk(p,delta,proof):
   # Preserve base losses; deadline of proceeding includes fixed source operation .1.
   out=old.losses(p,slack-delta,gate,proof)
   if "proceed" in out and 0<slack-delta<.1:out["proceed"]+=12*p[1]
   return min(out.values())
  cur=risk(self.p,0,self.proof);pa=self.p[0]+self.p[1];sp=c*(pa*(1-err)+(1-pa)*err);co=c-sp;un=1-c
  z=0.;dist=self.cal["delay_samples_dev"];service=self.r["public_service_status"]
  for status,w,proof in (("support",sp,True),("conflict",co,False),("unknown",un,False)):
   samples=dist.get(f"{ch}|{service}|{status}") or dist.get(f"{ch}|ALL|{status}") or dist[f"{ch}|ALL|ALL"]
   p=old.probs_cond(self.p,status,c,err)
   z+=w*sum(risk(p,d,proof) for d in samples)/len(samples)
  return cur-z-(.15 if ch=="audit" else .35)-self.opportunity(n,k)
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
