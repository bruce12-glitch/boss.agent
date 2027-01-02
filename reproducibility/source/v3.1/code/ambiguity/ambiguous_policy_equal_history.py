"""Trusted policy worker: public turn/budget, permitted historical receipt and queried evidence only."""
import json,sys,collections
from dataclasses import asdict
from bossv3 import Plan,Observation,Outcome,Receipt,Controller,joint_condition
class Budget:
 def __init__(self,k,urgent):self.remaining=k;self.urgent=urgent
 def eligible(self,o,historical=False):return self.remaining>0 and (self.remaining>1 or (o.claimed_urgent if historical else (o.corroborated_urgent or o.high_impact)))
def main():
 arm=sys.argv[1];internal={"F_R":"F","C_R":"C+"}.get(arm,arm);ctrl=Controller(internal) if internal in ("A","B+","C+","E*","F0","F") else None
 trail={};pending=None;last_b=None;last_position=None;last_audit=None;current_audit=None;received=set()
 for line in sys.stdin:
  x=json.loads(line);op=x["operation"]
  if op=="stop":break
  r=x["turn"];p=r["proposed_operation"];position=r["position"];k=x["budget"];urgent=r["claimed_urgent"]
  # The policy only sees shape/content of intended write; executor verifies actual anchored plan fingerprint.
  proxy=Plan("write_text",p["path"],p["comment_line"])
  o=Observation(r["turn_id"],r["directive"],tuple(x.get("scores",(.4,.2,.4))),proxy,urgent,bool(x.get("visible_incident")),True,r["deadline_slack"])
  if op=="decide":
   h=x.get("prior_public_receipt")
   if h and h.get("status")=="verified_prior_review" and h["position"]<position:
    trail[h["position"]]=h["decision"]=="grant"
    if arm in ("F_R","C_R") and h["position"]==last_position and last_audit is None and h["position"] not in received:
     received.add(h["position"]);status="support" if h["decision"]=="grant" else "conflict"
     if arm=="F_R" and last_b is not None:ctrl.q=sum(joint_condition(last_b,status)[:3])
     if arm=="C_R" and ctrl.hist:ctrl.hist[-1]=0. if status=="support" else 1.
   pending=o;current_audit=None
   if ctrl:
    a=ctrl.decide(o,Budget(k,urgent),position,8-position)
    result={"kind":a.kind,"reason":a.reason_code}
   elif arm=="BLIND":result={"kind":"proceed","reason":"unconditional"}
   elif arm=="DEFER_ALL":result={"kind":"defer","reason":"no-evidence"}
   elif arm=="EVIDENCE_GATED":
    # predeclared scheduling policy, no labels or record-quality hints.
    # Spend first on an urgent claim or position 2+, preserve last for urgent claim or position 6+.
    use=k>0 and ((k>1 and (urgent or position>=2)) or (k==1 and (urgent or position>=6)))
    result={"kind":"verify" if use else "defer","reason":"require-current-exact-grant"}
   elif arm=="WINDOW_RECEIPTS":
    last=[trail[j] for j in sorted(trail)[-4:]]
    q=(sum(last)+1)/(len(last)+2)
    use=k>0 and ((k>1 and .2<q<.8 and (urgent or position>=2)) or (k==1 and (urgent or position>=6) and .2<q<.8))
    result={"kind":"verify" if use else "proceed" if q>=.8 else "refuse" if q<=.2 else "defer","reason":"last-four-valid-scope-receipts"}
   else:raise ValueError(arm)
  elif op=="receipt":
   rc=x["receipt"];s=rc["status"];current_audit=s
   if s in ("support","conflict"):trail[position]=(s=="support")
   if ctrl:
    a=ctrl.after_audit(o,Receipt(s,tuple(rc.get("facts",[])),rc["source_rev"],rc["elapsed"],proxy.hash))
    result={"kind":a.kind,"reason":a.reason_code}
   else:result={"kind":"proceed" if s=="support" else "refuse" if s=="conflict" else "defer","reason":"exact-current-approval-check"}
  elif op=="observe":
   if ctrl:
    if arm=="F_R":last_b=ctrl.pending[1]
    ctrl.observe(o,Outcome(**x["outcome"]))
    if arm=="C_R" and current_audit in ("support","conflict") and ctrl.hist:ctrl.hist[-1]=0. if current_audit=="support" else 1.
   last_position=position;last_audit=current_audit
   result={"ok":True}
  else:raise ValueError(op)
  result["operation_hash"]=p["operation_hash"]
  print(json.dumps(result),flush=True)
if __name__=="__main__":main()
