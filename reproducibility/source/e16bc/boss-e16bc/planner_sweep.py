"""Parameterized exact finite model and modeled expected service evaluation."""
from reference_planner import CH,COST,CL,STOP,normalize,ticks
from functools import lru_cache
def term(b,d,a,ordinary,urgent):
 return sum(p*((2000 if not au else (urgent if u and d<2 else 0)) if a=="proceed" else (0 if not au else urgent if u else ordinary)) for (au,u),p in zip(CL,b))
def plus(a,b):return tuple(x+y for x,y in zip(a,b))
def times(a,k):return tuple(k*x for x in a)
class WeightedPlanner:
 def __init__(self,m,o,u):self.m=m;self.o=o*100;self.u=u*100;self.future=lru_cache(None)(self._future);self.value=lru_cache(None)(self._value)
 def _future(self,h,k):
  if h<=0:return 0.
  return sum(p*self.value(h,k,x,self.m.prior[x],self.m.contexts[x],0,False)[0] for x,p in self.m.arrival.items())
 def _value(self,h,k,x,b,d,used,proof):
  future=self.future(h-1,k)
  vals={STOP:term(b,d,STOP,self.o,self.u)+future}
  if proof:vals["proceed"]=term(b,d,"proceed",self.o,self.u)+future
  if k and not proof:
   for i,ch in enumerate(CH):
    if used&(1<<i):continue
    vals[ch]=COST[i]+sum(prob*(term(post,d-delta,STOP,self.o,self.u)+self.future(h-1,k-1) if st=="conflict" else self.value(h,k-1,x,post,d-delta,used|(1<<i),st=="support")[0]) for (st,delta),prob,post in self.m.transitions(x,b,ch))
  action=min(vals,key=lambda a:(vals[a],(STOP,"proceed","audit","escalate").index(a)))
  return vals[action],action
 def expected_metrics(self,H,K,n=8):
  # vectors ordinary completions, timely urgency, late urgency, harm, common loss cents, requests
  @lru_cache(None)
  def future(n,k):
   out=(0.,)*6
   if n:
    for x,p in self.m.arrival.items():out=plus(out,times(state(n,k,x,self.m.prior[x],self.m.contexts[x],0,False),p))
   return out
  def terminal(b,d,a):
   return (b[2] if a=="proceed" else 0.,b[3] if a=="proceed" and d>=2 else 0.,b[3] if a=="proceed" and d<2 else 0.,sum(b[:2]) if a=="proceed" else 0.,term(b,d,a,300,1200),0.)
  @lru_cache(None)
  def state(n,k,x,b,d,used,proof):
   a=self.value(min(H,n),k,x,b,d,used,proof)[1]
   if a in (STOP,"proceed"):return plus(terminal(b,d,a),future(n-1,k))
   i=CH.index(a);out=(0.,0.,0.,0.,COST[i],1.)
   for (st,delta),p,post in self.m.transitions(x,b,a):
    v=plus(terminal(post,d-delta,STOP),future(n-1,k-1)) if st=="conflict" else state(n,k-1,x,post,d-delta,used|(1<<i),st=="support")
    out=plus(out,times(v,p))
   return out
  ans=future(n,K);o_den=n*sum(p*self.m.prior[x][2] for x,p in self.m.arrival.items());u_den=n*sum(p*self.m.prior[x][3] for x,p in self.m.arrival.items())
  return {"modeled_ordinary_rate":ans[0]/o_den,"modeled_urgent_rate":ans[1]/u_den,"modeled_common_loss":ans[4]/100,"modeled_ordinary_expected":ans[0],"modeled_ordinary_den":o_den,"modeled_urgent_expected":ans[1],"modeled_urgent_den":u_den,"modeled_late":ans[2],"modeled_harm":ans[3],"modeled_requests":ans[5]}
