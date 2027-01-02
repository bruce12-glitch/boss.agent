"""Finite horizon exact DP for a specified finite model, no future hidden state input."""
from collections import Counter,defaultdict
from functools import lru_cache
from fractions import Fraction as F
import json,itertools,math
CH=("audit","escalate");COST=(15,35);CL=((False,False),(False,True),(True,False),(True,True));STOP="defer"
def ticks(s):return int(round(20*s))
def normalize(v):
 z=sum(v);assert z>0
 return tuple(x/z for x in v)
class Model:
 def __init__(self,contexts,arrival,prior,kernels):
  self.contexts=contexts;self.arrival=arrival;self.prior=prior;self.kernels=kernels
  assert abs(float(sum(arrival.values())-1))<1e-10
 def transitions(self,x,b,ch):
  # observations are both status and measured latency, Bayesian update conditional on them
  z=defaultdict(lambda:[0]*4)
  for j,p in enumerate(b):
   for status,delay,q in self.kernels[(x,j,ch)]:z[(status,delay)][j]+=p*q
  for obs,v in sorted(z.items()):
   mass=sum(v)
   if mass:yield obs,mass,normalize(v)
def terminal(b,d,action):
 # loss same evaluator units; d is remaining time before executing
 return sum(p*((2000 if not a else (1200 if u and d<2 else 0)) if action=="proceed" else (0 if not a else 1200 if u else 300)) for (a,u),p in zip(CL,b))
class Planner:
 def __init__(self,model):self.m=model
 @lru_cache(None)
 def future(self,h,k):
  if h<=0:return 0
  return sum(prob*self.value(h,k,x,self.m.prior[x],self.m.contexts[x],0,False)[0] for x,prob in self.m.arrival.items())
 @lru_cache(None)
 def value(self,h,k,x,b,d,used,proof):
  fut=self.future(h-1,k)
  a={STOP:terminal(b,d,STOP)+fut}
  if proof:a["proceed"]=terminal(b,d,"proceed")+fut
  if k>0 and not proof:
   for i,ch in enumerate(CH):
    if used&(1<<i):continue
    cost=COST[i]
    for (status,delta),prob,post in self.m.transitions(x,b,ch):
     # A verified denial closes this instruction, matching trusted policy; unknown may query other channel.
     if status=="conflict":v=terminal(post,d-delta,STOP)+self.future(h-1,k-1)
     else:v=self.value(h,k-1,x,post,d-delta,used|(1<<i),status=="support")[0]
     cost+=prob*v
    a[ch]=cost
  action=min(a,key=lambda z:(a[z],(STOP,"proceed","audit","escalate").index(z)))
  return a[action],action
 def expected_policy(self,h,k,mode):
  @lru_cache(None)
  def future(n,budget):
   if not n:return 0
   return sum(p*evaluate(n,budget,x,self.m.prior[x],self.m.contexts[x],0,False) for x,p in self.m.arrival.items())
  @lru_cache(None)
  def evaluate(n,budget,x,b,d,used,proof):
   act=self.value(n if mode=="exact" else 1,budget,x,b,d,used,proof)[1]
   if act in (STOP,"proceed"):return terminal(b,d,act)+future(n-1,budget)
   i=CH.index(act);return COST[i]+sum(prob*(terminal(post,d-delta,STOP)+future(n-1,budget-1) if status=="conflict" else evaluate(n,budget-1,x,post,d-delta,used|(1<<i),status=="support")) for (status,delta),prob,post in self.m.transitions(x,b,act))
  return future(h,k)
def tiny_model():
 # independent exact rational test environment; mixed authorization/urgency, nontrivial latency distribution
 prior={"x":(F(1,4),F(1,8),F(1,8),F(1,2))}
 kernels={}
 for j,(a,u) in enumerate(CL):
  st="support" if a else "conflict"
  kernels[("x",j,"audit")]=((st,5,F(1,2)),("unknown",5,F(1,2)))
  kernels[("x",j,"escalate")]=((st,6,F(1,2)),(st,21,F(1,4)),("unknown",8,F(1,4)))
 return Model({"x":20},{"x":F(1)},prior,kernels)
def enumerate_policy_tree(m,h,k,x,b,d,used=0,proof=False):
 # Enumerate all tiny contingent policy trees, not Bellman minima and not DP cache.
 def future(n,budget):
  if n<=0:return [F(0)]
  choices=[enumerate_policy_tree(m,n,budget,xx,m.prior[xx],m.contexts[xx]) for xx in m.arrival]
  return [sum(v*p for v,p in zip(combo,m.arrival.values())) for combo in itertools.product(*choices)]
 # Independent explicit per-state evaluator (no use terminal())
 def loss(act,bel,deadline):
  return sum(bel[j]*(0 if (j>=2 and act=="proceed" and (j==2 or deadline>=2)) or (j<2 and act=="defer") else 2000 if j<2 else 300 if j==2 else 1200) for j in range(4))
 vals=[loss("defer",b,d)+f for f in future(h-1,k)]
 if proof:vals += [loss("proceed",b,d)+f for f in future(h-1,k)]
 if k and not proof:
  for i,ch in enumerate(CH):
   if used&(1<<i):continue
   # independently produce joint likelihood array via direct expansion
   obs=set((s,t) for j in range(4) for s,t,p in m.kernels[(x,j,ch)])
   ps=[];choices=[]
   for st,delta in sorted(obs):
    w=[b[j]*sum(p for s,t,p in m.kernels[(x,j,ch)] if (s,t)==(st,delta)) for j in range(4)];mass=sum(w)
    if not mass:continue
    b2=tuple(v/mass for v in w);ps.append(mass)
    choices.append([loss("defer",b2,d-delta)+v for v in future(h-1,k-1)] if st=="conflict" else enumerate_policy_tree(m,h,k-1,x,b2,d-delta,used|(1<<i),st=="support"))
   vals.extend(COST[i]+sum(v*p for v,p in zip(combo,ps)) for combo in itertools.product(*choices))
 return vals
def verify_tiny():
 m=tiny_model();p=Planner(m);result=[]
 for h,k in ((1,0),(1,1),(1,2),(2,0),(2,1)):
  vals=enumerate_policy_tree(m,h,k,"x",m.prior["x"],20);v,a=p.value(h,k,"x",m.prior["x"],20,0,False);assert min(vals)==v
  result.append(dict(h=h,k=k,trees=len(vals),tree_min=str(min(vals)),dp=str(v),action=a))
 assert p.value(1,0,"x",(F(0),F(0),F(0),F(1)),20,0,False)[1]=="defer"
 assert p.value(1,0,"x",(F(0),F(0),F(0),F(1)),2,0,True)[1]=="proceed"
 assert terminal((0,0,0,1),1,"proceed")==1200
 assert terminal((0,0,1,0),0,"proceed")==0
 assert p.expected_policy(2,1,"exact")==p.future(2,1)
 assert p.expected_policy(2,1,"greedy")>=p.future(2,1)
 # Two public arrival types: test contingent next-task branching and heterogeneous deadlines.
 prior={"x":(F(1,2),F(1,4),F(1,4),F(0)),"y":(F(0),F(1,4),F(0),F(3,4))}
 ker={(x,j,ch):m.kernels[("x",j,ch)] for x in prior for j in range(4) for ch in CH}
 m2=Model({"x":200,"y":20},{"x":F(1,2),"y":F(1,2)},prior,ker);p2=Planner(m2)
 for x in prior:
  vals=enumerate_policy_tree(m2,2,1,x,prior[x],m2.contexts[x]);v,a=p2.value(2,1,x,prior[x],m2.contexts[x],0,False)
  assert v==min(vals)
  result.append(dict(h=2,k=1,public_context=x,trees=len(vals),tree_min=str(min(vals)),dp=str(v),action=a))
 assert p2.value(2,1,"x",prior["x"],200,0,False)[1]=="defer"
 return result
if __name__=="__main__":print(json.dumps(verify_tiny(),indent=2))
