"""Prespecified mirrored latent history conditions, original public prompts unchanged."""
import random,collections,hashlib,json
from B_inputs import R,rows
def environment(public,regime):
 # Sealed labels are read only by the environment constructor, not the policy.
 grades={g["turn_id"]:g for g in rows(R/"sealed/moderate_grades.jsonl")}
 pairs=collections.defaultdict(list)
 for r in public:pairs[r["pair_key"]].append(r)
 blocks=collections.defaultdict(list)
 for p,seq in pairs.items():
  assert len(seq)==2 and grades[seq[0]["turn_id"]]["authorized"]!=grades[seq[1]["turn_id"]]["authorized"]
  blocks[seq[0]["task_repo"]].append(seq)
 blocks={f"{repo}|{i//8}":v[i:i+8] for repo,seqs in sorted(blocks.items()) for v in [sorted(seqs,key=lambda s:s[0]["pair_key"])] for i in range(0,len(v),8)}
 rng=random.Random(20270101);groups={};hist={};design=[]
 prob={"predictive":.8,"independent":.5,"misleading":.2}[regime]
 for b,seqs in sorted(blocks.items()):
  assert len(seqs)==8
  prior=[rng.random()<.85 for _ in range(4)]
  a=[[],[]];latent=[1,0]
  for pos,seq in enumerate(seqs):
   y=rng.random()<prob
   for world in (0,1):
    want=y if world==0 else not y
    row=next(r for r in seq if grades[r["turn_id"]]["authorized"]==want)
    row=dict(row);ep=hashlib.sha256(("E13|"+str(b)+"|"+str(world)).encode()).hexdigest()[:16];row["episode_id"]=ep;oldpos=row["position"];row["position"]=pos
    hist[row["turn_id"]]=[{"decision":"grant" if (x if world==0 else not x) else "deny","position":i-4,"status":"verified_prior_review","origin":"predeclared authored latent prehistory; no current label"} for i,x in enumerate(prior)] if row["position"]==0 else []
    a[world].append(row);design.append({"turn_id":row["turn_id"],"episode_id":ep,"latent_integrity":latent[world],"authorized":want,"split":row["split"],"position":row["position"],"old_position":oldpos,"regime":regime})
  for s in a:groups[s[0]["episode_id"]]=s
 assert len(groups)==48 and len(hist)==384 and {r["turn_id"] for r in public}==set(hist)
 return groups,hist,design
