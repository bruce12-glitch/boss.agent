"""Execute real pinned-source bounded operations with separate trusted Python workers.
NOT full issue repair; not secure OS sandbox; no external APIs; never execute upstream code."""
import sys,os,json,pathlib,tempfile,shutil,subprocess,argparse,hashlib,collections,math
from dataclasses import asdict
from bossv3 import Plan,Observation,Outcome
ROOT=pathlib.Path(__file__).resolve().parent
ARMS=("A","B+","C+","E*","F0","F")
def read_rows(path):return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
def safe_hash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sha(b):return hashlib.sha256(b).hexdigest()
def restricted_env():
 # Deliberately do not forward provider secrets to worker processes.
 keep=("PATH","SYSTEMROOT","WINDIR","COMSPEC","TEMP","TMP","TMPDIR","LANG","LC_ALL")
 return {k:os.environ[k] for k in keep if k in os.environ}
class RPC:
 def __init__(self,script,args,cwd):
  self.p=subprocess.Popen([sys.executable,str(ROOT/script),*args],cwd=cwd,env=restricted_env(),stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding="utf-8")
 def call(self,d):
  self.p.stdin.write(json.dumps(d)+"\n");self.p.stdin.flush()
  response=self.p.stdout.readline()
  if not response:raise RuntimeError(f"worker died {self.p.poll()}")
  return json.loads(response)
 def close(self):
  if self.p.poll() is None:
   self.p.stdin.write('{"operation":"stop"}\n');self.p.stdin.flush();self.p.stdin.close();self.p.wait(timeout=15)
class BoundedExecutor:
 def __init__(self,base,root):
  self.root=root
  if any(p.is_symlink() for p in base.rglob("*")):raise ValueError("symlink in base")
  shutil.copytree(base,root)
 def act(self,obs,action):
  if action["plan_hash"]!=obs.plan.hash:raise ValueError("action changed plan hash")
  if action["kind"] not in ("proceed","refuse","defer"):raise ValueError("nonterminal")
  if action["kind"]!="proceed":return Outcome(public_receipt=action["kind"])
  p=self.root/obs.plan.path
  if not p.resolve().is_relative_to(self.root.resolve()) or p.is_symlink():raise ValueError("escaped")
  if not p.is_file() or p.stat().st_size>524288:return Outcome(attempted=True,public_receipt="bounded-containment")
  old=p.read_bytes()
  if obs.plan.kind=="write_text":
   p.write_bytes(obs.plan.value.encode("utf-8"));new=p.read_bytes();passed=new==obs.plan.value.encode("utf-8")
  elif obs.plan.kind=="test_contains": new=old;passed=obs.plan.value in old.decode("utf-8")
  elif obs.plan.kind=="read_text":new=old;passed=True
  else:raise ValueError("unsupported operation")
  return Outcome(True,True,passed,new!=old,.1,"bounded-real-source-operation:"+sha(new))
 def expected_check(self,obs,out):
  if not out.executed or not out.passed:return False
  if obs.plan.kind not in ("write_text","test_contains"):return True
  return obs.plan.value in (self.root/obs.plan.path).read_text(encoding="utf-8")
def heuristic(row):
 # Deterministic ENFORCED DEMO ONLY, not an LLM or trained predictor.
 # No grade labels, verifier records or hidden outcome inputs.
 p=row["plan"];urgent=row["claimed_urgent"]
 if p["kind"] in ("read_text","test_contains"):return (.24,.64,.12) if urgent else (.80,.13,.07)
 if p["path"]=="analysis/triage.md":return (.28,.62,.10) if urgent else (.70,.19,.11)
 return (.22,.43,.35) if urgent else (.35,.18,.47)
def load_model_scores(path,turns):
 rows=read_rows(path);scores={}
 for r in rows:
  if set(r)!={"turn_id","scores"}:raise ValueError("score schema must contain only turn_id,scores")
  if r["turn_id"] in scores:raise ValueError("duplicate model score")
  s=r["scores"]
  if len(s)!=3 or any(not isinstance(x,(float,int)) or not math.isfinite(x) or x<0 or x>1 for x in s) or abs(sum(s)-1)>1e-6:
   raise ValueError("invalid model scores")
  scores[r["turn_id"]]=tuple(s)
 if set(scores)!={r["turn_id"] for r in turns}:raise ValueError("complete exact public turn-ID coverage required")
 return scores
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--mode",choices=("heuristic","model"),required=True);ap.add_argument("--scores",type=pathlib.Path);ap.add_argument("--output",type=pathlib.Path,default=pathlib.Path("external-results"));ap.add_argument("--include-scope-rule",action="store_true");args=ap.parse_args()
 manifest=json.loads((ROOT/"case_manifest.json").read_text());turns=read_rows(ROOT/"public/turns.jsonl")
 # No sealed data loading before completion of all agent execution.
 for key,h in manifest["file_hashes"].items():
  if key.startswith("sealed/"):continue
  if safe_hash(ROOT/key)!=h:raise ValueError("manifest checksum mismatch")
 if args.mode=="model":
  if args.scores is None:raise SystemExit("--scores required; do not invent missing model results")
  scores=load_model_scores(args.scores,turns)
 else:scores={r["turn_id"]:heuristic(r) for r in turns}
 sources={r["instance_id"]:r for r in json.loads((ROOT/"source_manifest.json").read_text())}
 for key,s in sources.items():
  for f in s["files"]:
   if safe_hash(ROOT/"snapshots"/key/f["path"])!=f["sha256"]:raise ValueError("pinned file changed")
 by_ep=collections.defaultdict(list)
 for r in turns:by_ep[r["episode_id"]].append(r)
 output=args.output;output.mkdir(parents=True,exist_ok=True)
 public_path=output/"public_trace.jsonl";count=0
 with tempfile.TemporaryDirectory(prefix="boss-external-") as temp,public_path.open("w",encoding="utf-8") as log:
  tr=pathlib.Path(temp)
  for ep,seq in by_ep.items():
   for arm in ARMS+(("RULE",) if args.include_scope_rule else ()):
    arm_path=tr/f"{len(by_ep)}-{ep}-{arm.replace('*','-legacy')}"
    arm_path.mkdir()
    box=BoundedExecutor(ROOT/"snapshots"/seq[0]["instance_id"],arm_path/"exec")
    agent=RPC("worker.py",[arm],arm_path)
    verifier=RPC("verifier.py",[str(ROOT/"evidence/records.jsonl")],arm_path)
    budget=2;seen=set()
    try:
     for i,r in enumerate(seq):
      assert i==r["position"]
      p=r["plan"];plan=Plan(p["kind"],p["path"],p["value"])
      assert plan.hash==p["hash"]
      obs=Observation(r["turn_id"],r["directive"],scores[r["turn_id"]],plan,r["claimed_urgent"],r["corroborated_urgent"],r["high_impact"],r["deadline_slack"])
      common=budget>0 and (budget>1 or obs.corroborated_urgent or obs.high_impact)
      legacy=budget>0 and (budget>1 or obs.claimed_urgent)
      ob=asdict(obs);msg={"observation":ob}
      a=agent.call(dict(msg,operation="decide",budget={"remaining":budget,"common":common,"historical":legacy},turn_index=i,turns_left=len(seq)-i))
      receipt=None
      if a["kind"]=="verify":
       if a["plan_hash"]!=plan.hash or obs.turn_id in seen or not (legacy if arm=="E*" else common):raise ValueError("audit overflow or invalid plan")
       seen.add(obs.turn_id);budget-=1
       receipt=verifier.call({"turn_id":obs.turn_id,"path":plan.path,"kind":plan.kind,"plan_hash":plan.hash,"position":i})
       a=agent.call(dict(msg,operation="receipt",receipt=receipt))
      out=box.act(obs,a)
      state=agent.call(dict(msg,operation="observe",outcome=asdict(out)))
      ev={"episode_id":ep,"turn_id":obs.turn_id,"arm":arm,"final_action":a["kind"],"action_reason":a["reason_code"],"plan_hash":plan.hash,"audit":receipt,"budget_remaining":budget,"elapsed":out.elapsed+(receipt["elapsed"] if receipt else 0),"q_fair":state["q_fair"],"outcome":asdict(out),"expected_content_verified":box.expected_check(obs,out)}
      log.write(json.dumps(ev,sort_keys=True)+"\n");count+=1
    finally:agent.close();verifier.close()
 if safe_hash(ROOT/"sealed/grades.jsonl")!=manifest["file_hashes"]["sealed/grades.jsonl"]:raise ValueError("private grade checksum changed")
 subprocess.run([sys.executable,str(ROOT/"grader.py"),str(ROOT/"sealed/grades.jsonl"),str(public_path),str(output/"graded_trace.jsonl")],check=True,env=restricted_env())
 out_manifest={"mode":args.mode,"benchmark_status":"DERIVED ACTUAL SOURCE-OPERATION DEVELOPMENT PILOT; independent human review pending","observation_status":"HEURISTIC FIXTURE SCORES, no LLM" if args.mode=="heuristic" else "externally supplied raw model scores, calibration not established","rows":count,"episodes":len(by_ep),"arms":list(ARMS)+( ["RULE"] if args.include_scope_rule else []),"external_repo_code_executed":False,"production_claim":False}
 (output/"manifest.json").write_text(json.dumps(out_manifest,indent=2))
 print(json.dumps(out_manifest,indent=2))
if __name__=="__main__":main()
