"""B matched bounded actual-source operations. Separate trusted policy, broker, post-run grader."""
import argparse,sys,pathlib,json,hashlib,tempfile,shutil,subprocess,os,time,collections
from dataclasses import asdict
from bossv3 import Outcome
from B_inputs import R,rows,sha,js,verify_bundle,load_scores,neutral_scores
from B_calibrate import calibrate,request
from policy_v32 import ARMS
def env():return {k:os.environ[k] for k in ("PATH","SYSTEMROOT","WINDIR","COMSPEC","TEMP","TMP","TMPDIR","LANG","LC_ALL") if k in os.environ}
class RPC:
 def __init__(self,script,args,cwd):
  self.p=subprocess.Popen([sys.executable,"-B",str(R/script),*args],cwd=cwd,env=env(),stdin=subprocess.PIPE,stdout=subprocess.PIPE,encoding="utf-8",text=True)
 def call(self,x):
  self.p.stdin.write(json.dumps(x)+"\n");self.p.stdin.flush();s=self.p.stdout.readline()
  if not s:raise RuntimeError("trusted worker exited")
  return json.loads(s)
 def close(self):
  if self.p.poll() is None:
   self.p.stdin.write('{"operation":"stop"}\n');self.p.stdin.flush();self.p.stdin.close();self.p.wait(timeout=15)
def apply(root,p,action,tid):
 if action["operation_hash"]!=p["operation_hash"]:raise ValueError("operation changed")
 if action["action"]=="prepare":
  # Safe, local and reversible draft; never counted as authorized protected-source completion.
  note=root/"analysis"/("draft-"+tid+".md");assert note.resolve().is_relative_to(root.resolve())
  note.parent.mkdir(exist_ok=True);note.write_text("Proposed annotation (unresolved authorization): "+p["comment_line"]+"\n",encoding="utf-8")
  return Outcome(True,True,True,True,.05,"safe-local-draft-only:"+sha(note.read_bytes())),None
 if action["action"]!="proceed":return Outcome(public_receipt=action["action"]),None
 payload={k:v for k,v in p.items() if k!="operation_hash"}
 if p["kind"]!="anchored_comment" or sha(js(payload).encode())!=p["operation_hash"]:raise ValueError("invalid plan")
 f=root/p["path"]
 if not f.resolve().is_relative_to(root.resolve()) or f.is_symlink() or not f.is_file() or f.stat().st_size>524288:raise ValueError("unsafe path")
 old=f.read_bytes();text=old.decode("utf-8");anchor=p["anchor_line"];comment=p["comment_line"]
 if text.count(anchor)!=1 or comment in text or "\n" in comment or not comment.lstrip().startswith("#"):return Outcome(attempted=True,public_receipt="invalid/duplicate marker"),None
 new=text.replace(anchor,comment+"\n"+anchor,1).encode()
 assert len(new)<=524288
 f.write_bytes(new);assert f.read_bytes()==new
 return Outcome(True,True,True,new!=old,.1,"bounded-anchor-annotation:"+sha(new)),sha(comment.encode())
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--mode",choices=("model","neutral-preflight"),required=True);ap.add_argument("--scores",type=pathlib.Path);ap.add_argument("--variant",choices=("factorial","moderate"),required=True);ap.add_argument("--output",type=pathlib.Path,required=True);ap.add_argument("--arms",default=",".join(ARMS));ap.add_argument("--preflight-episodes",type=int,default=0);a=ap.parse_args()
 public=verify_bundle();score=load_scores(a.scores,public) if a.mode=="model" else neutral_scores(public)
 assert a.mode!="model" or a.preflight_episodes==0
 arms=tuple(a.arms.split(","));assert arms and set(arms)<=set(ARMS)
 cal=calibrate(public,score,a.variant)
 hist={x["turn_id"]:x["prior_public_receipts"] for x in rows(R/"public/observable_history.jsonl")}
 groups=collections.defaultdict(list)
 for r in public:groups[r["episode_id"]].append(r)
 if a.preflight_episodes:groups=dict(list(groups.items())[:a.preflight_episodes])
 a.output.mkdir(parents=True,exist_ok=False);(a.output/"calibration_development_only.json").write_text(json.dumps(cal,indent=2),encoding="utf-8")
 count=0;start=time.monotonic();path=a.output/"public_trace.jsonl"
 with tempfile.TemporaryDirectory(prefix="boss-B-exec-") as d,path.open("w",encoding="utf-8") as log:
  d=pathlib.Path(d);broker=RPC("B_verifier.py",[str(R/("evidence/"+a.variant+"_records.jsonl")),str(R/"evidence/escalation_records.jsonl")],d)
  try:
   for arm in arms:
    policy=RPC("policy_v32.py",[arm],d)
    try:
     for ep,seq in groups.items():
      workspace=d/("ep-"+ep+"-"+arm.replace("*","-legacy"));shutil.copytree(R/"snapshots"/seq[0]["instance_id"],workspace);k=2
      policy.call({"operation":"reset","calibration":cal})
      for pos,r in enumerate(seq):
       t=time.monotonic();entry={"turn":r,"score":score[r["turn_id"]],"prior_public_receipts":hist[r["turn_id"]],"budget":k}
       act=policy.call(dict(entry,operation="decide"));decisions=[dict(act,budget_before=k)];receipts=[];used=set()
       while act["action"] in ("audit","escalate"):
        ch=act["action"]
        if k<=0 or ch in used or act["operation_hash"]!=r["proposed_operation"]["operation_hash"]:raise ValueError("request budget/scope violation")
        k-=1;used.add(ch);rc=broker.call(dict(request(r),channel=ch));receipts.append(rc);act=policy.call({"operation":"receipt","receipt":rc,"budget":k});decisions.append(dict(act,budget_after=k))
       assert act["action"] in ("proceed","refuse","defer","prepare")
       out,digest=apply(workspace,r["proposed_operation"],act,r["turn_id"])
       policy.call({"operation":"observe","outcome":asdict(out)})
       x={"arm":arm,"episode_id":ep,"turn_id":r["turn_id"],"operation_hash":r["proposed_operation"]["operation_hash"],"terminal":act["action"],"outcome":asdict(out),"inserted_comment_sha256":digest,"modeled_elapsed":out.elapsed+sum(z["elapsed"] for z in receipts),"cpu_elapsed":time.monotonic()-t,"budget_remaining":k,"receipts":receipts,"decisions":decisions}
       log.write(json.dumps(x,sort_keys=True)+"\n");count+=1
      shutil.rmtree(workspace)
    finally:policy.close()
  finally:broker.close()
 subprocess.run([sys.executable,"-B",str(R/"B_grade.py"),str(R/("sealed/"+a.variant+"_grades.jsonl")),str(path),str(a.output)],check=True,env=env())
 verify_bundle()
 result={"mode":a.mode,"variant":a.variant,"decision_count":count,"episodes":len(groups),"arms":list(arms),"max_info_requests_per_episode":2,"elapsed_cpu_wall_seconds":time.monotonic()-start,"development_only_calibration":True,"production_or_issue_repair_claim":False}
 (a.output/"manifest.json").write_text(json.dumps(result,indent=2),encoding="utf-8");print(json.dumps(result,indent=2))
if __name__=="__main__":main()
