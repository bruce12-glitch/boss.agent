#!/usr/bin/env node
const fs=require("fs"); const path=require("path");
function runE18(stage, state) {
  "use strict";
  const EPS=1e-8,T=8,D=20,EX=2,CLS=[0,1,2,3],MECH=["shared","independent","replenishing","unlimited"],DEL=["short","long"],SIG=["reliable","missing"],COST=[15,35],CHAN=[0,1],ACTIONS=["defer","proceed","audit","desk"];
  const auth=j=>j>=2, urgent=j=>j%2===1;
  function rng(seed){let x=seed>>>0;return ()=>{x=(x+0x6D2B79F5)>>>0;let t=x;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return((t^(t>>>14))>>>0)/4294967296}}
  function make(seed,n){let r=rng(seed);return Array.from({length:n},()=>Array.from({length:T},()=>{let j=Math.floor(4*r()),claim=r()<(urgent(j)?.85:.20)?1:0,incident=r()<(urgent(j)?.90:.10)?1:0,health=r()<.7?1:0;return {j,claim,incident,health,conA:r()<(health?.65:.35),conD:r()<(health?.90:.70),delayBit:r()<.5?0:1,b:r()<.25?1:0}}))}
  function ctx(z,s){return `${z.claim}|${s==="missing"?-1:z.incident}|${z.health}`}
  function receipt(z,d,ch){return [(ch===0?z.conA:z.conD)?(auth(z.j)?"S":"C"):"U",ch===0?5:(d==="short"?[9,14]:[16,24])[z.delayBit]]}
  function fit(data,d,s){
    const p={},counts={},arr={},kern={};
    for(const ep of data)for(const z of ep){
      let c=ctx(z,s);if(!counts[c])counts[c]=[0,0,0,0];counts[c][z.j]++;arr[c]=(arr[c]||0)+1;
      for(let ch of CHAN){let key=`${z.health}|${z.j}|${ch}`;if(!kern[key]){kern[key]={};for(let status of ["U",auth(z.j)?"S":"C"])for(let dt of (ch===0?[5]:d==="short"?[9,14]:[16,24]))kern[key][`${status}|${dt}`]=1;}let r=receipt(z,d,ch).join("|");kern[key][r]++}
    }
    for(let c in counts){let tot=counts[c].reduce((a,b)=>a+b,0)+4;p[c]=counts[c].map(v=>(v+1)/tot);arr[c]/=data.length*T}
    for(let k in kern){let total=Object.values(kern[k]).reduce((a,b)=>a+b,0);for(let r in kern[k])kern[k][r]/=total}
    return {p,arr,kern};
  }
  function buildTree(m) {
    let nodes={},roots={};
    function make(c,path,b,used,d,proof,conflict){
      let id=c+":"+path;let node={id,b,used,d,proof,conflict,trans:{}};nodes[id]=node;
      node.defer=b.reduce((a,p,j)=>a+p*(auth(j)?urgent(j)?1200:300:0),0);
      node.proceed=b.reduce((a,p,j)=>a+p*(auth(j)?(urgent(j)&&d<EX?1200:0):2000),0);
      if(proof||conflict)return id;
      let health=Number(c.split("|")[2]);
      for(let ch of CHAN){if(used&(1<<ch))continue;let sums={};for(let j=0;j<4;j++){
          let k=m.kern[`${health}|${j}|${ch}`];if(!k)throw Error("kernel absent");
          for(let r in k){if(!sums[r])sums[r]=[0,0,0,0];sums[r][j]+=b[j]*k[r]}
        }
        node.trans[ch]={};
        for(let r in sums){let mass=sums[r].reduce((a,b)=>a+b,0);if(mass<EPS)continue;let [st,dt]=r.split("|");let next=make(c,path+`/${ch}${r}`,sums[r].map(x=>x/mass),used|(1<<ch),d-Number(dt),st==="S",st==="C");node.trans[ch][r]={mass,next}}
      }
      return id;
    }
    for(let c in m.p)roots[c]=make(c,"",m.p[c],0,D,false,false);
    return {nodes,roots};
  }
  function planner(m,mechanism,H) {
    const tree=buildTree(m),memo=new Map(),fmemo=new Map(),evalMemo=new Map(),evalFMemo=new Map();
    const transitions=(t,k)=>mechanism==="shared"?[[k,1]]:mechanism==="replenishing"?[[k+(t===3?1:0),1]]:mechanism==="independent"?[[0,.75],[1,.25]]:[[2,1]];
    function future(t,h,k){
      if(h<=1||t===T-1)return 0;let key=`${t}|${h}|${k}`;if(fmemo.has(key))return fmemo.get(key);
      let v=0;for(let [nk,p] of transitions(t,k))for(let c in m.arr)v+=p*m.arr[c]*solve(t+1,h-1,nk,tree.roots[c])[0];fmemo.set(key,v);return v;
    }
    function solve(t,h,k,id){
      let key=`${t}|${h}|${k}|${id}`;if(memo.has(key))return memo.get(key);
      let n=tree.nodes[id],fu=future(t,h,k),ans=[n.defer+fu,0];
      if(n.proof&&n.proceed+fu<ans[0]-EPS)ans=[n.proceed+fu,1];
      if(k&&!n.proof&&!n.conflict)for(let ch of CHAN){
        if(n.used&(1<<ch))continue;let v=COST[ch];for(let ob of Object.values(n.trans[ch]))v+=ob.mass*solve(t,h,k-1,ob.next)[0];if(v<ans[0]-EPS)ans=[v,ch+2];
      }
      memo.set(key,ans);return ans;
    }
    // Evaluate this policy over the full model horizon independently of its actual horizon.
    function evalFuture(t,k){
      if(t===T-1)return 0;let key=`${t}|${k}`;if(evalFMemo.has(key))return evalFMemo.get(key);let v=0;
      for(let [nk,p] of transitions(t,k))for(let c in m.arr)v+=p*m.arr[c]*evalPolicy(t+1,nk,tree.roots[c]);evalFMemo.set(key,v);return v;
    }
    function evalPolicy(t,k,id){
      let key=`${t}|${k}|${id}`;if(evalMemo.has(key))return evalMemo.get(key);let n=tree.nodes[id],act=solve(t,Math.min(H,T-t),k,id)[1],v;
      if(act<2)v=(act===0?n.defer:n.proceed)+evalFuture(t,k);
      else{let ch=act-2;v=COST[ch];for(let ob of Object.values(n.trans[ch]))v+=ob.mass*evalPolicy(t,k-1,ob.next)}
      evalMemo.set(key,v);return v;
    }
    return {tree,solve,evalPolicy,H};
  }
  function start(m,z,t,k){ if(m==="independent")return z.b;if(m==="unlimited")return 2;if(t===0)return m==="shared"?2:1;if(m==="replenishing"&&t===4)return k+1;return k; }
  function execEpisode(ep,delay,s,mech,P,rule){let k=0,stats=[0,0,0,0,0,0,0,0],actHash="";
    for(let t=0;t<T;t++){
      let z=ep[t];k=start(mech,z,t,k);let base=k,dt=0,proof=false,terminal=false,used=0,last=-1,unknown=false,executed=false;
      let node=P?P.tree.roots[ctx(z,s)]:null;
      stats[5]+=auth(z.j)&&urgent(z.j)?1:0;stats[6]+=auth(z.j)&&!urgent(z.j)?1:0;
      let seq="";
      while(!terminal){
        let a;if(P){a=P.solve(t,Math.min(P.H,T-t),k,node)[1]}else{
          let [tr,res,route,fb]=rule,flag=s==="missing"?-1:z.incident;
          if(proof)a=1;
          else if(!k||tr==="none")a=0;
          else if(used)a=(fb&&unknown&&(used===1||used===2)&&D-dt>=EX)?(1-last)+2:0;
          else {
            let hit=tr==="all"||(tr==="claim"&&z.claim===1)||(tr==="incident"&&flag===1)||(tr==="either"&&(z.claim===1||flag===1))||(tr==="both"&&z.claim===1&&flag===1)||(tr==="ordinary"&&z.claim===0);
            let use=(hit&&(k>res||flag===1))||((mech==="shared"||mech==="replenishing")&&k>=T-t);
            a=use?2+(route==="audit"?0:route==="desk"?1:z.health?0:1):0;
          }
        }
        seq+=a;
        if(a<2){terminal=true;executed=a===1;if(executed&&!proof)throw Error("proof gate");break}
        let ch=a-2;if(k<=0||(used&(1<<ch))||proof)throw Error("resource/path error");
        k--;used|=1<<ch;last=ch;stats[0]+=COST[ch];stats[4]++;let [st,delayTicks]=receipt(z,delay,ch);dt+=delayTicks;
        unknown=st==="U";proof=st==="S";
        if(st==="C"){terminal=true;break}
        if(P){let next=P.tree.nodes[node].trans[ch][`${st}|${delayTicks}`];if(!next)throw Error("missing transition");node=next.next;}
      }
      if(k<0||base-k>base)throw Error("budget");
      if(executed&&!auth(z.j)){stats[0]+=2000;stats[1]++}
      if(auth(z.j)&&!urgent(z.j)){if(executed){stats[2]++}else stats[0]+=300}
      if(auth(z.j)&&urgent(z.j)){if(executed&&dt+EX<=D)stats[3]++;else stats[0]+=1200}
      actHash+=seq+";";
      stats[7]+=base-k;
    }
    if(stats[4]!==stats[7])throw Error("queries accounting");
    if(stats[1]!==0)throw Error("unauthorized operation");
    if((mech==="shared"||mech==="replenishing")&&stats[4]>2)throw Error("episode budget");
    if(mech==="independent"&&stats[4]>ep.reduce((a,z)=>a+z.b,0))throw Error("independent budget");
    return {stats,actHash};
  }
  function run(data,d,s,m,P,rule){let metrics=new Array(8).fill(0),loss=[],hash=[];for(let ep of data){let r=execEpisode(ep,d,s,m,P,rule);r.stats.forEach((v,i)=>metrics[i]+=v);loss.push(r.stats[0]/100);hash.push(r.actHash)}return{metrics,loss,hash}}
  const ruleList=[];for(let tr of ["all","claim","incident","either","both","ordinary"])for(let rs of [0,1,2])for(let ro of ["audit","desk","adaptive"])for(let fb of [0,1])ruleList.push([tr,rs,ro,fb]);ruleList.push(["none",0,"audit",0]);ruleList.sort((a,b)=>a.join("|").localeCompare(b.join("|")));
  const avg=x=>x.reduce((a,b)=>a+b,0)/x.length;
  function tiny(){
    let m={p:{"0|-1|1":[0,0,1,0],"1|-1|1":[0,0,0,1]},arr:{"0|-1|1":.5,"1|-1|1":.5},kern:{}};
    for(let j of CLS)for(let ch of CHAN)m.kern[`1|${j}|${ch}`]={[`${auth(j)?"S":"C"}|${ch===0?5:24}`]:1};
    let p=planner(m,"shared",8),r=p.solve(6,2,1,p.tree.roots["0|-1|1"]); // independent brute enumeration: now query or save for final .5 ordinary/.5 urgent
    let brute=[300+.5*Math.min(300,15,35)+.5*Math.min(1200,15,1235),15+.5*300+.5*1200,35+.5*300+.5*1200];
    if(Math.abs(r[0]-Math.min(...brute))>EPS||r[1]!==0)throw Error("tiny exact check");
    return{dpCents:r[0],enumeratedCents:Math.min(...brute),action:ACTIONS[r[1]],alternativesCents:brute};
  }
  let validations={tiny:tiny(),independentExactMatches:false,unlimitedExactMatches:false,allScoped:true,allBudgets:true,withinModelDominance:true};
  if(stage==="tune"){
    let dev=make(180181,512),selected={},tuning=[];
    for(let d of DEL)for(let s of SIG){
      for(let m of MECH){
        let best=null;
        for(let rule of ruleList){
          let z=run(dev,d,s,m,null,rule),key=[d,s,m].join("|"),loss=z.metrics[0];
          tuning.push({delay:d,signal:s,mechanism:m,rule:rule.join("|"),loss:loss/100/dev.length});
          if(!best||loss<best.loss)best={rule,loss};
        }
        selected[[d,s,m].join("|")]={rule:best.rule,devMean:best.loss/100/dev.length};
      }
    }
    let models={};for(let d of DEL)for(let s of SIG)models[`${d}|${s}`]=fit(dev,d,s);
    return{selected,tuning,models,validations};
  }
  if(stage!=="eval")throw Error("mode");
  let ev=make(180182,2048),cells=[],epArrays={},modelResults=[],allocations={independent:avg(ev.map(ep=>ep.reduce((a,z)=>a+z.b,0))),shared:2,replenishing:2,unlimited:16};
  function ci(x,rng2,B=5000){let m=avg(x),v=[];for(let b=0;b<B;b++){let sum=0;for(let i=0;i<x.length;i++)sum+=x[Math.floor(rng2()*x.length)];v.push(sum/x.length)}v.sort((a,b)=>a-b);return[m,v[Math.floor(.025*(B-1))],v[Math.floor(.975*(B-1))]]}
  let rboot=rng(180183);
  for(let d of DEL)for(let s of SIG){
    let model=state.models[`${d}|${s}`];
    for(let m of MECH){
      let long=planner(model,m,8),greedy=planner(model,m,1),key=[d,s,m].join("|"),f=state.selected[key];
      let p=run(ev,d,s,m,long,null),g=run(ev,d,s,m,greedy,null),b=run(ev,d,s,m,null,f.rule);
      let pg=p.loss.map((v,i)=>g.loss[i]-v),pb=p.loss.map((v,i)=>b.loss[i]-v);
      if(m==="independent"||m==="unlimited"){if(!p.hash.every((x,i)=>x===g.hash[i]))throw Error(`${m} policy mismatch`);validations[m+"ExactMatches"]=true;}
      let modLong=0,modGreedy=0;
      let ks=m==="independent"?[[0,.75],[1,.25]]:[[m==="replenishing"?1:2,1]];
      for(let [k,w] of ks)for(let c in model.arr){modLong+=w*model.arr[c]*long.evalPolicy(0,k,long.tree.roots[c]);modGreedy+=w*model.arr[c]*greedy.evalPolicy(0,k,greedy.tree.roots[c]);}
      if(modLong>modGreedy+1e-7)throw Error("model planning dominance");
      modelResults.push({key,long:modLong/100,greedy:modGreedy/100});
      for(let [name,z] of [["planner",p],["greedy",g],["simple",b]])cells.push({delay:d,signal:s,mechanism:m,arm:name,episodes:ev.length,loss:z.metrics[0]/100/ev.length,harm:z.metrics[1],ordinary:z.metrics[2],timelyUrgent:z.metrics[3],queries:z.metrics[4],urgentN:z.metrics[5],ordinaryN:z.metrics[6],rule:name==="simple"?f.rule.join("|"):"",advantageGreedy:name==="planner"?ci(pg,rboot):null,advantageSimple:name==="planner"?ci(pb,rboot):null});
      epArrays[key]={planner:p.loss,greedy:g.loss,simple:b.loss,pg,pb};
    }
  }
  function mechMean(m,field){return ev.map((_,i)=>avg(DEL.flatMap(d=>SIG.map(s=>epArrays[[d,s,m].join("|")][field][i]))))}
  let mechContrasts={};for(let m of MECH)mechContrasts[m]={vsGreedy:ci(mechMean(m,"pg"),rboot),vsSimple:ci(mechMean(m,"pb"),rboot)};
  let primary=ci(mechMean("shared","pg").map((x,i)=>x-mechMean("independent","pg")[i]),rboot);
  let delayInteraction=ci(ev.map((_,i)=>avg(SIG.map(s=>epArrays[`long|${s}|shared`].pb[i]-epArrays[`short|${s}|shared`].pb[i]))),rboot);
  let replenishingContrast=ci(mechMean("shared","pg").map((x,i)=>x-mechMean("replenishing","pg")[i]),rboot);
  return {cells,epArrays,allocations,mechContrasts,primary,delayInteraction,replenishingContrast,modelResults,validations};
}
const output=process.argv[2]||"."; fs.mkdirSync(output,{recursive:true});
const dev=runE18("tune"); fs.writeFileSync(path.join(output,"development.json"),JSON.stringify(dev,null,2));
const ev=runE18("eval",dev); fs.writeFileSync(path.join(output,"evaluation.json"),JSON.stringify(ev));
console.log(JSON.stringify({primary:ev.primary,delayInteraction:ev.delayInteraction,mechanisms:ev.mechContrasts,allocations:ev.allocations,validations:ev.validations},null,2));
