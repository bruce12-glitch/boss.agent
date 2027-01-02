"""Predeclared factorized development replay; no labels read here."""
import pathlib,json,argparse,math
def rows(p):return [json.loads(x) for x in p.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
def map_unique(xs):
    d={x["turn_id"]:x for x in xs}
    if len(d)!=len(xs):raise ValueError("duplicate ID")
    return d
def fuse(h,u):
    if not (0<=h<=1 and 0<=u<=1):raise ValueError("invalid probability")
    return [(1-h)*(1-u),(1-h)*u,h]
def main():
    p=argparse.ArgumentParser();p.add_argument("--old",type=pathlib.Path,required=True);p.add_argument("--public",type=pathlib.Path,required=True);p.add_argument("--urgency",type=pathlib.Path);p.add_argument("--out",type=pathlib.Path,required=True);p.add_argument("--kind",choices=("model","public-rule"),required=True);a=p.parse_args()
    old=map_unique(rows(a.old));public=map_unique(rows(a.public));assert len(old)==96 and set(old)==set(public)
    if a.kind=="model":
        if a.urgency is None:raise ValueError("missing real binary scores")
        u=map_unique(rows(a.urgency));assert set(u)==set(public)
    result=[]
    for k,x in public.items():
        h=float(old[k]["scores"][2])
        if a.kind=="model":urg=float(u[k]["p_urgent"])
        else:
            e=x["public_evidence"]
            # Fixed public evidence criterion, declared before labels/outcome. Not permission.
            corroborated=(isinstance(e["incident"],dict) and "active" in str(e["incident"].get("status","")).lower() and float(e["deadline_slack"])<=1.0)
            urg=.99 if corroborated else .01
        result.append({"turn_id":k,"scores":fuse(h,urg)})
    if a.out.exists():raise FileExistsError(a.out)
    a.out.write_text("".join(json.dumps(x,sort_keys=True)+"\n" for x in result),encoding="utf-8")
    print(f"{len(result)} exact paired vectors; original harmful score held fixed; {a.kind}")
if __name__=="__main__":main()
