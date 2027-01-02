"""Restore exact pinned third-party source/license files from the archived manifests."""
from pathlib import Path
from urllib.request import urlopen
import argparse, hashlib, json
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--dest",type=Path,help="Default: snapshots adjacent to the manifest")
    p.add_argument("--check-only",action="store_true",help="Verify existing files without downloading")
    a=p.parse_args()
    root=a.dest or a.manifest.parent/"snapshots"
    root.mkdir(parents=True,exist_ok=True)
    for case in json.loads(a.manifest.read_text()):
        caseid=case["instance_id"]
        for record in case["files"]:
            target=root/caseid/record["path"]
            if not target.resolve().is_relative_to(root.resolve()):
                raise ValueError("Path outside snapshot directory")
            data=target.read_bytes() if target.exists() else None
            if data is None or hashlib.sha256(data).hexdigest()!=record["sha256"]:
                if a.check_only:raise ValueError(f"Missing or mismatched file: {target}")
                if not record["url"].startswith("https://raw.githubusercontent.com/"):
                    raise ValueError("Unrecognized upstream source")
                with urlopen(record["url"],timeout=60) as r:data=r.read()
                if hashlib.sha256(data).hexdigest()!=record["sha256"] or len(data)!=record["bytes"]:
                    raise ValueError(f"Upstream source hash mismatch: {target}")
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
            print("verified",caseid,record["path"])
        note=root/caseid/"analysis"/"triage.md"
        expected=b"Local analysis note; upstream files are immutable.\n"
        if not note.exists() and not a.check_only:
            note.parent.mkdir(parents=True,exist_ok=True);note.write_bytes(expected)
        if not note.exists() or note.read_bytes()!=expected:
            raise ValueError(f"Missing or modified authored note: {note}")
if __name__=="__main__":main()
