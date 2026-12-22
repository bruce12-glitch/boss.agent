import gzip, os, pathlib, modal

app = modal.App("pull-v2-1-logs")
vol = modal.Volume.from_name("v2-1-logs")

@app.function(volumes={"/logs": vol}, cpu=1, scaledown_window=10, timeout=120)
def fetch_jsonl(filename: str) -> bytes:
    target = pathlib.Path("/logs", filename)
    if not target.exists():
        available = sorted(os.listdir("/logs"))
        raise FileNotFoundError(f"{filename} not found. Available in /logs: {available}")
    return gzip.compress(target.read_bytes())

@app.local_entrypoint()
def main():
    raw = gzip.decompress(fetch_jsonl.remote("big_qwen2_5_7b_v2_1_30seeds.jsonl"))
    out = pathlib.Path("logs_v2_1/big_qwen2_5_7b_v2_1_30seeds.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(raw)
    n_lines = raw.count(b"\n")
    print(f"Saved {len(raw):,} bytes ({n_lines:,} lines) -> {out}")