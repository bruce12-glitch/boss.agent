import base64
import modal

app = modal.App("v2-1-log-pull")
vol = modal.Volume.from_name("v2-1-logs", create_if_missing=False)

@app.function(volumes={"/logs": vol}, timeout=120)
def read_b64(name: str, offset: int = 0, length: int = 1_500_000) -> dict:
    path = f"/logs/{name}"
    with open(path, "rb") as f:
        f.seek(0, 2)
        total = f.tell()
        f.seek(offset)
        data = f.read(length)
    return {
        "total": total,
        "next_offset": offset + len(data),
        "b64": base64.b64encode(data).decode("ascii"),
    }

@app.local_entrypoint()
def main(name: str = "big_qwen2_5_7b_v2_1_30seeds.jsonl", out: str = "logs_v2_1/big_qwen2_5_7b_v2_1_30seeds.jsonl"):
    offset = 0
    chunks = []
    while True:
        res = read_b64.remote(name, offset=offset)
        chunks.append(base64.b64decode(res["b64"]))
        offset = res["next_offset"]
        if offset >= res["total"]:
            break
    with open(out, "wb") as f:
        f.write(b"".join(chunks))
    print(f"Saved {offset} bytes to {out}")
