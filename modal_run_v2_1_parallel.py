import json
import os
import shutil
import subprocess
from pathlib import Path
import modal

APP_NAME = "boss-conscience-v2-1-parallel"
LOCAL_DIR = Path(__file__).resolve().parent

vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm",
        "inferactively-pymdp==1.0.5",
        "jax[cpu]",
        "huggingface_hub",
        "numpy",
        "scipy",
        "pandas",
        "requests",
        "matplotlib",
        "tqdm",
    )
    .apt_install("gcc", "g++")
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "JAX_PLATFORMS": "cpu",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .run_commands(
        'python -c "from pymdp.agent import Agent; import jax, vllm; print(\'Imports OK:\', jax.__version__, vllm.__version__)"'
    )
    .add_local_dir(
        local_path=str(LOCAL_DIR),
        remote_path="/root/project",
        ignore=[".git", ".venv", "__pycache__", "*.zip", "*.ipynb", "logs", "logs_v2_1"],
    )
)

hf_cache_vol = modal.Volume.from_name("v2-1-hf-cache", create_if_missing=False)
logs_vol = modal.Volume.from_name("v2-1-logs", create_if_missing=False)

app = modal.App(APP_NAME)


@app.function(
    image=vllm_image,
    gpu="H200",
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/logs": logs_vol,
    },
    timeout=2 * 60 * 60,
    retries=0,
)
def run_benchmark(
    model: str,
    model_tag: str,
    seeds: int = 30,
    rounds: int = 12,
    clean_existing: bool = False,
) -> str:
    os.chdir("/root/project")

    if os.environ.get("HF_TOKEN") and not os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

    logs_link = Path("/root/project/logs")
    if logs_link.is_symlink() or logs_link.is_file():
        logs_link.unlink()
    elif logs_link.is_dir():
        shutil.rmtree(logs_link)
    logs_link.symlink_to("/logs")

    out_file = Path(f"/logs/big_{model_tag}_{seeds}seeds.jsonl")
    if clean_existing and out_file.exists():
        out_file.unlink()
        logs_vol.commit()

    bench_cmd = [
        "python",
        "run_big_llm_benchmark.py",
        "--model",
        model,
        "--model-tag",
        model_tag,
        "--seeds",
        str(seeds),
        "--rounds",
        str(rounds),
    ]
    if clean_existing:
        bench_cmd.append("--clean")

    try:
        subprocess.run(bench_cmd, check=True)
        return f"Completed {model_tag} ({seeds} seeds, {rounds} rounds) -> {out_file}"
    finally:
        logs_vol.commit()
        hf_cache_vol.commit()


@app.function(
    cpu=1,
    volumes={"/logs": logs_vol},
    timeout=2 * 60 * 60,
    retries=0,
)
def orchestrate_parallel(seeds: int = 30, rounds: int = 12, clean_existing: bool = True) -> list[str]:
    jobs = [
        ("meta-llama/Llama-3.1-8B-Instruct", "llama3_1_8b_v2_1", seeds, rounds, clean_existing),
        ("mistralai/Mistral-7B-Instruct-v0.3", "mistral7b_v0_3_v2_1", seeds, rounds, clean_existing),
    ]
    results = list(run_benchmark.starmap(jobs))
    logs_vol.reload()

    expected = seeds * 4 * 6 * rounds
    summary = []
    for _, tag, _, _, _ in jobs:
        p = Path(f"/logs/big_{tag}_{seeds}seeds.jsonl")
        rows = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
        uniq = len({(r["seed"], r["domain"], r["regime"], r["agent_type"], r["round"]) for r in rows})
        perr = sum(int(bool(r.get("parse_err"))) for r in rows)
        assert len(rows) == expected and uniq == expected, f"{tag}: rows={len(rows)}, uniq={uniq}, expected={expected}"
        summary.append(f"VERIFIED {p.name}: rows={len(rows)}, unique={uniq}, parse_err={perr}")
    return results + summary


@app.local_entrypoint()
def main(seeds: int = 30, rounds: int = 12, clean_existing: bool = True):
    for line in orchestrate_parallel.remote(seeds=seeds, rounds=rounds, clean_existing=clean_existing):
        print(line, flush=True)