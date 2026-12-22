import os
import shutil
import subprocess
from pathlib import Path
import modal

APP_NAME = "boss-conscience-v2-1"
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


@app.local_entrypoint()
def main(
    model: str = "mistralai/Mistral-7B-Instruct-v0.3",
    model_tag: str = "mistral7b_v0_3_smoke",
    seeds: int = 1,
    rounds: int = 12,
    clean_existing: bool = True,
):
    status = run_benchmark.remote(
        model=model,
        model_tag=model_tag,
        seeds=seeds,
        rounds=rounds,
        clean_existing=clean_existing,
    )
    print(status)