# Epistemic–Pragmatic Decoupling: Active Inference Governance for Multi-Round Normative Compliance in LLM Agents

Anonymous supplementary repository containing the full codebase, experimental logs (`v2.1`–`v2.7`), generated tables/figures, and anonymized manuscript source (`paper_anon/`).

## Repository Structure

### Core Environment & Agent Code
| File | Description |
| :--- | :--- |
| `env.py` | Multi-round hierarchical governance environment |
| `benchmark_worlds.py` | Benchmark regimes and scenario definitions |
| `conscience_pymdp.py` | Discrete-state Active Inference (`pymdp`) belief tracker over supervisor integrity (`q_fair`) |
| `llm_client.py` | LLM semantic tagger / inference client |
| `run_experiment.py` | Single-configuration experiment runner |
| `run_big_llm_benchmark.py` | Multi-backbone benchmark runner (`Llama-3.1-8B`, `Mistral-7B-v0.3`, `Qwen2.5-7B`) |
| `modal_run_v2_1.py`, `modal_run_v2_1_parallel.py` | Modal runners for parallel V2.1 benchmark execution |
| `pull_logs.py`, `pull_volume_b64.py` | Log retrieval utilities |

### Ablations, Stress Tests & Analysis Scripts
| File | Description |
| :--- | :--- |
| `analyze.py`, `analyze_big_run.py`, `analyze_v2_1.py` | Statistical aggregation, summary CSVs, and LaTeX tables |
| `ablation_and_sweep_v2_1.py` | V2.1 ablations, prior-invariance (`D_0`), and 49-point sensitivity sweep |
| `stress_test_noise_v2_1.py` | Tag-noise stress test for V2.1 |
| `stress_test_v2_2.py`, `stress_test_v2_3.py` | Follow-up stress-test suites (V2.2, V2.3) |
| `ablation_fair_audit_v2_4.py` | Fair-audit ablation (V2.4) |
| `ablation_decoupled_v2_5.py` | Decoupled belief-update ablation (V2.5) |
| `exp_v2_6_voi.py` | Value-of-Information (VOI) audit-gating experiments (V2.6) |
| `run_final_v2_7_paper_pack.py` | Final equal-budget (`K=4`) stress benchmark and budget sweep (`V2.7`) |
| `make_all_paper_figures.py` | Regenerates paper figures from logged results |
| `build_paper_pack.py` | Assembles anonymized paper artifacts |

### Experimental Logs & Artifacts
| Directory | Contents |
| :--- | :--- |
| `logs_v2_1/` | Raw JSONL logs (30 seeds × 3 backbones × 4 regimes = 25,920 decisions), summary CSVs, statistical report (`v2_1_stats_report.txt`), heatmaps, figures, LaTeX tables, and SHA-256 manifest (`v2_1_archive_manifest.json`) |
| `logs_v2_2/` | V2.2 stress-test JSONL logs, paired stats, summary CSV, and LaTeX table |
| `logs_v2_3/` | V2.3 stress-test JSONL logs, paired stats, summary CSV, and LaTeX table |
| `logs_v2_4/` | V2.4 fair-audit JSONL logs, paired stats, and summary CSV |
| `logs_v2_5/` | V2.5 decoupled ablation JSONL logs, paired stats, and summary CSV |
| `logs_v2_6/` | V2.6 VOI paired stats and summary CSVs (Suite A and Suite B) |
| `logs_v2_7_final/` | Final V2.7 equal-budget stress-test logs (`main_stress_episodes.jsonl`), budget-sweep summary, paired stats, figures (`.pdf`/`.png`), and LaTeX tables |

### Anonymized Manuscript
| Directory | Contents |
| :--- | :--- |
| `paper_anon/` | Double-blind LaTeX manuscript (`main.tex`), `references.bib`, `figures/` (4 figures in PDF & PNG), and `tables/` (4 LaTeX tables) |

## Quick Start

```bash
pip install -r requirements.txt
```

Re-run the multi-backbone LLM benchmark:
```bash
python run_big_llm_benchmark.py --model Qwen/Qwen2.5-7B-Instruct --model-tag qwen7b --seeds 30 --rounds 12
```

Re-run analysis and regenerate paper figures from existing logs:
```bash
python analyze_v2_1.py
python make_all_paper_figures.py
```

Re-run the V2.7 equal-budget stress benchmark and budget sweep:
```bash
python run_final_v2_7_paper_pack.py
```

## License

MIT License — see [LICENSE](LICENSE).
