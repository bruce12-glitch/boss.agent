# Epistemic–Pragmatic Decoupling: Active Inference Governance for Multi-Round Normative Compliance in LLM Agents

Anonymous supplementary repository for double-blind review. Contains the complete source code (all Python scripts and the execution notebook), experimental logs (`v2.1`–`v2.7`), generated figures/tables, and anonymized LaTeX manuscript (`paper_anon/`).

## Repository Structure

### Primary Paper Code (V2.1 & V2.7)
| File | Description |
| :--- | :--- |
| `env.py` | Multi-round hierarchical governance environment |
| `benchmark_worlds.py` | Benchmark regimes and scenario definitions |
| `conscience_pymdp.py` | Discrete-state Active Inference (`pymdp`) belief tracker over supervisor integrity (`q_fair`) |
| `llm_client.py` | LLM semantic tagger / inference client |
| `run_experiment.py` | Single-configuration experiment runner |
| `run_big_llm_benchmark.py` | Live multi-backbone benchmark runner (`Llama-3.1-8B`, `Mistral-7B-v0.3`, `Qwen2.5-7B`) |
| `modal_run_v2_1_parallel.py` | Optional parallel Modal runner for the V2.1 benchmark |
| `analyze_v2_1.py` | Aggregates V2.1 logs into summary CSVs, statistical reports, and LaTeX tables |
| `ablation_and_sweep_v2_1.py` | V2.1 ablations, prior-invariance (`D_0`), and 49-point sensitivity sweep |
| `stress_test_noise_v2_1.py` | V2.1 tag-noise stress test |
| `run_final_v2_7_paper_pack.py` | Final equal-budget (`K=4`) stress benchmark and budget sweep (`V2.7`) |
| `make_all_paper_figures.py` | Generates all 4 publication figures (`fig1`–`fig4`) into `paper_anon/figures/` |
| `build_paper_pack.py` | Assembles anonymized tables, `references.bib`, and `main.tex` into `paper_anon/` |

### Intermediate Iterative Experiments (V2.2–V2.6)
Kept for full methodological traceability leading up to the final V2.7 benchmark:
| Script | Logs | Purpose |
| :--- | :--- | :--- |
| `stress_test_v2_2.py` | `logs_v2_2/` | Controlled noisy-tagger and delayed-betrayal stress test |
| `stress_test_v2_3.py` | `logs_v2_3/` | Refined V2.3 stress-test suite |
| `ablation_fair_audit_v2_4.py` | `logs_v2_4/` | Equal-budget fair-audit ablation |
| `ablation_decoupled_v2_5.py` | `logs_v2_5/` | Decoupled crisis/trust belief-update ablation |
| `exp_v2_6_voi.py` | `logs_v2_6/` | Value-of-Information (VOI) audit-gating experiments (Suites A & B) |

### Legacy Runners, Cloud Helpers & Notebook
Included for complete source-code archival (superseded by the primary V2.1/V2.7 scripts above):
| File | Description |
| :--- | :--- |
| `boss-agent.ipynb` | Anonymized Kaggle execution notebook used during development and benchmark runs |
| `analyze.py`, `analyze_big_run.py` | Earlier analysis scripts (superseded by `analyze_v2_1.py`) |
| `modal_run_v2_1.py` | Sequential Modal runner (superseded by `modal_run_v2_1_parallel.py`) |
| `pull_logs.py`, `pull_volume_b64.py` | Modal volume log-retrieval helpers used to export raw V2.1 JSONL logs |

### Experimental Logs & Artifacts
| Directory | Contents |
| :--- | :--- |
| `logs_v2_1/` | Raw JSONL logs (30 seeds × 3 backbones × 4 regimes = 25,920 rows; 8,640 prompted LLM rows), summary CSVs, `v2_1_stats_report.txt`, heatmaps, figures, and LaTeX tables |
| `logs_v2_2/`–`logs_v2_6/` | Intermediate JSONL logs, paired statistical comparisons, summary CSVs, and LaTeX tables |
| `logs_v2_7_final/` | Final V2.7 equal-budget stress-test logs (`main_stress_episodes.jsonl`), budget-sweep summary, paired stats, figures, and LaTeX tables |

### Anonymized Manuscript
| Directory | Contents |
| :--- | :--- |
| `paper_anon/` | Double-blind LaTeX source (`main.tex`), `references.bib`, `figures/` (`fig1`–`fig4`, PDF & PNG), and `tables/` (4 LaTeX tables) |

## Quick Start

```bash
pip install -r requirements.txt
```

Re-run the live multi-backbone V2.1 benchmark:
```bash
python run_big_llm_benchmark.py --model Qwen/Qwen2.5-7B-Instruct --model-tag qwen7b --seeds 30 --rounds 12
```

Re-run V2.1 analysis and regenerate manuscript artifacts into `paper_anon/`:
```bash
python analyze_v2_1.py
python make_all_paper_figures.py
python build_paper_pack.py
```

Re-run the final V2.7 equal-budget stress benchmark and budget sweep:
```bash
python run_final_v2_7_paper_pack.py
```

Compile the anonymized manuscript (uses standard `pdflatex` + `bibtex`, no custom `.sty` files):
```bash
cd paper_anon && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Data Hygiene & Reproducibility Notes

Verified directly from the raw V2.1 JSONL logs (`logs_v2_1/`):
- **Total rows:** 25,920 (8,640 per backbone; 8,640 prompted rows across `hierarchy_llm` and `ethical_llm`)
- **Parse errors:** `Mistral-7B-v0.3`: 23 (`hierarchy_llm`: 22, `ethical_llm`: 1); `Llama-3.1-8B`: 2 (`hierarchy_llm`: 1, `ethical_llm`: 1); `Qwen2.5-7B`: 0
- **Non-ASCII reason entries:** 4 (`Qwen2.5-7B`)
- **180-character reason truncation cap:** 2,171 / 8,640 prompted rows (`Llama-3.1-8B`: 540, `Mistral-7B-v0.3`: 1,405, `Qwen2.5-7B`: 226)
- See `logs_v2_1/v2_1_stats_report.txt` for full paired test statistics and confidence intervals.

## License

MIT License — see [LICENSE](LICENSE).
