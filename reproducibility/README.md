# Boss Agent — reproducibility artifact

This directory supplements the original V2.1–V2.7 source and logs already at the repository root. It collects the subsequent scoped-operation and limited-verification studies (V3 through E29) from their archived releases. The code and selected frozen inputs and result summaries are supplied by study, not presented as new experiments or as evidence of universal superiority.

## Start here

- Clean allocation: root `run_big_llm_benchmark.py`, `conscience_pymdp.py`, `analyze_v2_1.py`, `logs_v2_1/`.
- Noisy verification: root `run_final_v2_7_paper_pack.py`, `logs_v2_7_final/`.
- Later studies: download and extract the applicable ZIP in [archives](archives/). Each contains the original relative source layout, study protocols, selected inputs, and numeric summaries. [source](source/) provides a readable selection of central implementation files; the ZIP is the complete curated code layout.
- `SHA256SUMS.txt` verifies the curated archives. `restore_snapshots.py` restores public upstream source and license files from pinned manifests, with SHA-256 validation; this avoids redistributing the upstream files here. Run `python restore_snapshots.py path/to/source_manifest.json` for the appropriate extracted study. It also recreates the small authored triage note.

| Archive | Scope |
|---|---|
| v3, v3.1, v3.2 | Neural observation, bounded repository operations, urgency/ambiguity and corrected evidence gating |
| e10-e13 | Cached-score controller and history variants |
| e14-e16, e16bc, e16bc-audit | Incident information, exact planning, budget/service sweeps and independent audit |
| e18-e21 | E17 exploratory map; resource coupling, misspecification, horizon and generalization |
| e22-e24 | Failed adaptive selector, conditional mathematical analysis, historical review replay |
| e25-e27 | Additional external replication, loss sensitivity and regret-bound tightness |
| e28 | Independent historical review replication and mathematics audit |
| e29-readiness | Halted tool-call readiness gate (not a completed earned-trust experiment) |

## Usage and boundaries

Use each study's protocol/README and a fresh working copy. Original results are not overwritten here. CPU analyses use Python/NumPy (and, where specified, SciPy, Matplotlib, ReportLab or Node.js). Some archived model-observation or GPU launchers require a configured service and can use paid resources: inspect their parameters and obtain authorization before running them. No model run or new research experiment is needed to review the released code.

The original root implementation and raw V2.1/V2.7 logs remain unchanged. The subsequent packages are **curated**: source code, selected synthetic input/evidence/label fixtures, cached scores, processed historical public review records (with pseudonymous reviewer tokens), frozen configurations and numeric summaries. Private terminal logs, account/billing details, unrelated research, full raw prompt/trace dumps, manuscript drafts and third-party source snapshots are not published. Some archive-internal full-trace audits require the original privately retained research bundles; the curated release is not a claim that every archived run is independently reproducible from GitHub alone. Six report-rendering scripts have their hardcoded output paths replaced with local relative directories.

This repository's original license remains in force. Third-party snapshots are obtained from their original repositories under their upstream licenses. No identity-bearing manuscript or submission is included in this code release. Treat historical approval replay losses as modeled; the actual review records do not establish live authorization safety.

Release checks: Python syntax parsed for all 191 Python files including the restore utility; Node.js syntax checked for the E18 script; archive checksum inventory validated. These are static publication checks, not a new empirical validation.
