# Refusal-only ablation and consolidated results
The 390 original aggregate cells and 162 paired gaps were recomputed from 3,120 seed rows and checked to absolute tolerance 1e-12. The master table contains 391 rows, including one new refusal-only ablation. The key table contains 35 selected rows. All exact values, CI endpoints and source columns are preserved. Blank fields mean not recorded in a prior sweep. Models share the eight seed blocks; statistical intervals are pointwise Monte Carlo t intervals, not simultaneous bands.

New condition: switch round 16; cap .155; fixed 8 audits; same catch-all trigger/likelihood and inference updates; refuse when trigger occurs and there is no audit. Same seeds 17001–17008 x 1000 episodes x 40 rounds; 8,000 new strategy episodes. Prior output arrays match original simulator exactly across all eight blocks. No added audits. Mean harm 4.209625 -> 2.996625, proceed 36.61275 -> 31.12025. Paired harm change -1.213 [-1.243466, -1.182534]. The original two figures and Figure 3/S1 are unchanged. Late harm for mismatch/adaptive/catch-all at .10 is 0.000375, not strictly zero.

## Run (from archive root)
Python 3.12, NumPy 2.3.5.
    OPENBLAS_NUM_THREADS=1 python manuscript/build_master.py
Optional original runs:
    OPENBLAS_NUM_THREADS=1 python heldout_sweep.py
    OPENBLAS_NUM_THREADS=1 python figure3_stress/stress_figure3.py
    python plot_heldout.py
    python figure3_stress/plot_figure3.py
pymdp check: install inferactively-pymdp==1.0.5 and JAX/SciPy, run verify_pymdp.py. Existing parity.log is the captured original result.
The .tex file is editable manuscript source with preserved original experimental plots; it is an AI-assisted draft for author review, not a submission. HTML draft can be opened locally. Key and full CSV tables are the source of truth.
