# Trust Under Misspecification: Reproducible Experimental Code

Research extension recorded on 27 December 2026. This folder is a self-contained synthetic CPU study; it does not change the existing Boss Agent implementation. The code, simulations, analyses, and plots were prepared with AI assistance. The study is preliminary and has not been peer reviewed.

## Start here

Use Python 3.12 in a dedicated environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
export OPENBLAS_NUM_THREADS=1
# Rebuild the consolidated table and re-run the refusal-only validation
python manuscript/build_master.py
# Recreate figures from the saved summary CSVs
python plot_heldout.py
python figure3_stress/plot_figure3.py
# Re-run the full held-out and out-of-model sweeps (CPU-intensive)
python heldout_sweep.py
python figure3_stress/stress_figure3.py
```

For the exploratory runs, see the original instructions below. For the exact held-out and stress design, see [held-out validation](HELDOUT_README.md), [Figure 3 stress test](figure3_stress/README.md), and [refusal ablation and master tables](manuscript/README.md). Synthetic summary CSVs, seed-level means and the original run logs are included. Figure output is regenerated locally; the working manuscript and screenshots are intentionally excluded.

The optional pymdp parity check requires a **separate** Python 3.12 environment with `requirements-pymdp.txt`. Set `JAX_PLATFORMS=cpu` before running `verify_pymdp.py`. No API keys or GPUs are required. The repository's existing LICENSE applies.

---

# Hidden bystander harm: exploratory CPU pilot (27 Dec 2026)

**Status:** synthetic feasibility study prepared with AI assistance before mentor review; not a validated internship paper or completed three-party active inference model. It uses a repeated transaction with a scripted partner, not a truly strategic multi-agent game. The main runs use exact vectorized Bayesian updates and myopic inspection value with an optional entropy-reduction term; pymdp 1.0.5 independently verifies a one-step utility-plus-entropy score and a four-state posterior, not the end-to-end three-party controller.

## Reproduce on CPU
Python 3.12, NumPy 2.3.5 was used for simulation. The JAX checks ran with inferactively-pymdp 1.0.5, JAX 0.12.2, SciPy 1.18.1, NumPy 2.5.5. In a fresh CPU environment:
```bash
python -m pip install numpy==2.3.5
python pilot.py
python risk_frontier.py
python stress_test.py
python robust_model.py
python summarize.py
# separately, in a JAX environment:
python -m pip install inferactively-pymdp==1.0.5 jax==0.12.2 scipy==1.18.1
JAX_PLATFORMS=cpu python verify_pymdp.py
```

## Experiments
- IPD: reimplementation of a fully observed, deterministic memory-one example based on Demekas et al., Appendix A. Identity observation model and structural transition zeros, learning rate 0.15/0.3/0.6, initial per-feasible-transition pseudocount 0.5/1, starting DD. Both agents pick max expected reward plus entropy and update Dirichlet pseudocount. All six runs reach sustained mutual cooperation; this is a qualitative reproduction, not exact replication of the published plots.
- Pilot 1: 18 combinations of base hazard prevalence (.15/.30), honest warning accuracy (.7/.85/.95), actual misleading warning probability (.65/.85/.95, assumed .85). Six strategies, 2,000 paired episodes each, 40 rounds. The persistent partner type is drawn with probability .5. Hazard is independently drawn each round; warning likelihood depends on type and H. An independently noisy audit is 95% accurate. Proceed yields 1, realized harm if H=1 is penalized by 3, audit costs .1. Protect yields 0. Neither action changes future H or partner type. Models: ignore harm; fixed honest type, with/without 8 audits; type-aware with 8 audits and information bonus 0/.25/1. The latter bonus is a heuristic illustration, not complete active-inference policy inference.
- Risk frontier: 18 conditions, 7 posterior caps (.03/.05/.10/.15/.20/.25/1), same paired seeds. Constrains estimated rather than true risk; a high cap still uses positive expected utility test.
- Stress: 288 configurations, 2,000 episodes apiece, 40 rounds. Fixed false-warning, honest-to-false-warning switch after round 20, or unmodelled false reassurance. Caps .10/1, prior mixing rates 0/.02/.1, actual risk .15/.30 with model risk .15, budgets 4/8/16/40, audit accuracies .75/.95.
- Robustness: 180 conditions, 3,000 episodes apiece, 40 rounds. Beyond two types (honest/false warning), a third false-reassurance hypothesis. Compare 0,4,8 reserved periodic audits with cap .05/.10/.20, same K=8, true risk .15/.30 versus assumed .15, honest, false warning, false reassurance, switch to reassurance, and inverted cue. Seed differs from earlier experiments but design is exploratory, not preregistered. Fixed reserved audit slots are determined before the signal stream.

Counts: 216k + 252k + 576k + 540k = 1.584m simulated strategy-episodes (63.36m decision rounds), NOT independent experiments or independent participants. Common random seeds are reused across paired strategies and many conditions. All rows are retained, including negative results. The CSV outputs are summaries, the scripts regenerate the underlying episode trajectories and per-episode aggregates. Paired intervals in pilot 1 are unadjusted normal-approximation intervals across matched episode differences; no multiple-comparison claim.

## Findings
Central condition with the misleading partner, hidden risk .15, honest accuracy .85, false-warning likelihood .85:
- fixed-trust, K=8: proceed 12.428/40, harm 0.911/40.
- type-aware, K=8: proceed 38.459/40, harm 4.783/40. Paired change harm +3.872 (approximate 95% CI 3.756–3.988); cooperation +26.031 (25.884–26.178). The harm mean rises in 17/18 grid conditions; cooperation rises in 16/18; do not generalize beyond the specified grid.
- adding a .10 cap reduces mean harm to .106 but proceed to 6.795. Threshold sweep shows a sharp transition around the base hazard rate .15. An accurately learned, completely uninformative partner supplies no new hazard evidence; if cap < prior risk, unaudited actions cannot pass the cap. With perfect known uninformative type and a single audit per action, expected safe opportunities are bounded by K times P(negative audit), when negative evidence clears the cap. This is conditional on IID hazards and no other evidence, not a universal impossibility theorem.
- entropy bonus .25 or 1 barely changes the central result, so no evidence of superiority over Bayesian inspection.
- unmodelled reassuring signal: in the robustness run, with all 8 reserved audits and .10 cap, two-type model proceeds 36.987/40 and harms 4.627/40; three-type model proceeds 9.019 and harms .442. Reduced harm trades off against permission to proceed. Under the honest condition, adding a third type also lowers cooperation (30.302 to 26.588 when all 8 audits are reserved). More hypothesis coverage is not free.
- switching and base-rate misspecification also change outcomes; the next step is risk calibration under model error, better audit allocation, and true strategy adaptation with an equally capable Bayesian planner.

## Sources
- Demekas et al., "An analytical model of active inference in the Iterated Prisoner's Dilemma": https://arxiv.org/abs/2306.15494 (Appendix A; our reimplementation chooses explicit pseudocount and initial state).
- Albarracin et al., empathy modelling (2026): https://doi.org/10.1098/rsif.2026.0208 (asymmetric prosocial preferences and exploitation are already studied).
- Mahadew & Shock, intention inference under execution noise: https://proceedings.mlr.press/v327/mahadew26a.html
- Bland & Nikiforakis, third-party externalities: https://www.sciencedirect.com/science/article/pii/S0014292115001208
- pymdp API: https://pymdp-rtd.readthedocs.io/en/main/getting-started/quickstart-jax/

No real-world or human-subject experiment; no evidence of AI consciousness, moral correctness, or novelty. Do not cite as a paper without validation. Future work: true two-agent decisions affecting a bystander, dynamic conditional plans in pymdp, stronger baselines, additional model-mismatch and risk calibration tests, analytic derivation and preregistered evaluation.
