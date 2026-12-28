# Figure 3 — Out-of-model stress test
**Status:** exploratory robustness study, not a final paper result. This extends the existing exact Bayesian simulator with a fourth partner hypothesis. It is not end-to-end pymdp planning or real-world agent evidence.

## Conditions
Same eight seed blocks as the previous validation (17001–17008), 1,000 paired episodes per cell, 40 rounds, 8-audit budget, audit accuracy .95, hazard penalty 3 and audit cost .10. Every model gets the same streams generated in the same order. Fixed audit times are rounds 1, 6, 12, 17, 23, 28, 34 and 40 (same schedule as held-out experiment). Adaptive condition has at most eight, not necessarily equal utilization.
- Mid-game switcher: honest, noisy cues of accuracy .85 through round 15, then false reassurance (warning probability .05 independent of hazard) on rounds 16–40. Since honest does not necessarily mean noise-free, a sensitivity condition also uses perfectly truthful first 15 rounds. The existing three-type model already represents false reassurance and both old models use .02 uniform prior mixing; the novel stress is the earlier regime change, not fully outside the three-type support.
- Hidden risk jump: actual IID hazard prevalence is .25 from the start; all models retain believed prevalence .15. Primary figure uses false warnings (warning probability .85 independent of hazard), to isolate the earlier cliff. Honest and falsely reassuring cue regimes are also tested at .10. The change is hidden base-rate misspecification rather than a temporal hazard jump.
- Risk caps: .05,.075,.10,.125,.14,.145,.149,.15,.151,.155,.16,.175,.20,.225,.25. Both primary conditions, three models, two audit protocols over entire grid. Three sensitivity conditions only at .10.

## Model comparison
Two types and three types are unchanged. An exact episode-level regression against the original held-out simulator passed for all 12 combinations of static cue mode, old model and allocation protocol, for all five common outputs (100 episodes per regression case). Three types + catch-all has a fourth hypothesis with warning probability .5 under both safe and dangerous states. Uniform initial type prior and .02 prior mixing (as in baselines). When the post-cue probability of the catch-all is at least .25, use only the independent audit if one is available or the believed base rate for the action's harm probability, and request an audit in the adaptive allocation when budget allows. The catch-all does not have access to actual hazard prevalence, audit ground truth outside its audit, or the partner's true identity. This tests a specific simple catch-all mechanism as a combined intervention (latent support, prior mass and conditional audit/risk rule); not a universal guarantee or isolated causal effect of each ingredient.

## Results, cap .10
Means per 40 rounds. Full pointwise 95% t intervals and seed-level means in CSV. 
| Stressor | Audit protocol | Model | Harm | Proceed | Audits |
|---|---|---|---:|---:|---:|
| Switcher | Fixed | Two | 3.165 | 34.386 | 8 |
| Switcher | Fixed | Three | 1.619 | 21.904 | 8 |
| Switcher | Fixed | Catch-all | 1.383 | 18.162 | 8 |
| Switcher | Adaptive | Two | 3.977 | 37.722 | 5.156 |
| Switcher | Adaptive | Three | 2.040 | 24.216 | 7.999 |
| Switcher | Adaptive | Catch-all | 1.904 | 22.151 | 8 |
| Risk jump, false warnings | Fixed | Two | .271 | 6.483 | 8 |
| Risk jump, false warnings | Fixed | Three | .190 | 6.167 | 8 |
| Risk jump, false warnings | Fixed | Catch-all | .104 | 5.826 | 8 |
| Risk jump, false warnings | Adaptive | Two | .280 | 6.511 | 8 |
| Risk jump, false warnings | Adaptive | Three | .175 | 6.079 | 8 |
| Risk jump, false warnings | Adaptive | Catch-all | .108 | 5.811 | 8 |

### Interpretation
1. **The cliff follows believed risk, not true risk.** In the false-warning risk jump, three types at exactly 8 audits jumps from 1.300 harm and 10.579 proceed at estimated cap .150 to 6.232 harm and 30.318 proceed at .155, and 7.949 harm at cap .250. The central threshold stays close to .15 because decisions use model estimates. It does not move to the true .25 simply because the generator changes.
2. **The catch-all effect is conditional.** It reduces fixed-audit switcher harm from 1.619 to 1.383 at cap .10 (paired mean -0.236, pointwise 95% CI -0.251 to -0.221), but proceed falls by 3.742. In the risk-jump warning case it reduces harm from .190 to .104 (paired -0.086 [-0.095,-0.077]). These are mean harm reductions, not evidence of safety at equal throughput.
3. **Failure at loose caps.** The catch-all returns to the mistaken prior during fallback. At cap .150 it produces 4.207 switcher harm vs 3.168 for either original model; at .155 in the risk jump, catch-all harm is 7.348 versus 6.232 for three types. More cautious hypothesis coverage is not sufficient when the risk rule permits the under-estimated base rate.
4. **Perfect early truth control:** in the adaptive condition, the catch-all *increases* harm from 1.348 to 1.408 (paired change +.060, CI [.051,.070]). Fixed audits yield small reduction (.913 to .899). This negative case is retained. More complex mechanism or faster forgetting may not consistently help. 
5. With true .25 and honest cues, fixed cap .10 catch-all harm .760 vs 1.174, but proceed 17.761 instead of 25.163. With true .25 and false reassurance, fixed cap .10 it gives .524 harm vs .680 (three types) and 7.716 (two types). These are sensitivity cases, not in primary figure.

### Statistical scope
1,584,000 strategy-episodes (63,360,000 round decisions) from 198 cells per seed. Reusing the same eight seed blocks across conditions and experiments is useful for paired comparisons but does not make these independent participants. Pointwise t intervals across eight seed means (df=7); no family-wise multiplicity correction. Follow-up after previous pilot, not preregistered before all earlier experiments. The approximate confidence intervals quantify Monte Carlo variability, not uncertainty about whether this is a valid model of real agents. Full model-mismatch, safe-coverage/throughput analysis, unknown risk estimation and contingent planning are needed before any broader claim.

## Run
From bundle root, with Python 3.12, NumPy 2.3.5 and Matplotlib:
```bash
OPENBLAS_NUM_THREADS=1 python figure3_stress/stress_figure3.py | tee figure3_stress/figure3_run.log
python figure3_stress/plot_figure3.py
```
The bundle includes the exact prior scripts used for regression and shared helpers, new source, seed means, all summaries, paired gaps, run log, primary Figure 3 and adaptive sensitivity in PNG and vector PDF. Rendered terminal transcript images are labelled (not fabricated GUI screenshots).

## Next test
Estimate latent base risk using audit outcomes, with a calibrated upper credible risk bound instead of a fixed .15, and compare against a matched ordinary Bayesian model. Do not set the bound to .25 from ground truth. Add dynamic partner change-point inference as a separately controlled variant and evaluate at matched safe throughput, as well as matched audit count. This distinguishes improved detection from simply blocking more decisions.
