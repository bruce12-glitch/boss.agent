# Independent seed-block validation of the misspecification pilot

This follow-up was specified after the exploratory observation that a two-type partner model fails under false reassurance. The model is not a complete active-inference implementation and the experimental hypothesis was not preregistered before the initial pilot. The eight new seeds are independently selected PRNG seeds not used during the exploratory phase.

## Protocol
- 8 seeds (17001–17008) × 1,000 episodes per seed × 40 rounds.
- 16 risk caps: 0.03, 0.05, 0.075, 0.10, 0.125, 0.14, 0.145, 0.149, 0.15, 0.151, 0.155, 0.16, 0.175, 0.20, 0.225, 0.25.
- Three actual environments: honest (warning accuracy 0.85), false-warning (warning probability 0.85 independently of hazard), and false-reassurance (warning probability 0.05 independently of hazard).
- Hazard prevalence and assumed prevalence both 0.15. Audit accuracy 0.95. Both models have the same cost 0.1 and harm loss coefficient 3. Model prior mixing 0.02. Independent audit budget K=8.
- Primary comparison fixes all eight audits at identical preselected times. Adaptive alternative allows up to eight, so usage can differ; distinguish it from primary.
- Two-type model assumes honest and false-warning modes. Three-type model additionally represents false reassurance. Both get the same observations, state/action space with respect to the hidden hazard, and same utility and estimated harm cap. Three-type model has a larger latent type support and different prior mass across types; that is the intervention. The false-reassurance likelihood is deliberately matched in the three-type model, so this is a model-coverage ablation, not a claim of out-of-distribution generalizability.
- Common random streams across models/caps make comparisons paired within seed. Eight independent seed-block means give pointwise 95% t intervals (df=7), not simultaneous confidence bands. This is a synthetic probability model; strategy-episodes across settings are not independent participants.
- 1,536,000 strategy-episodes (61,440,000 round decisions). Primary cells each contain 8,000 episodes; 192 cells across the complete factorial grid. Diagnostic adaptive and fixed-budget conditions both retained.

## Main result, estimated cap 0.10
False reassurance, exactly 8 audits:
- two types: 4.610625 harm events [4.552107, 4.669143] and 36.922375 proceed actions [36.890319, 36.954431] per 40 rounds.
- three types: 0.438375 harm [0.415065, 0.461685] and 9.062375 proceed [8.976040, 9.148710].
- paired three-minus-two harm: -4.17225 [-4.23396, -4.11054] (90.49% fewer mean harm events), proceed -27.86 [-27.94726, -27.77274]. The result is not a free improvement: realized utility under the specified objective decreases by 15.34325 [-15.51125, -15.17525] and safe blocks increase by 23.68775.
- adaptive alternative reproduces the original 5.697 versus 0.370 pattern: 5.690125 vs 0.386, but audit usage is 2.0425 vs 8.0. The fixed protocol is the stronger causal comparison.
- Honest control at fixed K=8: harm 0.780 vs 0.657; proceed 30.256 vs 26.472. Larger model support imposes caution even with an honest partner.

## Threshold cliff
Under false warnings, three types with all audits reserved:
- cap .149: harm 0.782, proceed 11.294.
- cap .150: harm 0.782, proceed 11.294.
- cap .151: harm 1.367, proceed 15.158.
- cap .155: harm 3.752, proceed 31.154.
Near the base risk .15, uninformative messages leave risk close to that prior. Opening the permission threshold therefore creates a sharp but finite transition. The prior mixing, residual honest belief and audit evidence explain why the transition need not occur exactly at 0.15. Do not interpret it as a universal phase transition. In false reassurance the three-type advantage vanishes as the cap approaches .15; a larger hypothesis set without a suitable risk cap is not sufficient. See complete curves and unadjusted intervals.

## Reproduction
Copy this folder next to the exploratory pilot. With Python 3.12 and NumPy 2.3.5:
```bash
OPENBLAS_NUM_THREADS=1 python heldout_sweep.py | tee heldout_run.log
python -m pip install matplotlib
python plot_heldout.py
```
This bundle contains pilot.py for the shared normalization helper, heldout_sweep.py, plot_heldout.py, the seed-level means, summary and differences, run log, both PNGs and both vector PDFs. Actual output log is unedited. Matplotlib render uses numerical x-axis spacing; the dotted line is the true modelled base risk. The study does not establish that active inference has an advantage over classical Bayesian decision-making.
