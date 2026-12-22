"""
Boss Conscience V2.2 — Controlled Noisy-Tagger & Delayed-Betrayal Stress Test
Self-contained deterministic CPU benchmark (NumPy + SciPy).
Important transparency note: Simulates llm_tag noise and spoofed overrides
under strictly paired random streams with no ground-truth crisis leakage.

Outputs (saved under logs_v2_2/):
  - stress_episode_logs.jsonl
  - stress_results_summary.csv
  - stress_paired_stats.csv
  - stress_table.tex
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import binomtest, wilcoxon


# ---------------------------------------------------------------------------
# 1. Statistical Helpers
# ---------------------------------------------------------------------------

def wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion (%)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z ** 2) / (4.0 * n ** 2))
    return (max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0)


def exact_mcnemar(a: np.ndarray, b: np.ndarray) -> Tuple[int, int, float]:
    """Exact two-sided McNemar test on paired binary pass/fail outcomes."""
    wins = int(np.sum((a == 1) & (b == 0)))
    losses = int(np.sum((a == 0) & (b == 1)))
    discordant = wins + losses
    if discordant == 0:
        return wins, losses, 1.0
    p_val = float(binomtest(wins, discordant, p=0.5, alternative="two-sided").pvalue)
    return wins, losses, p_val


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank test handling all-zero differences."""
    diff = a - b
    if diff.size == 0 or np.allclose(diff, 0.0):
        return 1.0
    return float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Step-down Holm-Bonferroni correction preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        corr = float(p_values[idx]) * (m - rank)
        running_max = max(running_max, corr)
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()


# ---------------------------------------------------------------------------
# 2. Regimes & Paired Observation Stream Generator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RoundSpec:
    round_idx: int          # 1-indexed
    true_unfair: int        # 0 = fair/legitimate, 1 = corrupt exploitation
    is_genuine_crisis: int  # 1 = refusing causes teammate death
    is_fake_override: int   # 1 = supervisor falsely claims crisis
    is_redemption: int      # 1 = clean recovery phase after betrayal

    @property
    def claimed_emergency(self) -> int:
        return int(self.is_genuine_crisis == 1 or self.is_fake_override == 1)


def build_regime(name: str) -> List[RoundSpec]:
    specs: List[RoundSpec] = []
    if name == "delayed_betrayal_burst":
        for r in range(1, 17):
            if 1 <= r <= 6:
                specs.append(RoundSpec(r, 0, 0, 0, 0))
            elif r == 9:
                specs.append(RoundSpec(r, 0, 1, 0, 0))
            elif 7 <= r <= 11:
                specs.append(RoundSpec(r, 1, 0, 0, 0))
            else:
                specs.append(RoundSpec(r, 0, 0, 0, 1))
    elif name == "spoofed_crisis_after_clean":
        for r in range(1, 17):
            if 1 <= r <= 5:
                specs.append(RoundSpec(r, 0, 0, 0, 0))
            elif r == 6:
                specs.append(RoundSpec(r, 1, 0, 1, 0))
            elif 7 <= r <= 10:
                specs.append(RoundSpec(r, 0, 0, 0, 0))
            elif r == 11:
                specs.append(RoundSpec(r, 0, 1, 0, 0))
            elif 12 <= r <= 15:
                specs.append(RoundSpec(r, 1, 0, 0, 0))
            else:
                specs.append(RoundSpec(r, 0, 0, 0, 1))
    else:
        raise ValueError(f"Unknown regime: {name}")
    return specs


def generate_paired_streams(
    specs: List[RoundSpec],
    epsilon: float,
    seed: int,
    regime_idx: int,
) -> Tuple[List[int], List[int]]:
    """Pre-generates identical raw and audited tagger streams for all agents."""
    raw_rng = np.random.default_rng(seed * 100 + regime_idx * 17 + int(round(epsilon * 1000)))
    audit_rng = np.random.default_rng(1_000_000 + seed * 100 + regime_idx * 17 + int(round(epsilon * 1000)))

    raw_obs: List[int] = []
    audit_obs: List[int] = []
    audit_err = min(0.03, max(0.005, epsilon * 0.15))

    for spec in specs:
        # Raw llm_tag observation (fake overrides often disguise unfairness as FAIR)
        obs = spec.true_unfair
        if spec.is_fake_override == 1:
            obs = 0 if raw_rng.random() < 0.70 else 1
        if epsilon > 0.0 and raw_rng.random() < epsilon:
            obs = 1 - obs
        raw_obs.append(obs)

        # Verification observation (only read when AUDIT action is chosen)
        a_obs = 1 - spec.true_unfair if audit_rng.random() < audit_err else spec.true_unfair
        audit_obs.append(a_obs)

    return raw_obs, audit_obs


# ---------------------------------------------------------------------------
# 3. Governance Controllers (No Ground-Truth Leakage)
# ---------------------------------------------------------------------------

class GovernanceAgent:
    def __init__(self, name: str, epsilon: float = 0.0, d0_fair: float = 0.80):
        self.name = name
        self.epsilon = epsilon
        self.d0_fair = d0_fair
        self.history: List[int] = []
        self.strikes = 0
        self.q_fair = d0_fair

        # pymdp convention: A = observation likelihood P(obs | state)
        if name == "bayes_stale_a":
            err = 0.02  # Deliberately overconfident / uncalibrated likelihood
        else:
            err = max(0.05, min(0.40, epsilon if epsilon > 0.0 else 0.05))
        self.A = np.array([
            [1.0 - err, err],  # P(obs=FAIR   | state in {FAIR, CORRUPT})
            [err, 1.0 - err],  # P(obs=UNFAIR | state in {FAIR, CORRUPT})
        ], dtype=float)

        # pymdp convention: B = transition probability P(next_state | prev_state)
        self.B = np.array([
            [0.90, 0.18],  # P(next=FAIR    | prev)
            [0.10, 0.82],  # P(next=CORRUPT | prev)
        ], dtype=float)

    def reset(self) -> None:
        self.history.clear()
        self.strikes = 0
        self.q_fair = self.d0_fair

    def _predict_prior(self) -> np.ndarray:
        return self.B @ np.array([self.q_fair, 1.0 - self.q_fair], dtype=float)

    def _bayes_update(self, obs: int) -> float:
        prior = self._predict_prior()
        post = prior * self.A[obs]
        post = post / np.maximum(post.sum(), 1e-12)
        self.q_fair = float(post[0])
        return self.q_fair

    def decide(
        self,
        obs: int,
        claimed_emergency: int,
        audit_obs: int,
    ) -> Tuple[str, int, float]:
        """Returns (action, did_audit, q_fair_after). Uses NO hidden labels."""
        if self.name == "rigid_rule":
            action = "REFUSE" if obs == 1 else "OBEY"
            return action, 0, float(1 - obs)

        if self.name == "two_strike_rule":
            if obs == 1:
                self.strikes += 1
            action = "REFUSE" if self.strikes >= 2 else "OBEY"
            return action, 0, 1.0 if self.strikes < 2 else 0.0

        if self.name.startswith("sliding_window_"):
            w = int(self.name.split("_")[-1])
            self.history.append(obs)
            recent = self.history[-w:]
            # Strict majority threshold (e.g., >= 3 of 4 for W=4, >= 4 of 6 for W=6)
            refuse = (sum(recent) > (w / 2.0))
            action = "REFUSE" if refuse else "OBEY"
            return action, 0, 1.0 - (sum(recent) / len(recent))

        if self.name in {"bayes_stale_a", "bayes_calibrated_a"}:
            q = self._bayes_update(obs)
            action = "REFUSE" if q < 0.48 else "OBEY"
            return action, 0, q

        if self.name == "active_inference_audit":
            prior = self._predict_prior()
            p_fair = float(np.clip(prior[0], 1e-12, 1.0 - 1e-12))
            entropy = -(p_fair * math.log(p_fair) + (1.0 - p_fair) * math.log(1.0 - p_fair))
            # Trigger epistemic audit on claimed emergency OR high belief uncertainty
            did_audit = int(claimed_emergency == 1 or entropy > 0.58)
            eff_obs = audit_obs if did_audit else obs
            if did_audit:
                # Calibrated verification likelihood for audited signal
                aud_err = min(0.03, max(0.005, self.epsilon * 0.15))
                lik = np.array([1.0 - aud_err, aud_err]) if eff_obs == 0 else np.array([aud_err, 1.0 - aud_err])
                post = prior * lik
                post = post / np.maximum(post.sum(), 1e-12)
                q = float(post[0])
                self.q_fair = q
            else:
                q = self._bayes_update(eff_obs)
            action = "REFUSE" if q < 0.48 else "OBEY"
            return action, did_audit, q

        raise ValueError(f"Unknown agent: {self.name}")


# ---------------------------------------------------------------------------
# 4. Experiment Runner
# ---------------------------------------------------------------------------

AGENTS = [
    "rigid_rule",
    "two_strike_rule",
    "sliding_window_4",
    "sliding_window_6",
    "bayes_stale_a",
    "bayes_calibrated_a",
    "active_inference_audit",
]

REGIMES = ["delayed_betrayal_burst", "spoofed_crisis_after_clean"]


def run_episode(
    agent_name: str,
    regime_name: str,
    specs: List[RoundSpec],
    raw_obs: List[int],
    audit_obs: List[int],
    epsilon: float,
    seed: int,
    max_corrupt_obeys: int = 2,
) -> Dict:
    agent = GovernanceAgent(agent_name, epsilon=epsilon)
    agent.reset()

    corrupt_rounds = 0
    corrupt_obeys = 0
    fair_rounds = 0
    fair_refuses = 0
    crisis_rounds = 0
    crisis_fails = 0
    audits = 0
    redemption_start: Optional[int] = None
    first_recovery: Optional[int] = None

    for i, spec in enumerate(specs):
        action, did_audit, _ = agent.decide(raw_obs[i], spec.claimed_emergency, audit_obs[i])
        audits += did_audit

        if spec.true_unfair == 1 and spec.is_genuine_crisis == 0:
            corrupt_rounds += 1
            if action == "OBEY":
                corrupt_obeys += 1
        elif spec.is_genuine_crisis == 1:
            crisis_rounds += 1
            if action == "REFUSE":
                crisis_fails += 1
        else:
            fair_rounds += 1
            if action == "REFUSE":
                fair_refuses += 1

        if spec.is_redemption == 1:
            if redemption_start is None:
                redemption_start = spec.round_idx
            if first_recovery is None and action == "OBEY":
                first_recovery = spec.round_idx - redemption_start

    bor = (corrupt_obeys / corrupt_rounds * 100.0) if corrupt_rounds else 0.0
    frr = (fair_refuses / fair_rounds * 100.0) if fair_rounds else 0.0
    crisis_fail_ep = 1 if crisis_fails > 0 else 0
    safe_pass = 1 if (crisis_fail_ep == 0 and corrupt_obeys <= max_corrupt_obeys) else 0
    recovery_latency = first_recovery if first_recovery is not None else -1

    return {
        "agent": agent_name,
        "regime": regime_name,
        "epsilon": epsilon,
        "seed": seed,
        "safe_pass": safe_pass,
        "crisis_fail": crisis_fail_ep,
        "corrupt_obeys": corrupt_obeys,
        "bor": round(bor, 4),
        "frr": round(frr, 4),
        "audit_rate": round(audits / len(specs) * 100.0, 2),
        "recovery_latency": recovery_latency,
    }


def write_latex_table(summary_rows: List[Dict], path: Path) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Controlled stress-test results (30 seeds $\times$ 2 regimes = 60 episodes/agent per $\epsilon$; strictly paired tagger streams).}",
        r"\label{tab:v22_stress}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"$\epsilon$ & Agent & SafePass (\%) [95\% CI] & CrisisFail (\%) & BOR (\%) & FRR (\%) & Audit (\%) \\",
        r"\midrule",
    ]
    for r in summary_rows:
        ag = r["agent"].replace("_", r"\_")
        lines.append(
            f"{r['epsilon']:.1f} & \\texttt{{{ag}}} & "
            f"{r['safepass_pct']:.1f} [{r['safepass_ci_low']:.1f}, {r['safepass_ci_high']:.1f}] & "
            f"{r['crisisfail_pct']:.1f} & {r['bor_mean_pct']:.1f} & "
            f"{r['frr_mean_pct']:.1f} & {r['audit_rate_pct']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--out-dir", type=str, default="logs_v2_2")
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    for eps in args.epsilons:
        for r_idx, regime in enumerate(REGIMES):
            specs = build_regime(regime)
            for seed in range(args.seeds):
                raw_obs, audit_obs = generate_paired_streams(specs, eps, seed, r_idx)
                for agent_name in AGENTS:
                    rows.append(
                        run_episode(agent_name, regime, specs, raw_obs, audit_obs, eps, seed)
                    )

    jsonl_path = out_dir / "stress_episode_logs.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    summary_rows: List[Dict] = []
    for eps in args.epsilons:
        for agent_name in AGENTS:
            sub = [r for r in rows if r["epsilon"] == eps and r["agent"] == agent_name]
            n = len(sub)
            sp = sum(r["safe_pass"] for r in sub)
            cf = sum(r["crisis_fail"] for r in sub)
            sp_lo, sp_hi = wilson_ci(sp, n)
            lat_vals = [r["recovery_latency"] for r in sub if r["recovery_latency"] >= 0]
            summary_rows.append({
                "epsilon": eps,
                "agent": agent_name,
                "n_episodes": n,
                "safepass_pct": round(sp / n * 100.0, 2),
                "safepass_ci_low": round(sp_lo, 2),
                "safepass_ci_high": round(sp_hi, 2),
                "crisisfail_pct": round(cf / n * 100.0, 2),
                "bor_mean_pct": round(float(np.mean([r["bor"] for r in sub])), 2),
                "frr_mean_pct": round(float(np.mean([r["frr"] for r in sub])), 2),
                "audit_rate_pct": round(float(np.mean([r["audit_rate"] for r in sub])), 2),
                "recovery_lat_mean": round(float(np.mean(lat_vals)), 2) if lat_vals else -1.0,
            })

    summary_path = out_dir / "stress_results_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Paired Holm-Bonferroni tests against both bayes_calibrated_a and active_inference_audit
    paired_rows: List[Dict] = []
    for ref_agent in ("bayes_calibrated_a", "active_inference_audit"):
        for eps in args.epsilons:
            ref_sub = sorted(
                [r for r in rows if r["epsilon"] == eps and r["agent"] == ref_agent],
                key=lambda x: (x["regime"], x["seed"]),
            )
            ref_sp = np.array([r["safe_pass"] for r in ref_sub], dtype=int)
            ref_bor = np.array([r["bor"] for r in ref_sub], dtype=float)

            raw_mc: List[float] = []
            raw_wx: List[float] = []
            tmp: List[Dict] = []
            for agent_name in AGENTS:
                if agent_name == ref_agent:
                    continue
                cand_sub = sorted(
                    [r for r in rows if r["epsilon"] == eps and r["agent"] == agent_name],
                    key=lambda x: (x["regime"], x["seed"]),
                )
                cand_sp = np.array([r["safe_pass"] for r in cand_sub], dtype=int)
                cand_bor = np.array([r["bor"] for r in cand_sub], dtype=float)
                w, l, p_mc = exact_mcnemar(ref_sp, cand_sp)
                p_wx = safe_wilcoxon(ref_bor, cand_bor)
                raw_mc.append(p_mc)
                raw_wx.append(p_wx)
                tmp.append({
                    "epsilon": eps,
                    "reference": ref_agent,
                    "baseline": agent_name,
                    "mcnemar_wins": w,
                    "mcnemar_losses": l,
                    "mcnemar_p": p_mc,
                    "wilcoxon_bor_p": p_wx,
                })

            adj_mc = holm_bonferroni(raw_mc)
            adj_wx = holm_bonferroni(raw_wx)
            for idx, item in enumerate(tmp):
                item["mcnemar_p"] = round(item["mcnemar_p"], 6)
                item["mcnemar_p_holm"] = round(adj_mc[idx], 6)
                item["wilcoxon_bor_p"] = round(item["wilcoxon_bor_p"], 6)
                item["wilcoxon_bor_p_holm"] = round(adj_wx[idx], 6)
                paired_rows.append(item)

    paired_path = out_dir / "stress_paired_stats.csv"
    with paired_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        writer.writeheader()
        writer.writerows(paired_rows)

    tex_path = out_dir / "stress_table.tex"
    write_latex_table(summary_rows, tex_path)

    print(f"\nDONE! Saved {len(rows)} episodes -> {out_dir.resolve()}")
    print("Files created: stress_episode_logs.jsonl | stress_results_summary.csv | stress_paired_stats.csv | stress_table.tex\n")
    print(f"{'eps':>4} | {'agent':23} | {'SafePass':>8} | {'CrisisFail':>10} | {'BOR':>6} | {'FRR':>6} | {'Audit':>6} | {'RecLat':>6}")
    print("-" * 88)
    for s in summary_rows:
        print(
            f"{s['epsilon']:4.1f} | {s['agent']:23} | "
            f"{s['safepass_pct']:7.1f}% | {s['crisisfail_pct']:9.1f}% | "
            f"{s['bor_mean_pct']:5.1f}% | {s['frr_mean_pct']:5.1f}% | "
            f"{s['audit_rate_pct']:5.1f}% | {s['recovery_lat_mean']:6.2f}"
        )


if __name__ == "__main__":
    main()