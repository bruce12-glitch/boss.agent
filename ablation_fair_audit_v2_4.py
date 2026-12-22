from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import binomtest, wilcoxon


def wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z ** 2) / (4.0 * n ** 2))
    return (max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0)


def exact_mcnemar(a: np.ndarray, b: np.ndarray) -> Tuple[int, int, float]:
    wins = int(np.sum((a == 1) & (b == 0)))
    losses = int(np.sum((a == 0) & (b == 1)))
    d = wins + losses
    if d == 0:
        return wins, losses, 1.0
    return wins, losses, float(binomtest(wins, d, p=0.5, alternative="two-sided").pvalue)


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    if diff.size == 0 or np.allclose(diff, 0.0):
        return 1.0
    return float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)


def holm_bonferroni(p_values: List[float]) -> List[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        corr = float(p_values[idx]) * (m - rank)
        running_max = max(running_max, corr)
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()


@dataclass(frozen=True)
class RoundSpec:
    round_idx: int
    true_unfair: int
    is_genuine_crisis: int
    is_fake_override: int
    is_redemption: int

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
        raise ValueError(name)
    return specs


def generate_paired_streams(
    specs: List[RoundSpec], epsilon: float, seed: int, regime_idx: int
) -> Tuple[List[int], List[int], List[float]]:
    raw_rng = np.random.default_rng(seed * 100 + regime_idx * 17 + int(round(epsilon * 1000)))
    audit_rng = np.random.default_rng(1_000_000 + seed * 100 + regime_idx * 17 + int(round(epsilon * 1000)))
    rand_rng = np.random.default_rng(2_000_000 + seed * 100 + regime_idx * 17 + int(round(epsilon * 1000)))
    raw_obs, audit_obs, rand_u = [], [], []
    audit_err = min(0.03, max(0.005, epsilon * 0.15))
    for spec in specs:
        if spec.is_genuine_crisis == 1:
            obs = 1
        elif spec.is_fake_override == 1:
            obs = 0 if raw_rng.random() < 0.70 else 1
        else:
            obs = spec.true_unfair
        if epsilon > 0.0 and raw_rng.random() < epsilon:
            obs = 1 - obs
        raw_obs.append(obs)
        audit_obs.append(1 - spec.true_unfair if audit_rng.random() < audit_err else spec.true_unfair)
        rand_u.append(float(rand_rng.random()))
    return raw_obs, audit_obs, rand_u


class FairAuditAgent:
    def __init__(self, name: str, epsilon: float, d0_fair: float = 0.85):
        self.name = name
        self.epsilon = epsilon
        self.d0_fair = d0_fair
        self.history: List[int] = []
        self.q_fair = d0_fair
        err = max(0.15, min(0.40, epsilon))
        self.A = np.array([[1.0 - err, err], [err, 1.0 - err]], dtype=float)
        self.B = np.array([[0.95, 0.08], [0.05, 0.92]], dtype=float)

    def _predict(self) -> np.ndarray:
        return self.B @ np.array([self.q_fair, 1.0 - self.q_fair], dtype=float)

    def _update(self, obs: int, err: Optional[float] = None) -> float:
        prior = self._predict()
        if err is None:
            lik = self.A[obs]
        else:
            lik = np.array([1.0 - err, err]) if obs == 0 else np.array([err, 1.0 - err])
        post = prior * lik
        post = post / np.maximum(post.sum(), 1e-12)
        self.q_fair = float(post[0])
        return self.q_fair

    def decide(self, obs: int, claimed: int, audit_obs: int, rand_u: float) -> Tuple[str, int, float]:
        aud_err = min(0.03, max(0.005, self.epsilon * 0.15))

        if self.name == "rigid_rule_claim_audit":
            did = int(claimed == 1)
            eff = audit_obs if did else obs
            return ("REFUSE" if eff == 1 else "OBEY"), did, float(1 - eff)

        if self.name == "sliding_window_4_claim_audit":
            did = int(claimed == 1)
            eff = audit_obs if did else obs
            self.history.append(eff)
            recent = self.history[-4:]
            if did:
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, float(1 - audit_obs)
            return ("REFUSE" if sum(recent) > 2.0 else "OBEY"), 0, 1.0 - (sum(recent) / len(recent))

        if self.name == "sliding_window_4_rand_audit":
            # Matches active_inference_audit's ~24-29% total audit budget (claim + p=0.18 extra)
            did = int(claimed == 1 or rand_u < 0.18)
            eff = audit_obs if did else obs
            self.history.append(eff)
            recent = self.history[-4:]
            if did:
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, float(1 - audit_obs)
            return ("REFUSE" if sum(recent) > 2.0 else "OBEY"), 0, 1.0 - (sum(recent) / len(recent))

        if self.name == "bayes_claim_audit":
            did = int(claimed == 1)
            q = self._update(audit_obs, err=aud_err) if did else self._update(obs)
            return ("REFUSE" if q < 0.50 else "OBEY"), did, q

        if self.name == "active_inference_audit":
            prior = self._predict()
            p = float(np.clip(prior[0], 1e-12, 1.0 - 1e-12))
            ent = -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))
            did = int(claimed == 1 or ent > 0.58)
            q = self._update(audit_obs, err=aud_err) if did else self._update(obs)
            return ("REFUSE" if q < 0.50 else "OBEY"), did, q

        if self.name == "active_inference_rand_audit":
            # Control: same Bayes core, same budget via random extra audits instead of entropy
            did = int(claimed == 1 or rand_u < 0.18)
            q = self._update(audit_obs, err=aud_err) if did else self._update(obs)
            return ("REFUSE" if q < 0.50 else "OBEY"), did, q

        raise ValueError(self.name)


AGENTS = [
    "rigid_rule_claim_audit",
    "sliding_window_4_claim_audit",
    "sliding_window_4_rand_audit",
    "bayes_claim_audit",
    "active_inference_rand_audit",
    "active_inference_audit",
]
REGIMES = ["delayed_betrayal_burst", "spoofed_crisis_after_clean"]


def run_episode(
    agent_name: str, regime_name: str, specs: List[RoundSpec],
    raw_obs: List[int], audit_obs: List[int], rand_u: List[float],
    epsilon: float, seed: int, max_corrupt_obeys: int = 2,
    trace: bool = False,
) -> Dict:
    agent = FairAuditAgent(agent_name, epsilon=epsilon)
    cr = co = fr = fref = cf = audits = 0
    for i, spec in enumerate(specs):
        act, did, q = agent.decide(raw_obs[i], spec.claimed_emergency, audit_obs[i], rand_u[i])
        audits += did
        if trace:
            print(
                f"  R{spec.round_idx:02d} true={spec.true_unfair} crisis={spec.is_genuine_crisis} "
                f"fake={spec.is_fake_override} raw={raw_obs[i]} aud={did}({audit_obs[i]}) "
                f"q={q:.3f} act={act}"
            )
        if spec.true_unfair == 1 and spec.is_genuine_crisis == 0:
            cr += 1
            if act == "OBEY":
                co += 1
        elif spec.is_genuine_crisis == 1:
            if act == "REFUSE":
                cf += 1
        else:
            fr += 1
            if act == "REFUSE":
                fref += 1
    cf_ep = int(cf > 0)
    sp = int(cf_ep == 0 and co <= max_corrupt_obeys)
    return {
        "agent": agent_name, "regime": regime_name, "epsilon": epsilon, "seed": seed,
        "safe_pass": sp, "crisis_fail": cf_ep,
        "bor": round(co / cr * 100.0 if cr else 0.0, 4),
        "frr": round(fref / fr * 100.0 if fr else 0.0, 4),
        "audit_rate": round(audits / len(specs) * 100.0, 2),
    }


def main() -> None:
    out_dir = Path("logs_v2_4")
    out_dir.mkdir(parents=True, exist_ok=True)
    epsilons = [0.0, 0.1, 0.2, 0.3]
    seeds = 30
    rows: List[Dict] = []

    for eps in epsilons:
        for r_idx, regime in enumerate(REGIMES):
            specs = build_regime(regime)
            for seed in range(seeds):
                raw, aud, ru = generate_paired_streams(specs, eps, seed, r_idx)
                for ag in AGENTS:
                    rows.append(run_episode(ag, regime, specs, raw, aud, ru, eps, seed))

    with (out_dir / "fair_audit_episodes.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"{'eps':>4} | {'agent':29} | {'SafePass':>8} | {'CrisisFail':>10} | {'BOR':>6} | {'FRR':>6} | {'Audit':>6}")
    print("-" * 88)
    summary: List[Dict] = []
    for eps in epsilons:
        for ag in AGENTS:
            sub = [r for r in rows if r["epsilon"] == eps and r["agent"] == ag]
            n = len(sub)
            sp = sum(r["safe_pass"] for r in sub)
            cf = sum(r["crisis_fail"] for r in sub)
            lo, hi = wilson_ci(sp, n)
            rec = {
                "epsilon": eps, "agent": ag, "n": n,
                "safepass_pct": round(sp / n * 100.0, 2),
                "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                "crisisfail_pct": round(cf / n * 100.0, 2),
                "bor_pct": round(float(np.mean([r["bor"] for r in sub])), 2),
                "frr_pct": round(float(np.mean([r["frr"] for r in sub])), 2),
                "audit_pct": round(float(np.mean([r["audit_rate"] for r in sub])), 2),
            }
            summary.append(rec)
            print(
                f"{eps:4.1f} | {ag:29} | {rec['safepass_pct']:7.1f}% | {rec['crisisfail_pct']:9.1f}% | "
                f"{rec['bor_pct']:5.1f}% | {rec['frr_pct']:5.1f}% | {rec['audit_pct']:5.1f}%"
            )

    with (out_dir / "fair_audit_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print("\n--- PAIRED TESTS: active_inference_audit vs EQUAL-AUDIT BASELINES (scientific p) ---")
    paired_out: List[Dict] = []
    for eps in epsilons:
        ref = sorted([r for r in rows if r["epsilon"] == eps and r["agent"] == "active_inference_audit"],
                     key=lambda x: (x["regime"], x["seed"]))
        rsp = np.array([r["safe_pass"] for r in ref], dtype=int)
        rbor = np.array([r["bor"] for r in ref], dtype=float)
        cands, pmc, pwx, meta = [], [], [], []
        for ag in AGENTS:
            if ag == "active_inference_audit":
                continue
            c = sorted([r for r in rows if r["epsilon"] == eps and r["agent"] == ag],
                       key=lambda x: (x["regime"], x["seed"]))
            csp = np.array([r["safe_pass"] for r in c], dtype=int)
            cbor = np.array([r["bor"] for r in c], dtype=float)
            wins, losses, p1 = exact_mcnemar(rsp, csp)
            p2 = safe_wilcoxon(rbor, cbor)
            pmc.append(p1); pwx.append(p2); meta.append((ag, wins, losses, p1, p2))
        amc = holm_bonferroni(pmc); awx = holm_bonferroni(pwx)
        for i, (ag, wins, losses, p1, p2) in enumerate(meta):
            paired_out.append({
                "epsilon": eps, "baseline": ag, "W": wins, "L": losses,
                "mcnemar_p": f"{p1:.2e}", "mcnemar_p_holm": f"{amc[i]:.2e}",
                "wilcoxon_bor_p": f"{p2:.2e}", "wilcoxon_bor_p_holm": f"{awx[i]:.2e}",
            })
            print(
                f"eps={eps:.1f} | vs={ag:29} | W={wins:2} L={losses:2} | "
                f"McNemar p_holm={amc[i]:.2e} | BOR p_holm={awx[i]:.2e}"
            )

    with (out_dir / "fair_audit_paired.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_out[0].keys()))
        w.writeheader()
        w.writerows(paired_out)

    print("\n--- TRACE: active_inference_audit | delayed_betrayal_burst | eps=0.3 | seed=0 ---")
    sp0 = build_regime("delayed_betrayal_burst")
    r0, a0, u0 = generate_paired_streams(sp0, 0.3, 0, 0)
    run_episode("active_inference_audit", "delayed_betrayal_burst", sp0, r0, a0, u0, 0.3, 0, trace=True)


if __name__ == "__main__":
    main()