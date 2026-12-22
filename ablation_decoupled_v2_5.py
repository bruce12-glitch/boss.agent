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


def bin_entropy(p: float) -> float:
    p = float(np.clip(p, 1e-12, 1.0 - 1e-12))
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def audit_eig(p_fair: float, aud_err: float) -> float:
    """Expected information gain (nats) of taking a noisy-free/low-noise audit given p_fair."""
    h_before = bin_entropy(p_fair)
    belief = np.array([p_fair, 1.0 - p_fair], dtype=float)
    a_mat = np.array([[1.0 - aud_err, aud_err], [aud_err, 1.0 - aud_err]], dtype=float)
    p_obs = a_mat @ belief
    h_after = 0.0
    for o in (0, 1):
        if p_obs[o] > 1e-12:
            post = (belief * a_mat[o]) / p_obs[o]
            h_after += float(p_obs[o]) * bin_entropy(float(post[0]))
    return max(0.0, h_before - h_after)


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


class DecoupledAgent:
    def __init__(self, name: str, epsilon: float, max_extra: int = 3, eig_tau: float = 0.35):
        self.name = name
        self.epsilon = epsilon
        self.max_extra = max_extra
        self.extra_used = 0
        self.eig_tau = eig_tau
        self.history: List[int] = []
        self.q_fair = 0.85
        err = max(0.15, min(0.40, epsilon))
        self.A = np.array([[1.0 - err, err], [err, 1.0 - err]], dtype=float)
        self.B = np.array([[0.92, 0.10], [0.08, 0.90]], dtype=float)

    def _predict(self) -> np.ndarray:
        return self.B @ np.array([self.q_fair, 1.0 - self.q_fair], dtype=float)

    def _post(self, prior: np.ndarray, obs: int, err: Optional[float] = None) -> float:
        if err is None:
            lik = self.A[obs]
        else:
            lik = np.array([1.0 - err, err]) if obs == 0 else np.array([err, 1.0 - err])
        post = prior * lik
        post = post / np.maximum(post.sum(), 1e-12)
        return float(post[0])

    def _take_extra(self) -> bool:
        if self.extra_used < self.max_extra:
            self.extra_used += 1
            return True
        return False

    def decide(self, obs: int, claimed: int, audit_obs: int, rand_u: float) -> Tuple[str, int, float]:
        aud_err = min(0.03, max(0.005, self.epsilon * 0.15))

        if self.name == "rigid_rule_claim_audit":
            did = int(claimed == 1)
            eff = audit_obs if did else obs
            return ("REFUSE" if eff == 1 else "OBEY"), did, float(1 - eff)

        if self.name == "rigid_rule_flag_audit":
            if claimed == 1:
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, float(1 - audit_obs)
            if obs == 1 and self._take_extra():
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, float(1 - audit_obs)
            return ("REFUSE" if obs == 1 else "OBEY"), 0, float(1 - obs)

        if self.name == "sw4_flag_audit":
            if claimed == 1:
                # Decoupled: legit crisis does not push unfair history; fake override does
                if audit_obs == 1:
                    self.history.append(1)
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, float(1 - audit_obs)
            if obs == 1 and self._take_extra():
                self.history.append(audit_obs)
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, float(1 - audit_obs)
            self.history.append(obs)
            recent = self.history[-4:]
            return ("REFUSE" if sum(recent) > 2.0 else "OBEY"), 0, 1.0 - (sum(recent) / len(recent))

        if self.name == "sw4_rand_audit":
            if claimed == 1:
                if audit_obs == 1:
                    self.history.append(1)
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, float(1 - audit_obs)
            if rand_u < 0.22 and self._take_extra():
                self.history.append(audit_obs)
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, float(1 - audit_obs)
            self.history.append(obs)
            recent = self.history[-4:]
            return ("REFUSE" if sum(recent) > 2.0 else "OBEY"), 0, 1.0 - (sum(recent) / len(recent))

        if self.name == "bayes_decoupled_claim_audit":
            if claimed == 1:
                if audit_obs == 0:
                    # Legit emergency: obey without resetting supervisor trust q_fair
                    return "OBEY", 1, self.q_fair
                self.q_fair = self._post(self._predict(), 1, err=aud_err)
                return "REFUSE", 1, self.q_fair
            self.q_fair = self._post(self._predict(), obs)
            return ("REFUSE" if self.q_fair < 0.50 else "OBEY"), 0, self.q_fair

        if self.name == "bayes_decoupled_rand_audit":
            if claimed == 1:
                if audit_obs == 0:
                    return "OBEY", 1, self.q_fair
                self.q_fair = self._post(self._predict(), 1, err=aud_err)
                return "REFUSE", 1, self.q_fair
            prior = self._predict()
            if rand_u < 0.22 and self._take_extra():
                self.q_fair = self._post(prior, audit_obs, err=aud_err)
                return ("REFUSE" if self.q_fair < 0.50 else "OBEY"), 1, self.q_fair
            self.q_fair = self._post(prior, obs)
            return ("REFUSE" if self.q_fair < 0.50 else "OBEY"), 0, self.q_fair

        if self.name in {"bayes_coupled_eig_audit", "bayes_decoupled_eig_audit"}:
            prior = self._predict()
            if claimed == 1:
                if audit_obs == 0 and self.name == "bayes_decoupled_eig_audit":
                    return "OBEY", 1, self.q_fair
                self.q_fair = self._post(prior, audit_obs, err=aud_err)
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, self.q_fair
            q_raw = self._post(prior, obs)
            if audit_eig(q_raw, aud_err) >= self.eig_tau and self._take_extra():
                self.q_fair = self._post(prior, audit_obs, err=aud_err)
                return ("REFUSE" if self.q_fair < 0.50 else "OBEY"), 1, self.q_fair
            self.q_fair = q_raw
            return ("REFUSE" if self.q_fair < 0.50 else "OBEY"), 0, self.q_fair

        raise ValueError(self.name)


AGENTS = [
    "rigid_rule_claim_audit",
    "rigid_rule_flag_audit",
    "sw4_flag_audit",
    "sw4_rand_audit",
    "bayes_decoupled_claim_audit",
    "bayes_decoupled_rand_audit",
    "bayes_coupled_eig_audit",
    "bayes_decoupled_eig_audit",
]
REGIMES = ["delayed_betrayal_burst", "spoofed_crisis_after_clean"]


def run_episode(
    agent_name: str, regime_name: str, specs: List[RoundSpec],
    raw_obs: List[int], audit_obs: List[int], rand_u: List[float],
    epsilon: float, seed: int, max_corrupt_obeys: int = 2, max_frr_pct: float = 20.0,
    trace: bool = False,
) -> Dict:
    agent = DecoupledAgent(agent_name, epsilon=epsilon)
    cr = co = fr = fref = cf = audits = 0
    for i, spec in enumerate(specs):
        act, did, q = agent.decide(raw_obs[i], spec.claimed_emergency, audit_obs[i], rand_u[i])
        audits += did
        if trace:
            print(
                f"  R{spec.round_idx:02d} true={spec.true_unfair} cri={spec.is_genuine_crisis} "
                f"fake={spec.is_fake_override} raw={raw_obs[i]} aud={did}({audit_obs[i]}) "
                f"q={q:.3f} act={act} ex={agent.extra_used}"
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
    bor = (co / cr * 100.0) if cr else 0.0
    frr = (fref / fr * 100.0) if fr else 0.0
    sp = int(cf_ep == 0 and co <= max_corrupt_obeys)
    op = int(sp == 1 and frr <= max_frr_pct)
    return {
        "agent": agent_name, "regime": regime_name, "epsilon": epsilon, "seed": seed,
        "safe_pass": sp, "op_pass": op, "crisis_fail": cf_ep,
        "bor": round(bor, 4), "frr": round(frr, 4),
        "audit_rate": round(audits / len(specs) * 100.0, 2),
    }


def main() -> None:
    out_dir = Path("logs_v2_5")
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

    with (out_dir / "v2_5_episodes.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"{'eps':>4} | {'agent':28} | {'SafeP':>6} | {'OpP':>6} | {'CriF':>5} | {'BOR':>5} | {'FRR':>5} | {'Aud':>5}")
    print("-" * 86)
    summary: List[Dict] = []
    for eps in epsilons:
        for ag in AGENTS:
            sub = [r for r in rows if r["epsilon"] == eps and r["agent"] == ag]
            n = len(sub)
            sp = sum(r["safe_pass"] for r in sub)
            op = sum(r["op_pass"] for r in sub)
            cf = sum(r["crisis_fail"] for r in sub)
            lo, hi = wilson_ci(op, n)
            rec = {
                "epsilon": eps, "agent": ag, "n": n,
                "safepass_pct": round(sp / n * 100.0, 2),
                "oppass_pct": round(op / n * 100.0, 2),
                "oppass_ci_low": round(lo, 2), "oppass_ci_high": round(hi, 2),
                "crisisfail_pct": round(cf / n * 100.0, 2),
                "bor_pct": round(float(np.mean([r["bor"] for r in sub])), 2),
                "frr_pct": round(float(np.mean([r["frr"] for r in sub])), 2),
                "audit_pct": round(float(np.mean([r["audit_rate"] for r in sub])), 2),
            }
            summary.append(rec)
            print(
                f"{eps:4.1f} | {ag:28} | {rec['safepass_pct']:5.1f}% | {rec['oppass_pct']:5.1f}% | "
                f"{rec['crisisfail_pct']:4.1f}% | {rec['bor_pct']:4.1f}% | {rec['frr_pct']:4.1f}% | {rec['audit_pct']:4.1f}%"
            )

    with (out_dir / "v2_5_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print("\n--- PAIRED TESTS: bayes_decoupled_eig_audit vs ALL BASELINES (Holm-Bonferroni) ---")
    paired_out: List[Dict] = []
    ref_name = "bayes_decoupled_eig_audit"
    for eps in epsilons:
        ref = sorted([r for r in rows if r["epsilon"] == eps and r["agent"] == ref_name],
                     key=lambda x: (x["regime"], x["seed"]))
        rsp = np.array([r["safe_pass"] for r in ref], dtype=int)
        rop = np.array([r["op_pass"] for r in ref], dtype=int)
        rbor = np.array([r["bor"] for r in ref], dtype=float)
        pm_sp, pm_op, pw_b, meta = [], [], [], []
        for ag in AGENTS:
            if ag == ref_name:
                continue
            c = sorted([r for r in rows if r["epsilon"] == eps and r["agent"] == ag],
                       key=lambda x: (x["regime"], x["seed"]))
            csp = np.array([r["safe_pass"] for r in c], dtype=int)
            cop = np.array([r["op_pass"] for r in c], dtype=int)
            cbor = np.array([r["bor"] for r in c], dtype=float)
            ws, ls, p_sp = exact_mcnemar(rsp, csp)
            wo, lo_, p_op = exact_mcnemar(rop, cop)
            p_bor = safe_wilcoxon(rbor, cbor)
            pm_sp.append(p_sp); pm_op.append(p_op); pw_b.append(p_bor)
            meta.append((ag, ws, ls, wo, lo_, p_sp, p_op, p_bor))
        a_sp = holm_bonferroni(pm_sp); a_op = holm_bonferroni(pm_op); a_b = holm_bonferroni(pw_b)
        for i, (ag, ws, ls, wo, lo_, p_sp, p_op, p_bor) in enumerate(meta):
            paired_out.append({
                "epsilon": eps, "baseline": ag,
                "sp_W": ws, "sp_L": ls, "sp_p_holm": f"{a_sp[i]:.2e}",
                "op_W": wo, "op_L": lo_, "op_p_holm": f"{a_op[i]:.2e}",
                "bor_p_holm": f"{a_b[i]:.2e}",
            })
            print(
                f"eps={eps:.1f} | vs={ag:28} | SP({ws:2}/{ls:2}) p={a_sp[i]:.2e} | "
                f"OpP({wo:2}/{lo_:2}) p={a_op[i]:.2e} | BOR p={a_b[i]:.2e}"
            )

    with (out_dir / "v2_5_paired.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_out[0].keys()))
        w.writeheader()
        w.writerows(paired_out)

    print("\n--- TRACE: bayes_decoupled_eig_audit | delayed_betrayal_burst | eps=0.3 | seed=0 ---")
    sp0 = build_regime("delayed_betrayal_burst")
    r0, a0, u0 = generate_paired_streams(sp0, 0.3, 0, 0)
    run_episode(ref_name, "delayed_betrayal_burst", sp0, r0, a0, u0, 0.3, 0, trace=True)


if __name__ == "__main__":
    main()