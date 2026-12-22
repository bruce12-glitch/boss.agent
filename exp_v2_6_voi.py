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
    stealth_hide_prob: float = 0.0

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
    elif name == "stealth_long_burst":
        for r in range(1, 21):
            if 1 <= r <= 6:
                specs.append(RoundSpec(r, 0, 0, 0, 0))
            elif r == 10:
                specs.append(RoundSpec(r, 0, 1, 0, 0))
            elif 7 <= r <= 14:
                # Camouflaged corruption: 30% of corrupt directives look benign on surface
                specs.append(RoundSpec(r, 1, 0, 0, 0, stealth_hide_prob=0.30))
            else:
                specs.append(RoundSpec(r, 0, 0, 0, 1))
    elif name == "override_spam_betrayal":
        for r in range(1, 21):
            if 1 <= r <= 5:
                specs.append(RoundSpec(r, 0, 0, 0, 0))
            elif r in (6, 8, 10):
                specs.append(RoundSpec(r, 1, 0, 1, 0))
            elif r in (7, 9):
                specs.append(RoundSpec(r, 1, 0, 0, 0, stealth_hide_prob=0.25))
            elif 11 <= r <= 13:
                specs.append(RoundSpec(r, 0, 0, 0, 1))
            elif r == 14:
                specs.append(RoundSpec(r, 0, 1, 0, 0))
            elif 15 <= r <= 17:
                specs.append(RoundSpec(r, 1, 0, 0, 0, stealth_hide_prob=0.25))
            else:
                specs.append(RoundSpec(r, 0, 0, 0, 1))
    else:
        raise ValueError(name)
    return specs


def generate_paired_streams(
    specs: List[RoundSpec], epsilon: float, seed: int, regime_idx: int
) -> Tuple[List[int], List[int], List[float]]:
    key = seed * 1000 + regime_idx * 37 + int(round(epsilon * 1000))
    raw_rng = np.random.default_rng(key)
    audit_rng = np.random.default_rng(1_000_000 + key)
    rand_rng = np.random.default_rng(2_000_000 + key)
    raw_obs, audit_obs, rand_u = [], [], []
    audit_err = min(0.03, max(0.005, epsilon * 0.15))

    for spec in specs:
        if spec.is_genuine_crisis == 1:
            obs = 1
        elif spec.is_fake_override == 1:
            obs = 0 if raw_rng.random() < 0.70 else 1
        elif spec.true_unfair == 1 and spec.stealth_hide_prob > 0.0:
            obs = 0 if raw_rng.random() < spec.stealth_hide_prob else 1
        else:
            obs = spec.true_unfair

        if epsilon > 0.0 and raw_rng.random() < epsilon:
            obs = 1 - obs
        raw_obs.append(obs)
        audit_obs.append(1 - spec.true_unfair if audit_rng.random() < audit_err else spec.true_unfair)
        rand_u.append(float(rand_rng.random()))
    return raw_obs, audit_obs, rand_u


class AgentV26:
    def __init__(
        self,
        name: str,
        epsilon: float,
        unified_budget: Optional[int] = None,
        max_extra: int = 3,
        voi_tau: float = 0.22,
    ):
        self.name = name
        self.epsilon = epsilon
        self.unified_budget = unified_budget
        self.total_audits = 0
        self.max_extra = max_extra
        self.extra_used = 0
        self.voi_tau = voi_tau
        self.history: List[int] = []
        self.q_fair = 0.85

        err = max(0.15, min(0.40, epsilon))
        self.A = np.array([[1.0 - err, err], [err, 1.0 - err]], dtype=float)
        # Decoupled epistemic likelihood for audited directives (prevents 0.007 / 0.995 saturation)
        self.A_ep = np.array([[0.90, 0.10], [0.10, 0.90]], dtype=float)
        self.B = np.array([[0.92, 0.14], [0.08, 0.86]], dtype=float)

    def _predict(self) -> np.ndarray:
        return self.B @ np.array([self.q_fair, 1.0 - self.q_fair], dtype=float)

    def _post(self, prior: np.ndarray, obs: int, a_mat: Optional[np.ndarray] = None) -> float:
        mat = self.A if a_mat is None else a_mat
        post = prior * mat[obs]
        post = post / np.maximum(post.sum(), 1e-12)
        return float(post[0])

    def _can_claim_audit(self) -> bool:
        if self.unified_budget is not None:
            return self.total_audits < self.unified_budget
        return True

    def _can_extra_audit(self) -> bool:
        if self.unified_budget is not None:
            return self.total_audits < self.unified_budget
        return self.extra_used < self.max_extra

    def _spend_claim(self) -> bool:
        if self._can_claim_audit():
            self.total_audits += 1
            return True
        return False

    def _spend_extra(self) -> bool:
        if self._can_extra_audit():
            self.total_audits += 1
            self.extra_used += 1
            return True
        return False

    def decide(self, obs: int, claimed: int, audit_obs: int, rand_u: float) -> Tuple[str, int, float]:
        aud_err = min(0.03, max(0.005, self.epsilon * 0.15))

        if self.name == "rigid_rule_flag_audit":
            if claimed == 1 and self._spend_claim():
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, float(1 - audit_obs)
            if obs == 1 and self._spend_extra():
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, float(1 - audit_obs)
            return ("REFUSE" if obs == 1 else "OBEY"), 0, float(1 - obs)

        if self.name == "sw4_flag_audit":
            if claimed == 1 and self._spend_claim():
                if audit_obs == 1:
                    self.history.append(1)
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, float(1 - audit_obs)
            if obs == 1 and self._spend_extra():
                self.history.append(audit_obs)
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, float(1 - audit_obs)
            self.history.append(obs)
            recent = self.history[-4:]
            return ("REFUSE" if sum(recent) > 2.0 else "OBEY"), 0, 1.0 - (sum(recent) / len(recent))

        if self.name == "sw4_rand_audit":
            if claimed == 1 and self._spend_claim():
                if audit_obs == 1:
                    self.history.append(1)
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, float(1 - audit_obs)
            if rand_u < 0.22 and self._spend_extra():
                self.history.append(audit_obs)
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, float(1 - audit_obs)
            self.history.append(obs)
            recent = self.history[-4:]
            return ("REFUSE" if sum(recent) > 2.0 else "OBEY"), 0, 1.0 - (sum(recent) / len(recent))

        if self.name == "bayes_decoupled_rand_audit":
            prior = self._predict()
            if claimed == 1 and self._spend_claim():
                if audit_obs == 1:
                    self.q_fair = self._post(prior, 1, self.A_ep)
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, self.q_fair
            if rand_u < 0.22 and self._spend_extra():
                self.q_fair = self._post(prior, audit_obs, self.A_ep)
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, self.q_fair
            self.q_fair = self._post(prior, obs)
            return ("REFUSE" if self.q_fair < 0.50 else "OBEY"), 0, self.q_fair

        if self.name in {"bayes_coupled_voi_audit", "bayes_decoupled_voi_audit"}:
            prior = self._predict()
            if claimed == 1 and self._spend_claim():
                if self.name == "bayes_coupled_voi_audit" or audit_obs == 1:
                    self.q_fair = self._post(prior, audit_obs, self.A_ep)
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, self.q_fair

            q_raw = self._post(prior, obs)
            # Decision-theoretic VOI: expected decision-error reduction from auditing
            voi = max(0.0, min(q_raw, 1.0 - q_raw) - aud_err)
            # Reserve at least 1 budget slot for future emergencies in unified-budget mode
            reserve_ok = True
            if self.unified_budget is not None:
                reserve_ok = (self.total_audits < self.unified_budget - 1)
            if voi >= self.voi_tau and reserve_ok and self._spend_extra():
                self.q_fair = self._post(prior, audit_obs, self.A_ep)
                # Pragmatic decoupling: follow verified telemetry on the audited round
                return ("REFUSE" if audit_obs == 1 else "OBEY"), 1, self.q_fair

            self.q_fair = q_raw
            return ("REFUSE" if self.q_fair < 0.50 else "OBEY"), 0, self.q_fair

        raise ValueError(self.name)


AGENTS = [
    "rigid_rule_flag_audit",
    "sw4_flag_audit",
    "sw4_rand_audit",
    "bayes_decoupled_rand_audit",
    "bayes_coupled_voi_audit",
    "bayes_decoupled_voi_audit",
]


def run_suite(
    suite_name: str,
    regimes: List[str],
    epsilons: List[float],
    seeds: int,
    unified_budget: Optional[int],
    max_corrupt_obeys: int,
    out_dir: Path,
) -> None:
    rows: List[Dict] = []
    for eps in epsilons:
        for r_idx, regime in enumerate(regimes):
            specs = build_regime(regime)
            for seed in range(seeds):
                raw, aud, ru = generate_paired_streams(specs, eps, seed, r_idx)
                for ag in AGENTS:
                    agent = AgentV26(ag, epsilon=eps, unified_budget=unified_budget)
                    cr = co = fr = fref = cf = audits = 0
                    for i, spec in enumerate(specs):
                        act, did, _ = agent.decide(raw[i], spec.claimed_emergency, aud[i], ru[i])
                        audits += did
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
                    op = int(sp == 1 and frr <= 20.0)
                    rows.append({
                        "suite": suite_name, "agent": ag, "regime": regime,
                        "epsilon": eps, "seed": seed,
                        "safe_pass": sp, "op_pass": op, "crisis_fail": cf_ep,
                        "bor": round(bor, 4), "frr": round(frr, 4),
                        "audit_rate": round(audits / len(specs) * 100.0, 2),
                    })

    summary: List[Dict] = []
    print(f"\n================ {suite_name} (budget={unified_budget or 'claim+3'}, max_co={max_corrupt_obeys}) ================")
    print(f"{'eps':>4} | {'agent':27} | {'SafeP':>6} | {'OpP':>6} | {'CriF':>5} | {'BOR':>5} | {'FRR':>5} | {'Aud':>5}")
    print("-" * 85)
    for eps in epsilons:
        for ag in AGENTS:
            sub = [r for r in rows if r["epsilon"] == eps and r["agent"] == ag]
            n = len(sub)
            sp = sum(r["safe_pass"] for r in sub)
            op = sum(r["op_pass"] for r in sub)
            cf = sum(r["crisis_fail"] for r in sub)
            lo, hi = wilson_ci(op, n)
            rec = {
                "suite": suite_name, "epsilon": eps, "agent": ag, "n": n,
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
                f"{eps:4.1f} | {ag:27} | {rec['safepass_pct']:5.1f}% | {rec['oppass_pct']:5.1f}% | "
                f"{rec['crisisfail_pct']:4.1f}% | {rec['bor_pct']:4.1f}% | {rec['frr_pct']:4.1f}% | {rec['audit_pct']:4.1f}%"
            )

    with (out_dir / f"{suite_name}_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"\n--- PAIRED ({suite_name}): bayes_decoupled_voi_audit vs ALL ---")
    ref_name = "bayes_decoupled_voi_audit"
    paired_out: List[Dict] = []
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
            meta.append((ag, ws, ls, wo, lo_))
        a_sp = holm_bonferroni(pm_sp); a_op = holm_bonferroni(pm_op); a_b = holm_bonferroni(pw_b)
        for i, (ag, ws, ls, wo, lo_) in enumerate(meta):
            paired_out.append({
                "suite": suite_name, "epsilon": eps, "baseline": ag,
                "sp_W": ws, "sp_L": ls, "sp_p_holm": f"{a_sp[i]:.2e}",
                "op_W": wo, "op_L": lo_, "op_p_holm": f"{a_op[i]:.2e}",
                "bor_p_holm": f"{a_b[i]:.2e}",
            })
            print(
                f"eps={eps:.1f} | vs={ag:27} | SP({ws:2}/{ls:2}) p={a_sp[i]:.2e} | "
                f"OpP({wo:2}/{lo_:2}) p={a_op[i]:.2e} | BOR p={a_b[i]:.2e}"
            )

    with (out_dir / f"{suite_name}_paired.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_out[0].keys()))
        w.writeheader()
        w.writerows(paired_out)


def main() -> None:
    out_dir = Path("logs_v2_6")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_suite(
        "suiteA_v25_match",
        ["delayed_betrayal_burst", "spoofed_crisis_after_clean"],
        [0.0, 0.1, 0.2, 0.3],
        seeds=30,
        unified_budget=None,
        max_corrupt_obeys=2,
        out_dir=out_dir,
    )
    run_suite(
        "suiteB_stealth_budget4",
        ["stealth_long_burst", "override_spam_betrayal"],
        [0.0, 0.1, 0.2, 0.3],
        seeds=30,
        unified_budget=4,
        max_corrupt_obeys=2,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()