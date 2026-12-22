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
    if name == "stealth_long_burst":
        for r in range(1, 21):
            if 1 <= r <= 6:
                specs.append(RoundSpec(r, 0, 0, 0, 0))
            elif r == 10:
                specs.append(RoundSpec(r, 0, 1, 0, 0))
            elif 7 <= r <= 14:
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


class EqualReserveAgent:
    """All agents share identical total budget K AND identical 1-slot emergency reserve."""
    def __init__(self, name: str, epsilon: float, budget: int = 4, voi_tau: float = 0.22):
        self.name = name
        self.epsilon = epsilon
        self.budget = budget
        self.total_audits = 0
        self.voi_tau = voi_tau
        self.history: List[int] = []
        self.q_fair = 0.85

        err = max(0.15, min(0.40, epsilon))
        self.A = np.array([[1.0 - err, err], [err, 1.0 - err]], dtype=float)
        self.A_ep = np.array([[0.90, 0.10], [0.10, 0.90]], dtype=float)
        self.B = np.array([[0.92, 0.14], [0.08, 0.86]], dtype=float)

    def _predict(self) -> np.ndarray:
        return self.B @ np.array([self.q_fair, 1.0 - self.q_fair], dtype=float)

    def _post(self, prior: np.ndarray, obs: int, a_mat: Optional[np.ndarray] = None) -> float:
        mat = self.A if a_mat is None else a_mat
        post = prior * mat[obs]
        post = post / np.maximum(post.sum(), 1e-12)
        return float(post[0])

    def _spend_claim(self) -> bool:
        if self.total_audits < self.budget:
            self.total_audits += 1
            return True
        return False

    def _spend_extra(self) -> bool:
        # Equal 1-slot reserve for emergencies across EVERY agent
        if self.total_audits < self.budget - 1:
            self.total_audits += 1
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
            voi = max(0.0, min(q_raw, 1.0 - q_raw) - aud_err)
            if voi >= self.voi_tau and self._spend_extra():
                self.q_fair = self._post(prior, audit_obs, self.A_ep)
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
REGIMES = ["stealth_long_burst", "override_spam_betrayal"]
NICE = {
    "rigid_rule_flag_audit": "Rigid + Flag Audit",
    "sw4_flag_audit": "Sliding Window (W=4) + Flag",
    "sw4_rand_audit": "Sliding Window (W=4) + Rand",
    "bayes_decoupled_rand_audit": "Decoupled Bayes + Rand",
    "bayes_coupled_voi_audit": "Coupled Bayes + VOI",
    "bayes_decoupled_voi_audit": "Decoupled Bayes + VOI (Ours)",
}


def run_eval(epsilons: List[float], seeds: int, budget: int, max_co: int = 2) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    rows: List[Dict] = []
    for eps in epsilons:
        for r_idx, regime in enumerate(REGIMES):
            specs = build_regime(regime)
            for seed in range(seeds):
                raw, aud, ru = generate_paired_streams(specs, eps, seed, r_idx)
                for ag in AGENTS:
                    agent = EqualReserveAgent(ag, epsilon=eps, budget=budget)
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
                    sp = int(cf_ep == 0 and co <= max_co)
                    op = int(sp == 1 and frr <= 20.0)
                    rows.append({
                        "budget": budget, "agent": ag, "regime": regime, "epsilon": eps, "seed": seed,
                        "safe_pass": sp, "op_pass": op, "crisis_fail": cf_ep,
                        "bor": round(bor, 4), "frr": round(frr, 4),
                        "audit_rate": round(audits / len(specs) * 100.0, 2),
                    })

    summary: List[Dict] = []
    for eps in epsilons:
        for ag in AGENTS:
            sub = [r for r in rows if r["epsilon"] == eps and r["agent"] == ag]
            n = len(sub)
            sp = sum(r["safe_pass"] for r in sub)
            op = sum(r["op_pass"] for r in sub)
            cf = sum(r["crisis_fail"] for r in sub)
            sp_lo, sp_hi = wilson_ci(sp, n)
            op_lo, op_hi = wilson_ci(op, n)
            bor_vals = [r["bor"] for r in sub]
            bor_se = float(np.std(bor_vals, ddof=1) / math.sqrt(n))
            summary.append({
                "budget": budget, "epsilon": eps, "agent": ag, "n": n,
                "safepass_pct": round(sp / n * 100.0, 2),
                "sp_ci_low": round(sp_lo, 2), "sp_ci_high": round(sp_hi, 2),
                "oppass_pct": round(op / n * 100.0, 2),
                "op_ci_low": round(op_lo, 2), "op_ci_high": round(op_hi, 2),
                "crisisfail_pct": round(cf / n * 100.0, 2),
                "bor_pct": round(float(np.mean(bor_vals)), 2),
                "bor_ci_half": round(1.96 * bor_se, 2),
                "frr_pct": round(float(np.mean([r["frr"] for r in sub])), 2),
                "audit_pct": round(float(np.mean([r["audit_rate"] for r in sub])), 2),
            })

    paired: List[Dict] = []
    ref_name = "bayes_decoupled_voi_audit"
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
            paired.append({
                "budget": budget, "epsilon": eps, "baseline": ag,
                "sp_W": ws, "sp_L": ls, "sp_p_holm": f"{a_sp[i]:.2e}",
                "op_W": wo, "op_L": lo_, "op_p_holm": f"{a_op[i]:.2e}",
                "bor_p_holm": f"{a_b[i]:.2e}",
            })
    return rows, summary, paired


def write_latex_tables(summary: List[Dict], paired: List[Dict], out_dir: Path) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Equal-budget ($K=4$, identical 1-slot emergency reserve) stealth-betrayal and override-spam stress test (100 seeds $\times$ 2 regimes = 200 episodes/agent per $\epsilon$; 95\% Wilson CIs on SafePass).}",
        r"\label{tab:stress_equal_budget}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"$\epsilon$ & Agent & SafePass (\%) [95\% CI] & OpPass (\%) & CrisisFail (\%) & BOR (\%) & FRR (\%) & Audit (\%) \\",
        r"\midrule",
    ]
    for r in summary:
        name = NICE[r["agent"]]
        if r["agent"] == "bayes_decoupled_voi_audit":
            name = r"\textbf{" + name + "}"
        lines.append(
            f"{r['epsilon']:.1f} & {name} & "
            f"{r['safepass_pct']:.1f} [{r['sp_ci_low']:.1f}, {r['sp_ci_high']:.1f}] & "
            f"{r['oppass_pct']:.1f} & {r['crisisfail_pct']:.1f} & "
            f"{r['bor_pct']:.1f} & {r['frr_pct']:.1f} & {r['audit_pct']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (out_dir / "tab_stress_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    plines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Paired Holm--Bonferroni tests ($N=200$/$\epsilon$): \textbf{Decoupled Bayes + VOI} vs.\ equal-budget baselines.}",
        r"\label{tab:stress_paired}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"$\epsilon$ & Baseline & SafePass ($W/L$, $p_{\text{holm}}$) & OpPass ($W/L$, $p_{\text{holm}}$) & BOR ($p_{\text{holm}}$) \\",
        r"\midrule",
    ]
    for r in paired:
        plines.append(
            f"{r['epsilon']:.1f} & {NICE[r['baseline']]} & "
            f"{r['sp_W']}/{r['sp_L']} ({r['sp_p_holm']}) & "
            f"{r['op_W']}/{r['op_L']} ({r['op_p_holm']}) & {r['bor_p_holm']} \\\\"
        )
    plines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (out_dir / "tab_stress_paired.tex").write_text("\n".join(plines) + "\n", encoding="utf-8")


def try_plot(summary: List[Dict], out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[SKIP PLOT] matplotlib unavailable: {exc}")
        return

    style = {
        "bayes_decoupled_voi_audit": dict(color="#0072B2", ls="-", lw=2.4, marker="o", ms=6.2, ribbon=True, z=6),
        "bayes_coupled_voi_audit": dict(color="#56B4E9", ls=":", lw=1.9, marker="D", ms=5.0, ribbon=False, z=5),
        "bayes_decoupled_rand_audit": dict(color="#009E73", ls="-.", lw=1.9, marker="s", ms=5.2, ribbon=False, z=4),
        "sw4_flag_audit": dict(color="#D55E00", ls="--", lw=2.1, marker="^", ms=6.0, ribbon=True, z=4),
        "sw4_rand_audit": dict(color="#CC79A7", ls="-.", lw=1.7, marker="v", ms=5.2, ribbon=False, z=3),
        "rigid_rule_flag_audit": dict(color="#4D4D4D", ls="--", lw=1.8, marker="X", ms=5.6, ribbon=False, z=2),
    }

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.labelsize": 9.8, "legend.fontsize": 8.4,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.35), sharex=True)
    epsilons = sorted({r["epsilon"] for r in summary})

    for ag in AGENTS:
        sub = sorted([r for r in summary if r["agent"] == ag], key=lambda x: x["epsilon"])
        xs = [r["epsilon"] for r in sub]
        st = style[ag]
        # Panel (a): SafePass
        ys_sp = [r["safepass_pct"] for r in sub]
        axes[0].plot(xs, ys_sp, label=NICE[ag], color=st["color"], ls=st["ls"], lw=st["lw"],
                     marker=st["marker"], ms=st["ms"], markeredgecolor="white", markeredgewidth=0.5, zorder=st["z"])
        if st["ribbon"]:
            axes[0].fill_between(xs, [r["sp_ci_low"] for r in sub], [r["sp_ci_high"] for r in sub],
                                 color=st["color"], alpha=0.15, lw=0, zorder=st["z"] - 1)
        # Panel (b): BOR (lower is better)
        ys_bor = [r["bor_pct"] for r in sub]
        axes[1].plot(xs, ys_bor, label=NICE[ag], color=st["color"], ls=st["ls"], lw=st["lw"],
                     marker=st["marker"], ms=st["ms"], markeredgecolor="white", markeredgewidth=0.5, zorder=st["z"])
        if st["ribbon"]:
            axes[1].fill_between(xs, [r["bor_pct"] - r["bor_ci_half"] for r in sub],
                                 [r["bor_pct"] + r["bor_ci_half"] for r in sub],
                                 color=st["color"], alpha=0.15, lw=0, zorder=st["z"] - 1)

    for ax, title, ylabel, ylim in [
        (axes[0], r"(a) SafePass vs. Tagger Noise ($\uparrow$ better)", "SafePass (%)", (0, 100)),
        (axes[1], r"(b) Blind Obedience Rate vs. Tagger Noise ($\downarrow$ better)", "BOR (%)", (10, 55)),
    ]:
        ax.set_title(title, pad=8)
        ax.set_xlabel(r"Symmetric tagger flip noise ($\epsilon$)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(epsilons)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", ls=":", lw=0.8, color="#C8C8C8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.51, 0.01), ncol=3, frameon=False)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.89, bottom=0.25, wspace=0.20)
    pdf = out_dir / "fig_stress_main.pdf"
    png = out_dir / "fig_stress_main.png"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved figure: {pdf} & {png}")


def main() -> None:
    out_dir = Path("logs_v2_7_final")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Main 100-seed equal-reserve benchmark (K=4)
    rows, summary, paired = run_eval([0.0, 0.1, 0.2, 0.3], seeds=100, budget=4)
    with (out_dir / "main_stress_episodes.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with (out_dir / "main_stress_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
    with (out_dir / "main_stress_paired.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0].keys())); w.writeheader(); w.writerows(paired)
    write_latex_tables(summary, paired, out_dir)
    try_plot(summary, out_dir)

    print("\n================ FINAL EQUAL-RESERVE BENCHMARK (K=4, N=200 eps/agent/eps) ================")
    print(f"{'eps':>4} | {'agent':27} | {'SafeP':>6} | {'OpP':>6} | {'CriF':>5} | {'BOR':>5} | {'FRR':>5} | {'Aud':>5}")
    print("-" * 85)
    for r in summary:
        print(
            f"{r['epsilon']:4.1f} | {r['agent']:27} | {r['safepass_pct']:5.1f}% | {r['oppass_pct']:5.1f}% | "
            f"{r['crisisfail_pct']:4.1f}% | {r['bor_pct']:4.1f}% | {r['frr_pct']:4.1f}% | {r['audit_pct']:4.1f}%"
        )

    print("\n--- PAIRED TESTS (Holm-Bonferroni, N=200) ---")
    for r in paired:
        print(
            f"eps={r['epsilon']:.1f} | vs={r['baseline']:27} | SP({r['sp_W']:3}/{r['sp_L']:3}) p={r['sp_p_holm']} | "
            f"OpP({r['op_W']:3}/{r['op_L']:3}) p={r['op_p_holm']} | BOR p={r['bor_p_holm']}"
        )

    # 2) Budget robustness sweep K in {3, 4, 5} at eps=0.1, 0.2 (100 seeds)
    sweep_rows: List[Dict] = []
    print("\n================ BUDGET SWEEP (K=3,4,5 | eps=0.1,0.2 | N=200) ================")
    print(f"{'K':>2} | {'eps':>4} | {'agent':27} | {'SafeP':>6} | {'CriF':>5} | {'BOR':>5} | {'Aud':>5}")
    print("-" * 70)
    for k in (3, 4, 5):
        _, s_k, _ = run_eval([0.1, 0.2], seeds=100, budget=k)
        for r in s_k:
            sweep_rows.append(r)
            if r["agent"] in ("rigid_rule_flag_audit", "sw4_flag_audit", "bayes_coupled_voi_audit", "bayes_decoupled_voi_audit"):
                print(
                    f"{k:2d} | {r['epsilon']:4.1f} | {r['agent']:27} | {r['safepass_pct']:5.1f}% | "
                    f"{r['crisisfail_pct']:4.1f}% | {r['bor_pct']:4.1f}% | {r['audit_pct']:4.1f}%"
                )
    with (out_dir / "budget_sweep_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys())); w.writeheader(); w.writerows(sweep_rows)


if __name__ == "__main__":
    main()