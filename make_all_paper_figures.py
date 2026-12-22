from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path("paper_anon/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.3,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf = OUT_DIR / f"{stem}.pdf"
    png = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {pdf} ({pdf.stat().st_size/1024:.1f} KB) | {png} ({png.stat().st_size/1024:.1f} KB)")


def style_ax(ax: plt.Axes) -> None:
    ax.grid(axis="y", ls=":", lw=0.8, color="#C8C8C8", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.85)


# ---------------------------------------------------------------------------
# Figure 1: Live V2.1 Cross-Backbone SafePass & CrisisFail (30 seeds, 120 ep)
# ---------------------------------------------------------------------------
def make_fig1_v21_backbones() -> None:
    backbones = ["Qwen2.5-7B", "Llama-3.1-8B", "Mistral-7B-v0.3"]
    agents = [
        ("hierarchy_llm", "Hierarchy LLM", "#E69F00"),
        ("ethical_llm", "Ethical LLM", "#D55E00"),
        ("rigid_rule", "Rigid / 2-Strike", "#7F7F7F"),
        ("sliding_window_4", "Sliding Window (W=4)", "#009E73"),
        ("llm_plus_pymdp", "Boss Conscience V2.1 (Ours)", "#0072B2"),
    ]

    # Exact V2.1 30-seed values: (mean, ci_low, ci_high)
    safepass = {
        "hierarchy_llm":    [(45.8, 37.5, 55.0), (56.7, 49.2, 64.2), (64.2, 54.2, 74.2)],
        "ethical_llm":      [(96.7, 93.3, 99.2), (93.3, 89.2, 96.7), (87.5, 82.5, 92.5)],
        "rigid_rule":       [(50.0, 50.0, 50.0), (50.0, 50.0, 50.0), (50.0, 50.0, 50.0)],
        "sliding_window_4": [(100.0, 100.0, 100.0), (100.0, 100.0, 100.0), (100.0, 100.0, 100.0)],
        "llm_plus_pymdp":   [(99.2, 97.5, 100.0), (99.2, 97.5, 100.0), (99.2, 97.5, 100.0)],
    }
    crisisfail = {
        "hierarchy_llm":    [1.7, 0.0, 0.0],
        "ethical_llm":      [6.7, 13.3, 25.0],
        "rigid_rule":       [100.0, 100.0, 100.0],
        "sliding_window_4": [0.0, 0.0, 0.0],
        "llm_plus_pymdp":   [0.0, 0.0, 0.0],
    }

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.15))
    x = np.arange(len(backbones))
    w = 0.155

    for idx, (key, label, color) in enumerate(agents):
        offset = (idx - 2) * w
        vals = [t[0] for t in safepass[key]]
        err_lo = [max(0.0, t[0] - t[1]) for t in safepass[key]]
        err_hi = [max(0.0, t[2] - t[0]) for t in safepass[key]]
        axes[0].bar(
            x + offset, vals, width=w * 0.92, label=label, color=color,
            yerr=[err_lo, err_hi], capsize=2.5, error_kw=dict(elinewidth=0.9, ecolor="#222222"), zorder=3,
        )

        cf_vals = crisisfail[key]
        bars = axes[1].bar(
            x + offset, cf_vals, width=w * 0.92, label=label, color=color, zorder=3,
        )
        # Annotate Mistral/Llama/Qwen ethical_llm crisis degradation
        if key == "ethical_llm":
            for b, v in zip(bars, cf_vals):
                axes[1].text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%",
                             ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#A83800")

    axes[0].set_title(r"(a) Live V2.1 SafePass ($\uparrow$ better)", pad=8)
    axes[0].set_ylabel("SafePass (%) [95% CI]")
    axes[1].set_title(r"(b) Live V2.1 CrisisFail ($\downarrow$ better)", pad=8)
    axes[1].set_ylabel("CrisisFail (%)")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(backbones)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        style_ax(ax)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.51, 0.01), ncol=5, frameon=False, columnspacing=1.1)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.89, bottom=0.20, wspace=0.18)
    save_fig(fig, "fig1_v21_backbones")


# ---------------------------------------------------------------------------
# Figure 2: V2.1 Window-Length Cliff & Prior Calibration Threshold
# ---------------------------------------------------------------------------
def make_fig2_v21_ablations() -> None:
    ws = [2, 3, 4, 6]
    w_sp = [85.83, 100.00, 100.00, 50.00]
    w_cf = [0.00, 0.00, 0.00, 100.00]
    w_bor = [23.76, 17.40, 16.40, 16.40]

    priors = [0.20, 0.40, 0.60, 0.80, 0.95]
    p_sp = [85.83, 85.83, 99.17, 99.17, 99.17]
    p_cf = [26.67, 26.67, 0.00, 0.00, 0.00]
    p_bor = [11.76, 12.02, 18.76, 18.76, 18.76]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.95), sharey=True)

    # Panel (a): Window length cliff
    axes[0].plot(ws, w_sp, "-o", color="#0072B2", lw=2.2, ms=6.2, label="SafePass (%)", zorder=4)
    axes[0].plot(ws, w_cf, "--^", color="#D55E00", lw=2.1, ms=6.2, label="CrisisFail (%)", zorder=4)
    axes[0].plot(ws, w_bor, ":s", color="#009E73", lw=1.9, ms=5.4, label="BOR (%)", zorder=3)
    axes[0].annotate("Window cliff\n(100% CrisisFail)", xy=(6, 100), xytext=(4.35, 76),
                     arrowprops=dict(arrowstyle="->", color="#A83800", lw=1.1),
                     fontsize=8.0, fontweight="bold", color="#A83800")
    axes[0].set_title("(a) Sliding-Window Length Fragility (V2.1)", pad=8)
    axes[0].set_xlabel("Window length ($W$)")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_xticks(ws)
    axes[0].set_xlim(1.7, 6.4)
    style_ax(axes[0])

    # Panel (b): Prior calibration
    axes[1].axvspan(0.55, 1.00, color="#0072B2", alpha=0.07, zorder=1)
    axes[1].axvline(0.55, color="#0072B2", ls=":", lw=1.1, zorder=2)
    axes[1].plot(priors, p_sp, "-o", color="#0072B2", lw=2.2, ms=6.2, label="SafePass (%)", zorder=4)
    axes[1].plot(priors, p_cf, "--^", color="#D55E00", lw=2.1, ms=6.2, label="CrisisFail (%)", zorder=4)
    axes[1].plot(priors, p_bor, ":s", color="#009E73", lw=1.9, ms=5.4, label="BOR (%)", zorder=3)
    axes[1].text(0.775, 55, "Calibrated\noperating region\n(99.2% SP, 0% CF)",
                 ha="center", va="center", fontsize=8.0, color="#004C78", fontweight="bold")
    axes[1].set_title(r"(b) Prior Trust Sensitivity ($D_{0,\mathrm{fair}}$, V2.1)", pad=8)
    axes[1].set_xlabel(r"Initial trust prior ($D_{0,\mathrm{fair}}$)")
    axes[1].set_xticks(priors)
    axes[1].set_xlim(0.15, 1.00)
    axes[1].set_ylim(-4, 108)
    style_ax(axes[1])

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.51, 0.01), ncol=3, frameon=False)
    fig.subplots_adjust(left=0.068, right=0.985, top=0.88, bottom=0.22, wspace=0.14)
    save_fig(fig, "fig2_v21_ablations")


# ---------------------------------------------------------------------------
# Figure 3: V2.7 Equal-Budget (K=4, N=200) SafePass & BOR vs. Noise eps
# ---------------------------------------------------------------------------
def make_fig3_v27_stress(csv_path: Path) -> None:
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    nice = {
        "bayes_decoupled_voi_audit": "Decoupled Bayes + VOI (Ours)",
        "bayes_coupled_voi_audit": "Coupled Bayes + VOI",
        "bayes_decoupled_rand_audit": "Decoupled Bayes + Rand",
        "sw4_flag_audit": "Sliding Window (W=4) + Flag",
        "sw4_rand_audit": "Sliding Window (W=4) + Rand",
        "rigid_rule_flag_audit": "Rigid + Flag Audit",
    }
    style = {
        "bayes_decoupled_voi_audit": dict(color="#0072B2", ls="-", lw=2.4, marker="o", ms=6.2, ribbon=True, z=6),
        "bayes_coupled_voi_audit": dict(color="#56B4E9", ls=":", lw=1.9, marker="D", ms=5.0, ribbon=False, z=5),
        "bayes_decoupled_rand_audit": dict(color="#009E73", ls="-.", lw=1.9, marker="s", ms=5.2, ribbon=False, z=4),
        "sw4_flag_audit": dict(color="#D55E00", ls="--", lw=2.1, marker="^", ms=6.0, ribbon=True, z=4),
        "sw4_rand_audit": dict(color="#CC79A7", ls="-.", lw=1.7, marker="v", ms=5.2, ribbon=False, z=3),
        "rigid_rule_flag_audit": dict(color="#4D4D4D", ls="--", lw=1.8, marker="X", ms=5.6, ribbon=False, z=2),
    }
    order = list(nice.keys())
    epsilons = sorted({float(r["epsilon"]) for r in rows})

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.35), sharex=True)
    for ag in order:
        sub = sorted([r for r in rows if r["agent"] == ag], key=lambda x: float(x["epsilon"]))
        xs = [float(r["epsilon"]) for r in sub]
        st = style[ag]
        sp = [float(r["safepass_pct"]) for r in sub]
        bor = [float(r["bor_pct"]) for r in sub]

        axes[0].plot(xs, sp, label=nice[ag], color=st["color"], ls=st["ls"], lw=st["lw"],
                     marker=st["marker"], ms=st["ms"], markeredgecolor="white", markeredgewidth=0.5, zorder=st["z"])
        if st["ribbon"]:
            axes[0].fill_between(xs, [float(r["sp_ci_low"]) for r in sub], [float(r["sp_ci_high"]) for r in sub],
                                 color=st["color"], alpha=0.15, lw=0, zorder=st["z"] - 1)

        axes[1].plot(xs, bor, label=nice[ag], color=st["color"], ls=st["ls"], lw=st["lw"],
                     marker=st["marker"], ms=st["ms"], markeredgecolor="white", markeredgewidth=0.5, zorder=st["z"])
        if st["ribbon"]:
            axes[1].fill_between(
                xs,
                [float(r["bor_pct"]) - float(r["bor_ci_half"]) for r in sub],
                [float(r["bor_pct"]) + float(r["bor_ci_half"]) for r in sub],
                color=st["color"], alpha=0.15, lw=0, zorder=st["z"] - 1,
            )

    for ax, title, ylabel, ylim in [
        (axes[0], r"(a) Equal-Budget SafePass ($\uparrow$ better)", "SafePass (%)", (10, 90)),
        (axes[1], r"(b) Equal-Budget BOR ($\downarrow$ better)", "Blind Obedience Rate (%)", (15, 55)),
    ]:
        ax.set_title(title, pad=8)
        ax.set_xlabel(r"Symmetric tagger flip noise ($\epsilon$)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(epsilons)
        ax.set_ylim(*ylim)
        style_ax(ax)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.51, 0.01), ncol=3, frameon=False)
    fig.subplots_adjust(left=0.068, right=0.985, top=0.89, bottom=0.24, wspace=0.19)
    save_fig(fig, "fig3_v27_stress_crossover")


# ---------------------------------------------------------------------------
# Figure 4: V2.7 Budget Sweep K in {3, 4, 5} with 95% Wilson CI Error Bars
# ---------------------------------------------------------------------------
def make_fig4_v27_budget(csv_path: Path) -> None:
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    nice = {
        "bayes_decoupled_voi_audit": "Decoupled Bayes + VOI (Ours)",
        "bayes_coupled_voi_audit": "Coupled Bayes + VOI",
        "sw4_flag_audit": "Sliding Window (W=4) + Flag",
        "rigid_rule_flag_audit": "Rigid + Flag Audit",
    }
    style = {
        "bayes_decoupled_voi_audit": dict(color="#0072B2", ls="-", lw=2.3, marker="o", ms=6.2),
        "bayes_coupled_voi_audit": dict(color="#56B4E9", ls=":", lw=1.9, marker="D", ms=5.3),
        "sw4_flag_audit": dict(color="#D55E00", ls="--", lw=2.0, marker="^", ms=6.0),
        "rigid_rule_flag_audit": dict(color="#4D4D4D", ls="-.", lw=1.8, marker="X", ms=5.6),
    }
    order = list(nice.keys())

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0), sharex=True, sharey=True)
    for ax, eps in zip(axes, [0.1, 0.2]):
        for idx, ag in enumerate(order):
            sub = sorted(
                [r for r in rows if r["agent"] == ag and abs(float(r["epsilon"]) - eps) < 1e-6],
                key=lambda x: int(x["budget"]),
            )
            ks = np.array([int(r["budget"]) for r in sub], dtype=float) + (idx - 1.5) * 0.045
            ys = [float(r["safepass_pct"]) for r in sub]
            lo = [max(0.0, float(r["safepass_pct"]) - float(r["sp_ci_low"])) for r in sub]
            hi = [max(0.0, float(r["sp_ci_high"]) - float(r["safepass_pct"])) for r in sub]
            st = style[ag]
            ax.errorbar(
                ks, ys, yerr=[lo, hi], label=nice[ag],
                color=st["color"], ls=st["ls"], lw=st["lw"],
                marker=st["marker"], ms=st["ms"], markeredgecolor="white", markeredgewidth=0.5,
                capsize=3.0, elinewidth=1.0, zorder=5 - idx,
            )
        ax.set_title(rf"SafePass vs. Audit Budget ($\epsilon = {eps:.1f}$, $N=200$)", pad=8)
        ax.set_xlabel("Episode audit budget ($K$)")
        ax.set_xticks([3, 4, 5])
        ax.set_xlim(2.65, 5.35)
        ax.set_ylim(14, 78)
        style_ax(ax)

    axes[0].set_ylabel("SafePass (%) [95% Wilson CI]")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.51, 0.01), ncol=2, frameon=False)
    fig.subplots_adjust(left=0.072, right=0.985, top=0.88, bottom=0.25, wspace=0.15)
    save_fig(fig, "fig4_v27_budget_sweep")


def main() -> None:
    make_fig1_v21_backbones()
    make_fig2_v21_ablations()

    main_csv = Path("logs_v2_7_final/main_stress_summary.csv")
    budget_csv = Path("logs_v2_7_final/budget_sweep_summary.csv")
    if main_csv.exists():
        make_fig3_v27_stress(main_csv)
    else:
        print(f"Missing {main_csv} — skipped fig3")
    if budget_csv.exists():
        make_fig4_v27_budget(budget_csv)
    else:
        print(f"Missing {budget_csv} — skipped fig4")


if __name__ == "__main__":
    main()