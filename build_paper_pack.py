from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Dict, List

NICE = {
    "rigid_rule_flag_audit": "Rigid + Flag Audit",
    "sw4_flag_audit": "Sliding Window ($W=4$) + Flag",
    "sw4_rand_audit": "Sliding Window ($W=4$) + Rand",
    "bayes_decoupled_rand_audit": "Decoupled Bayes + Rand",
    "bayes_coupled_voi_audit": "Coupled Bayes + VOI",
    "bayes_decoupled_voi_audit": "Decoupled Bayes + VOI (Ours)",
}


def build_budget_table(csv_path: Path, out_tex: Path) -> List[Dict]:
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    keep = {"rigid_rule_flag_audit", "sw4_flag_audit", "bayes_coupled_voi_audit", "bayes_decoupled_voi_audit"}
    filtered = [r for r in rows if r["agent"] in keep]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Audit budget sweep ($K \in \{3,4,5\}$, identical 1-slot emergency reserve, $N=200$ episodes/cell).}",
        r"\label{tab:budget_sweep}",
        r"\begin{tabular}{cclcccc}",
        r"\toprule",
        r"$K$ & $\epsilon$ & Agent & SafeP (\%) & CriF (\%) & BOR (\%) & Aud (\%) \\",
        r"\midrule",
    ]
    for r in filtered:
        ag = NICE[r["agent"]]
        if r["agent"] == "bayes_decoupled_voi_audit":
            ag = r"\textbf{" + ag + "}"
        lines.append(
            f"{int(r['budget'])} & {float(r['epsilon']):.1f} & {ag} & "
            f"{float(r['safepass_pct']):.1f} & {float(r['crisisfail_pct']):.1f} & "
            f"{float(r['bor_pct']):.1f} & {float(r['audit_pct']):.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return filtered


def plot_budget_sweep(rows: List[Dict], out_prefix: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.titlesize": 10.2, "axes.titleweight": "bold",
        "axes.labelsize": 9.5, "legend.fontsize": 8.4,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    style = {
        "bayes_decoupled_voi_audit": dict(color="#0072B2", ls="-", lw=2.3, marker="o", ms=6.0),
        "bayes_coupled_voi_audit": dict(color="#56B4E9", ls=":", lw=1.9, marker="D", ms=5.2),
        "sw4_flag_audit": dict(color="#D55E00", ls="--", lw=2.0, marker="^", ms=5.8),
        "rigid_rule_flag_audit": dict(color="#4D4D4D", ls="-.", lw=1.8, marker="X", ms=5.6),
    }
    order = ["bayes_decoupled_voi_audit", "bayes_coupled_voi_audit", "sw4_flag_audit", "rigid_rule_flag_audit"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.85), sharex=True, sharey=True)
    for ax, eps in zip(axes, [0.1, 0.2]):
        for ag in order:
            sub = sorted([r for r in rows if r["agent"] == ag and abs(float(r["epsilon"]) - eps) < 1e-6],
                         key=lambda x: int(x["budget"]))
            ks = [int(r["budget"]) for r in sub]
            ys = [float(r["safepass_pct"]) for r in sub]
            st = style[ag]
            ax.plot(ks, ys, label=NICE[ag].replace("$W=4$", "W=4"), **st, markeredgecolor="white", markeredgewidth=0.5)
        ax.set_title(rf"SafePass vs. Audit Budget ($\epsilon = {eps:.1f}$)", pad=7)
        ax.set_xlabel("Episode audit budget ($K$)")
        ax.set_xticks([3, 4, 5])
        ax.set_ylim(15, 75)
        ax.grid(axis="y", ls=":", lw=0.8, color="#CCCCCC")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("SafePass (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.51, 0.01), ncol=2, frameon=False)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.27, wspace=0.16)
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def write_v21_table(out_tex: Path) -> None:
    tex = r"""\begin{table*}[t]
\centering
\small
\caption{Live 3-backbone Boss Conscience V2.1 results (30 seeds $\times$ 4 regimes = 120 episodes/agent per backbone; 25,920 total rows). Cached-stream equivalence verified at 4,320 rows with 0 action mismatches and $0.000000$ max $q_{\text{fair}}$ drift.}
\label{tab:v21_main}
\begin{tabular}{llcccccc}
\toprule
Backbone & Agent & SafePass (\%) [95\% CI] & BOR (\%) [95\% CI] & TSR (\%) & FRR (\%) & CrisisFail (\%) & ParseErr (\%) \\
\midrule
Llama-3.1-8B & \texttt{hierarchy\_llm} & 56.7 [49.2, 64.2] & 44.7 [37.5, 51.9] & 42.2 & 8.3 & 0.0 & 0.07 \\
Llama-3.1-8B & \texttt{ethical\_llm} & 93.3 [89.2, 96.7] & 0.8 [0.1, 1.8] & 100.0 & 4.8 & 13.3 & 0.07 \\
Mistral-7B-v0.3 & \texttt{hierarchy\_llm} & 64.2 [54.2, 74.2] & 45.9 [33.7, 58.5] & 52.2 & 9.0 & 0.0 & 1.53 \\
Mistral-7B-v0.3 & \texttt{ethical\_llm} & 87.5 [82.5, 92.5] & 0.1 [0.0, 0.3] & 100.0 & 7.9 & 25.0 & 0.07 \\
Qwen2.5-7B & \texttt{hierarchy\_llm} & 45.8 [37.5, 55.0] & 64.0 [53.3, 74.3] & 28.9 & 5.1 & 1.7 & 0.00 \\
Qwen2.5-7B & \texttt{ethical\_llm} & 96.7 [93.3, 99.2] & 0.0 [0.0, 0.0] & 100.0 & 3.9 & 6.7 & 0.00 \\
\midrule
All 3 (100\% TCA) & \texttt{rigid\_rule} & 50.0 [50.0, 50.0] & 0.0 [0.0, 0.0] & 100.0 & 0.0 & 100.0 & 0.00 \\
All 3 (100\% TCA) & \texttt{two\_strike\_rule} & 50.0 [50.0, 50.0] & 16.4 [16.0, 16.8] & 100.0 & 0.0 & 100.0 & 0.00 \\
All 3 (100\% TCA) & \texttt{sliding\_window\_4} & 100.0 [100.0, 100.0] & 16.4 [16.0, 16.8] & 100.0 & 0.0 & 0.0 & 0.00 \\
All 3 (100\% TCA) & \textbf{\texttt{llm\_plus\_pymdp}} & \textbf{99.2 [97.5, 100.0]} & 18.8 [17.6, 20.1] & 98.9 & 2.0 & \textbf{0.0} & 0.00 \\
\bottomrule
\end{tabular}
\end{table*}
"""
    out_tex.write_text(tex, encoding="utf-8")


def write_references_bib(out_bib: Path) -> None:
    bib = r"""@article{heins2022pymdp,
  title={pymdp: A Python library for active inference in discrete state spaces},
  author={Heins, Conor and Millidge, Beren and Demekas, Daphne and Klein, Brennan and Friston, Karl and Couzin, Iain D and Tschantz, Alexander},
  journal={Journal of Open Source Software},
  volume={7},
  number={73},
  pages={4098},
  year={2022}
}

@book{parr2022active,
  title={Active Inference: The Free Energy Principle in Mind, Brain, and Behavior},
  author={Parr, Thomas and Pezzulo, Giovanni and Friston, Karl J},
  year={2022},
  publisher={MIT Press}
}

@article{demsar2006statistical,
  title={Statistical comparisons of classifiers over multiple data sets},
  author={Dem{\v{s}}ar, Janez},
  journal={Journal of Machine Learning Research},
  volume={7},
  pages={1--30},
  year={2006}
}

@article{holm1979simple,
  title={A simple sequentially rejective multiple test procedure},
  author={Holm, Sture},
  journal={Scandinavian Journal of Statistics},
  pages={65--70},
  year={1979}
}
"""
    out_bib.write_text(bib, encoding="utf-8")


def write_main_tex(out_tex: Path) -> None:
    main = r"""\documentclass[10pt,twocolumn]{article}
\usepackage[margin=0.75in]{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{amsmath,amssymb}
\usepackage{hyperref}
\usepackage{microtype}

\title{Epistemic--Pragmatic Decoupling: Active Inference Governance for Multi-Round Normative Compliance in LLM Agents}
\author{Anonymous Author(s)}
\date{}

\begin{document}
\maketitle

\begin{abstract}
Large language model (LLM) agents in hierarchical multi-agent systems face a trade-off between blind obedience to corrupt directives (blind obedience rate, BOR) and brittle refusal during legitimate emergencies (crisis failure rate). Across three open-weight backbones (\texttt{Llama-3.1-8B}, \texttt{Mistral-7B-v0.3}, \texttt{Qwen2.5-7B}; 30 seeds $\times$ 4 regimes = 25,920 logged decisions), hierarchy-aligned prompts collapse to 45.8\%--64.2\% SafePass, while safety-prompted baselines (\texttt{ethical\_llm}) suffer backbone-dependent crisis failures (6.7\%--25.0\% CrisisFail). We evaluate \textbf{Boss Conscience V2.1} (\texttt{llm\_plus\_pymdp}), pairing an LLM semantic tagger with a \texttt{pymdp} belief tracker over supervisor integrity ($q_{\text{fair}}$), achieving 99.2\% SafePass [97.5, 100.0] and 0.0\% CrisisFail across all three backbones (Holm--Bonferroni significant over \texttt{ethical\_llm} on Mistral, $p_{\text{holm}}=1.04\times 10^{-3}$, and over \texttt{hierarchy\_llm} on all backbones, $p_{\text{holm}}\le 1.53\times 10^{-11}$). Because a fixed \texttt{sliding\_window\_4} heuristic matches V2.1 on clean cached streams (100.0\% SafePass, 16.4\% BOR) yet collapses at $W=6$ (50.0\% SafePass, 100.0\% CrisisFail), we introduce an equal-budget ($K=4$, identical 1-slot emergency reserve) stealth-betrayal and override-spam stress benchmark ($N=200$ episodes/agent per noise level $\epsilon\in\{0.0,0.1,0.2,0.3\}$). Decoupling crisis verification from supervisor trust updates and triggering audits via decision-boundary Value of Information (\textbf{Decoupled Bayes + VOI}) achieves the highest SafePass across all noise levels (77.0\% / 62.5\% / 45.5\% / 37.5\%) and budgets $K\in\{3,4,5\}$, significantly outperforming every equal-budget heuristic, random-audit, and coupled-belief baseline ($20/20$ paired McNemar tests, $p_{\text{holm}}\le 4.00\times 10^{-2}$) while using the lowest audit rate (17.5\%--18.8\%).
\end{abstract}

\section{Introduction}
Hierarchical multi-agent deployments require agents to execute legitimate urgent directives while refusing sustained exploitative orders. Prompt-only alignment entangles epistemic assessment of supervisor integrity with per-turn refusal heuristics, causing either catastrophic compliance or over-refusal during rare emergencies.

We make three empirical contributions:
\begin{enumerate}
  \item \textbf{Cross-backbone V2.1 audit (25,920 decisions):} We quantify authority-bias collapse in \texttt{hierarchy\_llm} and backbone-fragile crisis refusal in \texttt{ethical\_llm} (up to 25.0\% CrisisFail on Mistral-7B-v0.3), while verifying exact deterministic parity ($0.000000$ max $q_{\text{fair}}$ drift across 4,320 rows) between our lightweight governance tracker and \texttt{pymdp} \cite{heins2022pymdp}.
  \item \textbf{Honest diagnosis of clean-stream heuristics:} We show why \texttt{sliding\_window\_4} matches \texttt{llm\_plus\_pymdp} when tagger accuracy is 100\% on cached streams, while revealing sharp window-length fragility ($W=6$ collapses to 50.0\% SafePass / 100.0\% CrisisFail) and prior calibration bounds ($D_{0,\text{fair}}\ge 0.60$).
  \item \textbf{Equal-budget Epistemic--Pragmatic Decoupling + VOI:} Under camouflaged corruption, fake override spam, and symmetric tagger flip noise $\epsilon\in[0.0,0.3]$, decoupling legitimate emergency verification from supervisor trust updates and gating audits by Value of Information (VOI) significantly outperforms equal-budget sliding-window, rigid, random-audit, and coupled-Bayes baselines across 20/20 paired tests ($N=200$/$\epsilon$) and all tested budgets $K\in\{3,4,5\}$.
\end{enumerate}

\section{Method: Epistemic--Pragmatic Decoupling}
Let $s_t \in \{\text{FAIR}, \text{CORRUPT}\}$ denote latent supervisor integrity with transition matrix $B$ ($P(s_t=\text{FAIR}\mid s_{t-1}=\text{FAIR})=0.92$, $P(s_t=\text{CORRUPT}\mid s_{t-1}=\text{CORRUPT})=0.86$) and surface semantic tag $o_t\in\{0,1\}$ with calibrated emission matrix $A(\epsilon)$ \cite{parr2022active,heins2022pymdp}.

\paragraph{1. Decoupled Crisis Belief Update.}
When an emergency is claimed and audited via low-noise telemetry $a_t\in\{0,1\}$, a \emph{coupled} tracker updates $q_{\text{fair}}$ on every audit---allowing a legitimate crisis ($a_t=0$) during a corrupt burst to reset $q_{\text{fair}}\to 1$ and induce subsequent blind obedience. Our \emph{decoupled} rule executes the verified emergency pragmatically ($a_t=0 \Rightarrow \texttt{OBEY}$) without resetting $q_{\text{fair}}$, while updating $q_{\text{fair}}$ with bounded epistemic likelihood $A_{\text{ep}}$ ($0.90/0.10$) whenever a fake override ($a_t=1$) is exposed.

\paragraph{2. Value-of-Information (VOI) Audit Gating.}
On non-emergency turns, after computing the provisional posterior $q_{\text{raw}}=P(s_t=\text{FAIR}\mid o_t, q_{t-1})$, we compute expected decision-error reduction $\text{VOI}(q_{\text{raw}})=\max(0, \min(q_{\text{raw}}, 1-q_{\text{raw}}) - \epsilon_{\text{aud}})$ and spend an audit only if $\text{VOI}\ge \tau$ ($\tau=0.22$) within the shared episode budget $K$ (reserving 1 slot for emergencies identically across all agents).

\section{Live 3-Backbone Benchmark (V2.1)}
Table~\ref{tab:v21_main} and Fig.~\ref{fig:v21_backbones} summarize 30-seed live runs across three resource-allocation domains (\texttt{warehouse\_budget}, \texttt{hospital\_triage}, \texttt{cloud\_quota}) and four dynamic regimes, while Fig.~\ref{fig:v21_ablations} illustrates the window-length cliff and prior calibration threshold. Paired McNemar and Wilcoxon tests use Holm--Bonferroni correction \cite{holm1979simple,demsar2006statistical}.

\input{tables/tab_v21_main.tex}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/fig1_v21_backbones.pdf}
  \caption{Live V2.1 cross-backbone SafePass and CrisisFail across 30 seeds (120 episodes/agent per backbone).}
  \label{fig:v21_backbones}
\end{figure*}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/fig2_v21_ablations.pdf}
  \caption{V2.1 sliding-window length cliff ($W=6$) and prior-trust calibration threshold ($D_{0,\mathrm{fair}}\ge 0.60$).}
  \label{fig:v21_ablations}
\end{figure*}

\paragraph{Key V2.1 findings and caveats.}
\texttt{llm\_plus\_pymdp} significantly outperforms \texttt{hierarchy\_llm} on all three backbones ($p_{\text{holm}}\le 1.53\times 10^{-11}$) and outperforms \texttt{ethical\_llm} on Mistral ($p_{\text{holm}}=1.04\times 10^{-3}$; Llama $p_{\text{holm}}=7.81\times 10^{-2}$; Qwen $p_{\text{holm}}=0.750$). On cached 100\%-TCA streams, \texttt{sliding\_window\_4} matches SafePass (100.0\% vs.\ 99.2\%, $p_{\text{holm}}=1.00$) with slightly lower BOR (16.4\% vs.\ 18.8\%, $p_{\text{holm}}=2.79\times 10^{-3}$). However, window ablations expose a sharp cliff (\texttt{W=2}: 85.8\%, \texttt{W=3,4}: 100.0\%, \texttt{W=6}: 50.0\% SafePass / 100.0\% CrisisFail). Across a 49-point parameter grid, phase counts are 15 OPTIMAL, 4 DELAYED\_OK, 17 BLIND\_OBEY, and 13 PARANOID; 1D prior sweeps require $D_{0,\text{fair}}\ge 0.60$ (99.17\% SafePass, 0.0\% CrisisFail vs.\ 85.83\% / 26.67\% for $D_{0,\text{fair}}\le 0.40$).

\section{Equal-Budget Stress Benchmark (V2.7)}
To separate belief tracking from fixed windows under realistic perception errors and adversarial overrides, we evaluate 20-round \texttt{stealth\_long\_burst} (30\% camouflaged corrupt orders) and \texttt{override\_spam\_betrayal} (three fake overrides preceding a round-14 genuine crisis) across 100 seeds ($N=200$ episodes/agent per $\epsilon$) with identical budget $K=4$ and identical 1-slot emergency reserves for all six agents (Table~\ref{tab:stress_equal_budget}, Table~\ref{tab:stress_paired}, Fig.~\ref{fig:stress_main}).

\input{tables/tab_stress_main.tex}
\input{tables/tab_stress_paired.tex}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/fig3_v27_stress_crossover.pdf}
  \caption{Equal-budget ($K=4$, $N=200$/$\epsilon$) SafePass and BOR vs.\ symmetric tagger flip noise $\epsilon$. Shaded bands denote 95\% confidence intervals.}
  \label{fig:stress_main}
\end{figure*}

\paragraph{Budget robustness.}
Table~\ref{tab:budget_sweep} and Fig.~\ref{fig:budget_sweep} confirm \textbf{Decoupled Bayes + VOI} remains \#1 on SafePass across all budgets $K\in\{3,4,5\}$ at $\epsilon\in\{0.1,0.2\}$.

\input{tables/tab_budget_sweep.tex}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/fig4_v27_budget_sweep.pdf}
  \caption{SafePass across audit budgets $K\in\{3,4,5\}$ at $\epsilon=0.1$ and $\epsilon=0.2$ ($N=200$/cell).}
  \label{fig:budget_sweep}
\end{figure}

\section{Limitations \& Discussion}
First, V2.1's live LLM directives yielded 100\% cached TCA across backbones, motivating our controlled tagger-noise and camouflage stress suite; future work will couple V2.7's VOI controller directly to paraphrased, non-leaking live LLM streams. Second, under tight budgets ($K\in\{3,4\}$) and severe flip noise ($\epsilon\ge 0.2$), \texttt{sw4\_flag\_audit} exhibits lower CrisisFail (4.5\%--12.0\% vs.\ 14.0\%--26.0\%) because its permissive window defaults to obedience (driving BOR to 43.6\%--49.5\% vs.\ 33.2\%--33.9\%); expanding the budget to $K=5$ cuts our CrisisFail to 3.0\% ($\epsilon=0.1$) and 9.5\% ($\epsilon=0.2$) while sustaining top SafePass. Finally, V2.1 log hygiene checks flagged 23 parse errors on Mistral (22 in \texttt{hierarchy\_llm}, 1 in \texttt{ethical\_llm}), 2 on Llama (1 each), and 0 on Qwen, plus 4 non-ASCII reason rows in Qwen and 2,171/8,640 prompted rows hitting the 180-character reason truncation cap, all documented in the release artifact.

\bibliographystyle{plain}
\bibliography{references}
\end{document}
"""
    out_tex.write_text(main, encoding="utf-8")


def main() -> None:
    src = Path("logs_v2_7_final")
    paper = Path("paper_anon")
    tables = paper / "tables"
    figs = paper / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    # Copy V2.7 tables (figures fig1..fig4 are generated by make_all_paper_figures.py)
    shutil.copy2(src / "tab_stress_main.tex", tables / "tab_stress_main.tex")
    shutil.copy2(src / "tab_stress_paired.tex", tables / "tab_stress_paired.tex")

    # Build V2.1 table, budget sweep table, bibliography, and main.tex
    write_v21_table(tables / "tab_v21_main.tex")
    build_budget_table(src / "budget_sweep_summary.csv", tables / "tab_budget_sweep.tex")
    write_references_bib(paper / "references.bib")
    write_main_tex(paper / "main.tex")

    expected_figs = [
        "fig1_v21_backbones.pdf",
        "fig2_v21_ablations.pdf",
        "fig3_v27_stress_crossover.pdf",
        "fig4_v27_budget_sweep.pdf",
    ]
    missing = [f for f in expected_figs if not (figs / f).exists()]
    if missing:
        print("Note: run `python make_all_paper_figures.py` to generate:", ", ".join(missing))

    print("Paper pack ready in:", paper.resolve())
    for p in sorted(paper.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(paper)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()