#!/usr/bin/env python3
"""Figure 6 (Results): Support-budget sensitivity and task-composition stability.

Reads strictly from results/diagnostic_results.json.
Panel (a): Macro-5 E_log vs. support-pool percentage (1%-100%, 200 draws, 5-95% bands).
Panel (b): Anchor shift |Delta mu| and Macro-5 E_log under maneuver & horizon composition shifts,
           contrasting pose-length anchor (mu_r) vs. step-rate metadata anchor (mu_meta).
Outputs: figures/fig6_support_stability.{pdf,png}.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#475569", "axes.linewidth": 0.75,
    "xtick.color": "#334155", "ytick.color": "#334155",
    "text.color": "#0F172A",
})

DARK_NAVY = "#0F2942"
TEAL = "#0E7C7B"
AMBER = "#C27803"
CORAL = "#C05621"
GREY = "#64748B"

ROOT = Path(__file__).resolve().parents[1]
G2_PATH = ROOT / "results" / "diagnostic_results.json"


def build_figure() -> plt.Figure:
    g2 = json.loads(G2_PATH.read_text(encoding="utf-8-sig"))
    ss = g2["item4_support_sensitivity"]["per_fraction"]
    ts = g2["item5_task_stability"]["macro5_summary"]

    fs = 7.6
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.45, 2.65), dpi=300,
        gridspec_kw={"width_ratios": [1.08, 1.05], "wspace": 0.34},
    )
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=fs - 0.6)

    # --- Panel (a): Support-budget sensitivity curve (1%..100% of pool) -------
    fkeys = ["1pct_pool", "2pct_pool", "5pct_pool", "10pct_pool", "20pct_pool", "25pct_pool", "50pct_pool", "100pct_pool"]
    xs = np.array([ss[k]["pool_fraction"] * 100.0 for k in fkeys])

    series = [
        ("metadata", "metadata ($\\mu_{\\mathrm{meta}} + \\hat\\delta$)", AMBER, "^", "-."),
        ("raf", "RAF ($\\mu_r + \\hat\\delta_{\\mathrm{RAF}}$)", TEAL, "s", "-"),
        ("anchor_only", "Anchor-only ($\\mu_r + 0$)", DARK_NAVY, "*", "-"),
    ]
    for key, lab, col, mk, ls in series:
        means = np.array([ss[k]["macro5"][key]["mean"] for k in fkeys])
        p5 = np.array([ss[k]["macro5"][key]["p5"] for k in fkeys])
        p95 = np.array([ss[k]["macro5"][key]["p95"] for k in fkeys])
        ax1.fill_between(xs, p5, p95, color=col, alpha=0.14, zorder=2)
        ax1.plot(xs, means, color=col, ls=ls, lw=1.6, marker=mk,
                 markersize=6.2 if mk == "*" else 4.2, markeredgecolor="white", markeredgewidth=0.4,
                 label=lab, zorder=4)

    # Vertical reference line at 20% of pool (= 5% of target candidates, RAF operating point)
    ax1.axvline(20.0, color="#475569", lw=0.85, ls="--", zorder=3)
    ax1.text(21.8, 0.728, "RAF operating point\n(20% pool = 5% cand.)",
             fontsize=fs - 1.65, color="#334155", va="top")

    ax1.set_xscale("log")
    ax1.set_xticks([1, 2, 5, 10, 20, 50, 100])
    ax1.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax1.set_xticklabels(["1%", "2%", "5%", "10%", "20%", "50%", "100%"])
    ax1.set_ylim(0.51, 0.76)
    ax1.set_xlabel("Fraction of target support pool (log scale; 200 draws)", fontsize=fs - 0.45)
    ax1.set_ylabel(r"Macro-5 $E_{\log}$ (oct) $\downarrow$", fontsize=fs - 0.4)
    ax1.set_title("(a) Support-budget sensitivity (5–95% bands)", fontsize=fs + 0.05, loc="left", pad=8)
    ax1.legend(fontsize=fs - 1.45, frameon=False, loc="center right",
               bbox_to_anchor=(1.00, 0.36), handlelength=1.6, borderaxespad=0.2)
    ax1.grid(True, ls=":", lw=0.5, color="#CBD5E1", zorder=0)

    # --- Panel (b): Task-composition stability (mu_pose vs mu_meta) -----------
    conds = [
        ("turning_only", "Turning\nonly"),
        ("sharp_turns_only", "Sharp\nturns"),
        ("straight_only", "Straight\nonly"),
        ("short_horizon_half", "Short $T$\nhalf"),
        ("long_horizon_half", "Long $T$\nhalf"),
    ]
    y = np.arange(len(conds))
    h = 0.34
    d_pose = [ts[k]["mean_abs_delta_mu_pose"] for k, _ in conds]
    d_meta = [ts[k]["mean_abs_delta_mu_meta"] for k, _ in conds]
    e_anc = [ts[k]["anchor_only_elog_macro5"] for k, _ in conds]
    e_manc = [ts[k]["meta_anchor_only_elog_macro5"] for k, _ in conds]

    ax2.barh(y - h / 2, d_pose, height=h, color=DARK_NAVY, label=r"Pose length $\mu_r$", zorder=3)
    ax2.barh(y + h / 2, d_meta, height=h, color=AMBER, hatch="////", edgecolor="white", lw=0.4,
             label=r"Step-rate $\mu_{\mathrm{meta}}$", zorder=3)

    for yi, (dp, dm, ea, em) in enumerate(zip(d_pose, d_meta, e_anc, e_manc)):
        ax2.text(dp + 0.012, yi - h / 2, f"{dp:.2f} (E={ea:.2f})", va="center", fontsize=fs - 1.7, color=DARK_NAVY)
        ax2.text(dm + 0.012, yi + h / 2, f"{dm:.2f} (E={em:.2f})", va="center", fontsize=fs - 1.7, color="#92400E")

    ax2.set_yticks(y)
    ax2.set_yticklabels([lab for _, lab in conds], fontsize=fs - 0.55)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.72)
    ax2.set_xlabel(r"Mean $|\Delta \mu|$ vs. full support (oct; Macro-5 $E_{\log}$ in parens)", fontsize=fs - 0.55)
    ax2.set_title("(b) Task- & horizon-composition sensitivity", fontsize=fs + 0.05, loc="left", pad=8)
    ax2.legend(fontsize=fs - 1.4, frameon=False, loc="upper right", borderaxespad=0.15)
    ax2.grid(axis="x", ls=":", lw=0.5, color="#CBD5E1", zorder=0)

    return fig


def main() -> None:
    out = Path(__file__).resolve().parent
    fig = build_figure()
    for ext in ("pdf", "png"):
        p = out / f"fig6_support_stability.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.04)
        print(f"[ok] wrote {p.name}")
    plt.close(fig)


if __name__ == "__main__":
    main()
