#!/usr/bin/env python3
"""Figure 3 (Results): Analytical FRF asymmetry, signed length bias, and ranking inversion.

Reads strictly from results/primary_results.json plus the exact analytical
LCVN FRF excess-travel multiplier min(1, L_ref / L_pred) = min(1, 2^{-e}).
Outputs: figures/fig3_metrics.{pdf,png}.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#475569", "axes.linewidth": 0.75,
    "xtick.color": "#334155", "ytick.color": "#334155",
    "text.color": "#0F172A",
})

TEAL = "#0E7C7B"
AMBER = "#C27803"
GREY = "#64748B"
CORAL = "#C05621"
NAVY = "#1B4965"

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ["tartandrive", "scand", "stanford", "recon", "sacson"]
SHORT = ["TartanD.*", "SCAND", "GoStan.", "RECON", "SACSoN"]


def build_figure() -> plt.Figure:
    d = json.loads((ROOT / "results" / "primary_results.json").read_text(encoding="utf-8-sig"))
    sb = d["signed_bias"]
    el = d["elog"]["per_target"]
    sc = d["official_score"]["per_target"]

    fs = 7.5
    fig = plt.figure(figsize=(6.45, 3.15), dpi=300)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.16, 1.0], wspace=0.32)
    left = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[0.78, 1.22], hspace=0.14)

    ax_top = fig.add_subplot(left[0])
    ax_bot = fig.add_subplot(left[1], sharex=ax_top)
    ax2 = fig.add_subplot(outer[1])

    for ax in (ax_top, ax_bot, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=fs - 0.6)

    # --- Panel (a1): Analytical FRF excess-travel multiplier min(1, 2^{-e}) ---
    e_grid = np.linspace(-1.42, 1.12, 400)
    mult = np.minimum(1.0, 2.0 ** (-e_grid))
    ax_top.axvspan(0.0, 1.12, color="#FFF5F0", zorder=0)
    ax_top.axvspan(-1.42, 0.0, color="#F8FAFC", zorder=0)
    ax_top.axvline(0.0, color="#1E293B", lw=0.85, zorder=2)
    ax_top.axvline(1.0, color=CORAL, lw=0.75, ls="--", alpha=0.8, zorder=2)
    ax_top.plot(e_grid, mult, color=NAVY, lw=1.7, zorder=3)

    # Symmetric error markers: 0.5x (e=-1) vs 2.0x (e=+1)
    ax_top.scatter([-1.0, 1.0], [1.0, 0.5], color=[TEAL, CORAL], s=26, edgecolor="white", lw=0.5, zorder=5)
    ax_top.annotate(
        r"$0.5\times$ ($e=-1$): mult $=1.0$",
        xy=(-1.0, 1.0), xytext=(-1.36, 0.58),
        fontsize=fs - 1.65, color=TEAL, ha="left",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.75),
    )
    ax_top.annotate(
        r"$2.0\times$ ($e=+1$): mult $=0.5$" + "\n(+ straight cliff)",
        xy=(1.0, 0.5), xytext=(0.08, 0.25),
        fontsize=fs - 1.65, color=CORAL, ha="left",
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.75),
    )

    ax_top.set_ylim(0.15, 1.18)
    ax_top.set_yticks([0.5, 1.0])
    ax_top.set_ylabel("FRF mult.", fontsize=fs - 0.5)
    ax_top.set_title("(a) Analytical FRF asymmetry & empirical signed bias", fontsize=fs + 0.05, loc="left", pad=6)
    plt.setp(ax_top.get_xticklabels(), visible=False)
    ax_top.grid(axis="y", ls=":", lw=0.5, color="#CBD5E1", zorder=1)

    # --- Panel (a2): Mean signed bias aligned on identical e-axis -------------
    ax_bot.axvspan(0.0, 1.12, color="#FFF5F0", zorder=0)
    ax_bot.axvspan(-1.42, 0.0, color="#F8FAFC", zorder=0)
    ax_bot.axvline(0.0, color="#1E293B", lw=0.85, zorder=2)

    y = np.arange(len(ROBOTS))
    offsets = {"none": -0.24, "metadata": 0.0, "rcmg": 0.24}
    styles = {
        "none": (GREY, "o", "none"),
        "metadata": (AMBER, "^", "metadata"),
        "rcmg": (TEAL, "s", "RAF"),
    }
    for arm in ("none", "metadata", "rcmg"):
        col, mk, lab = styles[arm]
        dy = offsets[arm]
        vals = [sb[r][arm]["mean_bias"] for r in ROBOTS]
        for yi, v in zip(y, vals):
            ax_bot.plot([0, v], [yi + dy, yi + dy], color=col, lw=1.35, alpha=0.85, zorder=3)
        ax_bot.scatter(vals, y + dy, color=col, marker=mk, s=24, edgecolor="white", lw=0.45, label=lab, zorder=4)

    ax_bot.set_yticks(y)
    ax_bot.set_yticklabels(SHORT, fontsize=fs - 0.4)
    ax_bot.invert_yaxis()
    ax_bot.set_xlim(-1.42, 1.12)
    ax_bot.set_ylim(4.55, -0.55)
    ax_bot.set_xlabel(r"Log-length error / bias $e = \log_2(\hat L / L)$ (oct)", fontsize=fs - 0.45)
    ax_bot.legend(fontsize=fs - 1.35, frameon=False, loc="lower right", ncol=3,
                  bbox_to_anchor=(1.01, 1.00), columnspacing=0.8, handletextpad=0.25, borderaxespad=0.1)
    ax_bot.grid(axis="x", ls=":", lw=0.5, color="#CBD5E1", zorder=1)

    # --- Panel (b): De-cluttered E_log vs Official Score scatter --------------
    label_pos = {
        "tartandrive": (0.48, 49.8, "left"),
        "scand": (0.71, 43.3, "center"),
        "stanford": (0.61, 29.8, "left"),
        "recon": (0.58, 21.3, "center"),
        "sacson": (0.76, 35.8, "center"),
    }
    for r, sh in zip(ROBOTS, SHORT):
        x_n, y_n = el[r]["none"]["mean"], sc[r]["none"]["mean"]
        x_r, y_r = el[r]["rcmg"]["mean"], sc[r]["rcmg"]["mean"]
        x_m, y_m = el[r]["metadata"]["mean"], sc[r]["metadata"]["mean"]

        is_sac = (r == "sacson")
        arr_col = CORAL if is_sac else TEAL
        arr_alpha = 0.95 if is_sac else 0.45
        arr_lw = 1.25 if is_sac else 0.85
        ax2.annotate(
            "", xy=(x_r, y_r), xytext=(x_n, y_n),
            arrowprops=dict(arrowstyle="-|>", color=arr_col, lw=arr_lw, alpha=arr_alpha, shrinkA=3, shrinkB=4),
            zorder=3 if is_sac else 2,
        )
        ax2.plot([x_r, x_m], [y_r, y_m], color="#94A3B8", lw=0.7, ls=":", zorder=2)

        ax2.scatter([x_n], [y_n], color=GREY, marker="o", s=24, edgecolor="white", lw=0.4, zorder=4)
        ax2.scatter([x_r], [y_r], color=TEAL, marker="s", s=28, edgecolor="white", lw=0.5, zorder=5)
        ax2.scatter([x_m], [y_m], color=AMBER, marker="^", s=30, edgecolor="white", lw=0.5, zorder=5)

        lx, ly, ha = label_pos[r]
        ax2.text(lx, ly, sh, fontsize=fs - 1.3, color=CORAL if is_sac else "#334155",
                 ha=ha, fontweight="bold" if is_sac else "normal")

    ax2.annotate(
        "SACSoN inversion:\nRAF cuts $E_{\\log}$ by $0.164$ oct\nbut Score drops ($32.7 \\to 29.1$)",
        xy=(el["sacson"]["none"]["mean"] - 0.04, sc["sacson"]["none"]["mean"] - 0.8),
        xytext=(1.12, 22.0),
        fontsize=fs - 1.6, color=CORAL, ha="center",
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.85, connectionstyle="arc3,rad=0.15"),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F0", ec=CORAL, lw=0.5),
        zorder=6,
    )

    ax2.set_xlim(1.38, 0.30)  # Right = lower (better) E_log
    ax2.set_ylim(9, 54.5)
    ax2.set_xlabel(r"Symmetric $E_{\log}$ (oct; right = better $\rightarrow$)", fontsize=fs - 0.45)
    ax2.set_ylabel(r"Official LCVN Score ($\uparrow$)", fontsize=fs - 0.45)
    ax2.set_title("(b) Ranking inversion ($E_{\\log}$ vs. Score)", fontsize=fs + 0.05, loc="left", pad=6)
    ax2.grid(True, ls=":", lw=0.5, color="#CBD5E1", zorder=0)
    ax2.text(0.33, 52.8, r"better on both $\nearrow$", fontsize=fs - 1.5, color=TEAL, ha="right", va="top", style="italic")

    return fig


def main() -> None:
    out = Path(__file__).resolve().parent
    fig = build_figure()
    for ext in ("pdf", "png"):
        p = out / f"fig3_metrics.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.04)
        print(f"[ok] wrote {p.name}")
    plt.close(fig)


if __name__ == "__main__":
    main()
