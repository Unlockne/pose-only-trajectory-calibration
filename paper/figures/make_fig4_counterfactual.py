#!/usr/bin/env python3
"""Figure 4 (Results): Mechanism decomposition highlighting Anchor-only and residual penalty.

Reads strictly from results/primary_results.json.
Outputs: figures/fig4_counterfactual.{pdf,png}.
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
GREY = "#94A3B8"

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ["tartandrive", "scand", "stanford", "recon", "sacson"]
SHORT = ["TartanDrive*", "SCAND", "GoStanford", "RECON", "SACSoN", "Macro-5"]


def build_figure() -> plt.Figure:
    d = json.loads((ROOT / "results" / "primary_results.json").read_text(encoding="utf-8-sig"))
    cf = d["counterfactual_elog"]

    fs = 7.7
    fig, ax = plt.subplots(figsize=(6.0, 2.55), dpi=300)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=fs - 0.5)

    y = np.arange(len(SHORT))
    ax.axhspan(4.55, 5.45, color="#EEF5FA", zorder=0)
    ax.axhline(4.55, color="#94A3B8", lw=0.8, ls="--", zorder=1)

    def get_vals(v: str) -> list[float]:
        return [cf[v]["per_target"][r]["mean"] for r in ROBOTS] + [cf[v]["macro5"]]

    v_none = get_vals("none")
    v_post = get_vals("posthoc")
    v_raf = get_vals("rcmg")
    v_anc = get_vals("anchor_only")
    v_manc = get_vals("meta_anchor_only")

    for yi in range(len(SHORT)):
        lo = min(v_none[yi], v_post[yi], v_raf[yi], v_anc[yi], v_manc[yi])
        hi = max(v_none[yi], v_post[yi], v_raf[yi], v_anc[yi], v_manc[yi])
        ax.plot([lo, hi], [yi, yi], color="#CBD5E1", lw=1.8, zorder=2)
        # Bold bar for the residual penalty (anchor-only -> RAF)
        ax.plot([v_anc[yi], v_raf[yi]], [yi, yi], color=DARK_NAVY, lw=3.2, alpha=0.65, zorder=3)
        # Callout for RECON double-counting
        if yi == 3:
            ax.annotate(
                "double-counts scale\n(worse than none)",
                xy=(v_post[yi], yi), xytext=(1.11, 3.05),
                fontsize=fs - 1.65, color=CORAL, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.8),
                bbox=dict(boxstyle="round,pad=0.18", fc="#FFF5F0", ec=CORAL, lw=0.45),
                zorder=7,
            )

    ax.scatter(v_none, y, color=GREY, marker="o", s=30, edgecolor="white", lw=0.45,
               label=r"none ($\mu_{\mathrm{glob}} + \hat\delta_{\mathrm{none}}$)", zorder=4)
    ax.scatter(v_post, y, color=CORAL, marker="D", s=32, edgecolor="white", lw=0.45,
               label=r"post-hoc shift ($\mu_r + \hat\delta_{\mathrm{none}}$)", zorder=5)
    ax.scatter(v_raf, y, color=TEAL, marker="s", s=36, edgecolor="white", lw=0.5,
               label=r"RAF ($\mu_r + \hat\delta_{\mathrm{RAF}}$)", zorder=5)
    ax.scatter(v_manc, y, color=AMBER, marker="^", s=30, edgecolor="white", lw=0.45, alpha=0.85,
               label=r"meta anchor-only ($\mu_{\mathrm{meta}} + 0$)", zorder=5)
    ax.scatter(v_anc, y, color=DARK_NAVY, marker="*", s=78, edgecolor="white", lw=0.5,
               label=r"Anchor-only ($\mu_r + 0$, lowest on 5/5)", zorder=6)

    # Direct numeric labels on Macro-5 row
    ax.text(v_anc[-1] - 0.01, 5.38, f"{v_anc[-1]:.3f}", fontsize=fs - 1.2, color=DARK_NAVY, ha="center", fontweight="bold")
    ax.text(v_raf[-1] + 0.005, 4.72, f"{v_raf[-1]:.3f}", fontsize=fs - 1.25, color=TEAL, ha="center", fontweight="bold")
    ax.text(v_post[-1] + 0.015, 5.38, f"{v_post[-1]:.3f}", fontsize=fs - 1.25, color=CORAL, ha="center", fontweight="bold")
    ax.text(v_none[-1], 4.72, f"{v_none[-1]:.3f}", fontsize=fs - 1.25, color="#475569", ha="center")

    # Callout on Macro-5 residual penalty (+0.081 oct)
    ax.annotate(
        r"Residual adds $+0.081$ oct",
        xy=((v_anc[-1] + v_raf[-1]) / 2.0, 4.92), xytext=(0.31, 4.78),
        fontsize=fs - 1.5, fontweight="bold", color=DARK_NAVY, ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=DARK_NAVY, lw=0.85, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=DARK_NAVY, lw=0.55),
        zorder=7,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(SHORT, fontsize=fs - 0.25)
    ax.invert_yaxis()
    ax.set_xlim(0.14, 1.38)
    ax.set_ylim(5.62, -0.55)
    ax.set_xlabel(r"Symmetric log-length error $E_{\log}$ (octaves; lower is better $\leftarrow$)", fontsize=fs - 0.35)
    ax.legend(fontsize=fs - 1.45, frameon=False, loc="lower center", ncol=3,
              bbox_to_anchor=(0.48, 1.01), columnspacing=0.85, handletextpad=0.3)
    ax.grid(axis="x", ls=":", lw=0.5, color="#CBD5E1", zorder=0)
    return fig


def main() -> None:
    out = Path(__file__).resolve().parent
    fig = build_figure()
    for ext in ("pdf", "png"):
        p = out / f"fig4_counterfactual.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.04)
        print(f"[ok] wrote {p.name}")
    plt.close(fig)


if __name__ == "__main__":
    main()
