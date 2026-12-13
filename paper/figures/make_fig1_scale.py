#!/usr/bin/env python3
"""Figure 1 (Overview / Introduction): Metric extent mismatch and aggregate Macro-5 summary.

Panel (a) shows physical trajectory lengths across the five platforms; Panel (b) shows
aggregate Macro-5 E_log across zero-data, post-hoc shift, matched metadata@5%, RAF, and
Anchor-only. Reads from results/primary_results.json and results/diagnostic_results.json.
Outputs: figures/fig1_scale_teaser.{pdf,png}.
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

NAVY = "#1B4965"
DARK_NAVY = "#0F2942"
TEAL = "#0E7C7B"
AMBER = "#C27803"
CORAL = "#C05621"
GREY = "#94A3B8"

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ["stanford", "sacson", "recon", "scand", "tartandrive"]
SHORT = ["GoStanford", "SACSoN", "RECON", "SCAND", "TartanDrive*"]


def build_figure() -> plt.Figure:
    fv = json.loads((ROOT / "results" / "primary_results.json").read_text(encoding="utf-8-sig"))
    g2 = json.loads((ROOT / "results" / "diagnostic_results.json").read_text(encoding="utf-8-sig"))
    ds = fv["dataset_stats"]
    cf = fv["counterfactual_elog"]
    m5_cf = g2["item6_metadata_5pct_cf"]["metadata_cf_5pct_elog"]["macro5"]

    fs = 7.7
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.45, 2.48), dpi=300,
        gridspec_kw={"width_ratios": [1.06, 1.12], "wspace": 0.56},
    )
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=fs - 0.55)

    # --- Panel (a): True-to-scale physical trajectory rulers ------------------
    y = np.arange(len(ROBOTS))
    for yi, r in enumerate(ROBOTS):
        L = ds[r]["median_length_m"]
        T = int(round(ds[r]["median_steps"]))
        step = ds[r]["median_step_m"]
        col = TEAL if r == "tartandrive" else NAVY
        ax1.plot([0, L], [yi, yi], color=col, lw=4.3, solid_capstyle="round", alpha=0.20, zorder=2)
        ax1.plot([0, L], [yi, yi], color=col, lw=1.45, solid_capstyle="round", zorder=3)
        xs = np.linspace(0, L, T + 1)
        ax1.scatter(xs[1:-1], np.full(T - 1, yi), s=6.5, color=col, marker="|", linewidths=0.72, zorder=4)
        ax1.scatter([L], [yi], s=25, color=col, edgecolor="white", lw=0.6, zorder=5)
        ax1.text(L + 0.35, yi, f"{L:.1f} m ({T} st, {step:.2f} m)", va="center",
                 fontsize=fs - 1.65, color="#1E293B")

    ax1.set_yticks(y)
    ax1.set_yticklabels(SHORT, fontsize=fs - 0.35)
    ax1.set_xlim(-0.2, 16.0)
    ax1.set_ylim(-0.62, 4.55)
    ax1.set_xlabel("Median metric length (m) — ticks mark steps", fontsize=fs - 0.45)
    ax1.set_title("(a) Platform extent mismatch ($3.8\\times$ step span)", fontsize=fs + 0.05, loc="left", pad=7)
    ax1.grid(axis="x", ls=":", lw=0.5, color="#CBD5E1", zorder=0)
    ax1.text(0.0, -0.52, "*Held-out target platform (LCVN val_unseen)", fontsize=fs - 2.0,
             color="#475569", style="italic")

    # --- Panel (b): Aggregate Macro-5 E_log (zero per-target duplication) -----
    bars = [
        ("none (0% cal.)", cf["none"]["macro5"], GREY, None),
        ("Post-hoc shift (5%)", cf["posthoc"]["macro5"], CORAL, None),
        ("metadata@5% (matched)", m5_cf, AMBER, "////"),
        ("RAF (5%, factorized)", cf["rcmg"]["macro5"], TEAL, None),
        ("Anchor-only (5%, $\\mu_r+0$)", cf["anchor_only"]["macro5"], DARK_NAVY, None),
    ]
    yb = np.arange(len(bars))
    for i, (lab, val, col, hatch) in enumerate(bars):
        ax2.barh(i, val, height=0.58, color=col, hatch=hatch, edgecolor="white", lw=0.5, zorder=3)
        rel = 100.0 * (val - cf["none"]["macro5"]) / cf["none"]["macro5"]
        txt = f"{val:.3f}" if i == 0 else f"{val:.3f} ({rel:+.1f}%)"
        ax2.text(val + 0.02, i, txt, va="center", ha="left",
                 fontsize=fs - 1.35, fontweight="bold" if i >= 3 else "normal",
                 color=col if i >= 3 else "#334155")

    ax2.set_yticks(yb)
    ax2.set_yticklabels([b[0] for b in bars], fontsize=fs - 0.45)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.34)
    ax2.set_xlabel(r"Macro-5 symmetric error $E_{\log}$ (oct) $\downarrow$", fontsize=fs - 0.45)
    ax2.set_title("(b) Aggregate calibration performance (5 targets)", fontsize=fs + 0.05, loc="left", pad=7)
    ax2.grid(axis="x", ls=":", lw=0.5, color="#CBD5E1", zorder=0)

    return fig


def main() -> None:
    out = Path(__file__).resolve().parent
    fig = build_figure()
    for ext in ("pdf", "png"):
        p = out / f"fig1_scale_teaser.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.04)
        print(f"[ok] wrote {p.name}")
    plt.close(fig)


if __name__ == "__main__":
    main()
