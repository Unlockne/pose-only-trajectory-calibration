#!/usr/bin/env python3
"""Figure 5 (Results): Qualitative trajectory comparison across representative cases.

Reads strictly from results/diagnostic_results.json and real LCVN frames.
Outputs: figures/fig5_qualitative.{pdf,png}.
"""
import json
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#475569", "axes.linewidth": 0.7,
    "xtick.color": "#334155", "ytick.color": "#334155",
    "text.color": "#0F172A",
})

DARK_NAVY = "#0F2942"
TEAL = "#0E7C7B"
AMBER = "#C27803"
GREY = "#64748B"

ROOT = Path(__file__).resolve().parents[1]
G2_PATH = ROOT / "results" / "diagnostic_results.json"
IMG_DIR = ROOT / "results" / "qualitative_frames"

CASE_TITLES = {
    "large_scale_mismatch": "Case A — Large shift (TartanDrive*, held-out)",
    "small_scale_mismatch": "Case B — Small shift (RECON, near source)",
    "residual_failure": "Case C — Residual failure (SCAND, anchor beats RAF)",
}


def build_figure() -> plt.Figure:
    g2 = json.loads(G2_PATH.read_text(encoding="utf-8-sig"))
    cases = g2["item2_qualitative"]

    fs = 7.2
    fig, axes = plt.subplots(
        3, 2, figsize=(6.35, 4.75), dpi=300,
        gridspec_kw={"width_ratios": [0.92, 1.38], "wspace": 0.22, "hspace": 0.42},
    )

    styles = [
        ("gt", "Ground truth", "#0F172A", "-", 2.0, "o"),
        ("none", "none (0%)", GREY, ":", 1.35, None),
        ("metadata", "metadata (25%)", AMBER, "-.", 1.35, None),
        ("raf", "RAF (5%)", TEAL, "-", 1.7, "s"),
        ("anchor_only", "Anchor-only ($\\mu_r+0$)", DARK_NAVY, "--", 1.7, "*"),
    ]

    for row_i, c in enumerate(cases):
        ax_img = axes[row_i, 0]
        ax_map = axes[row_i, 1]

        img_p = IMG_DIR / f"{c['case_type']}_{c['robot']}_{c['episode_id']}.jpg"
        if img_p.is_file():
            ax_img.imshow(mpimg.imread(img_p))
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for sp in ax_img.spines.values():
            sp.set_edgecolor("#94A3B8")
            sp.set_linewidth(0.7)
        ax_img.set_title(CASE_TITLES[c["case_type"]], fontsize=fs - 0.15, fontweight="bold", loc="left", pad=3)
        wrapped = textwrap.fill(f"\"{c['instruction']}\"", width=50)
        if len(wrapped.splitlines()) > 2:
            wrapped = "\n".join(wrapped.splitlines()[:2]) + "..."
        ax_img.set_xlabel(wrapped, fontsize=fs - 1.45, color="#1E293B", labelpad=2.5)

        polys = c["polylines_xy_m"]
        all_lat, all_fwd = [], []
        for key, lab, col, ls, lw, mk in styles:
            pts = np.asarray(polys[key], dtype=np.float64)
            fwd = pts[:, 0]
            lat = -pts[:, 1]
            all_lat.extend(lat.tolist())
            all_fwd.extend(fwd.tolist())
            ax_map.plot(lat, fwd, color=col, ls=ls, lw=lw, label=lab if row_i == 0 else None,
                        zorder=5 if key in ("gt", "anchor_only") else 4)
            if mk is not None:
                ms = 38 if mk == "*" else (20 if mk == "o" else 18)
                ax_map.scatter([lat[-1]], [fwd[-1]], color=col, marker=mk, s=ms,
                               edgecolor="white", lw=0.45, zorder=6)

        ax_map.scatter([0], [0], color="#1E293B", marker="^", s=30, zorder=7)
        ax_map.axhline(0, color="#E2E8F0", lw=0.6, zorder=0)
        ax_map.axvline(0, color="#E2E8F0", lw=0.6, zorder=0)

        pad_f = max(0.7, 0.14 * (max(all_fwd) - min(all_fwd)))
        pad_l = max(0.9, 0.18 * (max(all_lat) - min(all_lat)))
        span = max((max(all_fwd) - min(all_fwd)) + 2 * pad_f, (max(all_lat) - min(all_lat)) + 2 * pad_l)
        mid_l = 0.5 * (max(all_lat) + min(all_lat))
        ax_map.set_xlim(mid_l - 0.56 * span, mid_l + 0.56 * span)
        ax_map.set_ylim(min(all_fwd) - 0.4 * pad_f, max(all_fwd) + 1.05 * pad_f)
        ax_map.set_aspect("equal", adjustable="datalim")
        ax_map.spines["top"].set_visible(False)
        ax_map.spines["right"].set_visible(False)
        ax_map.tick_params(labelsize=fs - 0.85)
        ax_map.set_ylabel("Fwd (m)", fontsize=fs - 0.75)
        if row_i == 2:
            ax_map.set_xlabel("Lateral (m; left $\\leftarrow$ 0 $\\rightarrow$ right)", fontsize=fs - 0.75)
        ax_map.grid(True, ls=":", lw=0.5, color="#CBD5E1", zorder=0)

        Ls = c["L_pred_s0_m"]
        Es = c["elog_3seed_mean"]
        txt = (
            f"GT: {c['L_gt_m']:.1f} m\n"
            f"none: {Ls['none']:.1f} m ($E={Es['none']:.2f}$)\n"
            f"meta: {Ls['metadata']:.1f} m ($E={Es['metadata']:.2f}$)\n"
            f"RAF: {Ls['raf']:.1f} m ($E={Es['raf']:.2f}$)\n"
            f"anc: {Ls['anchor_only']:.1f} m ($E={Es['anchor_only']:.2f}$)"
        )
        ax_map.text(
            0.98, 0.96, txt, transform=ax_map.transAxes,
            ha="right", va="top", fontsize=fs - 1.75, color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", alpha=0.92, lw=0.5),
            zorder=8,
        )

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               fontsize=fs - 0.7, bbox_to_anchor=(0.52, 0.995), columnspacing=0.85, handlelength=1.7)
    return fig


def main() -> None:
    out = Path(__file__).resolve().parent
    fig = build_figure()
    for ext in ("pdf", "png"):
        p = out / f"fig5_qualitative.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.04)
        print(f"[ok] wrote {p.name}")
    plt.close(fig)


if __name__ == "__main__":
    main()
