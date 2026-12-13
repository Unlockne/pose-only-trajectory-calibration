"""Emit the paper's tables from ``results.json`` - CSV for inspection, LaTeX for the paper."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def _fmt(x: float, d: int = 3) -> str:
    return f"{x:+.{d}f}".replace("-", "$-$")


def latex_row(name: str, macro: dict, pooled: dict) -> str:
    return (f"{name} & {_fmt(macro['estimate'])} & "
            f"[{_fmt(macro['ci_lo'])}, {_fmt(macro['ci_hi'])}] & "
            f"{_fmt(pooled['estimate'])} \\\\")


def run(args) -> dict:
    out = Path(args.out)
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    rows = []
    for name, r in results.items():
        a, b = name.split("_minus_")
        rows.append({"contrast": name, "first": a, "second": b,
                     "macro": r["macro"]["estimate"], "macro_lo": r["macro"]["ci_lo"],
                     "macro_hi": r["macro"]["ci_hi"],
                     "pooled": r["pooled"]["estimate"]})
    csv_path = out / "tables" / "contrasts.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["contrast", "first", "second", "macro", "macro_lo", "macro_hi", "pooled"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tex_path = out / "tables" / "contrasts.tex"
    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Contrast ($E_{\log}$, positive favours the first variant) & Macro-5 & 95\% CI & Pooled \\",
             r"\midrule"]
    for r in rows:
        lines.append(latex_row(f"{r['first']} $-$ {r['second']}", results[r["contrast"]]["macro"],
                               results[r["contrast"]]["pooled"]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"stage": "tables", "csv": str(csv_path), "tex": str(tex_path), "n": len(rows)}
