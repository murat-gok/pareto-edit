"""
experiments/cd_analysis.py
==========================
Friedman omnibus, Nemenyi post-hoc, critical-difference diagrams and the optimizer
summary table -- all from one input, benchmark_raw.csv.

Why this exists. benchmark.py writes benchmark_raw.csv and runs Wilcoxon, but the
Friedman/Nemenyi analysis and the critical-difference figure were produced outside the
repository. Supplementary S3.3 therefore described a four-method ranking (NSGA-II first,
mean ranks 1.34-1.62) while Figure S1 showed a seven-method one in which the Pareto filter
ranks first. Both were internally correct; they came from different runs, and nothing tied
them together. This script makes Table S2, Figure S1 and the narrative numbers come from the
same file, so they cannot drift apart again.

    python experiments/cd_analysis.py --raw out/benchmark_raw.csv --outdir out

Writes:
    FigureS1.png                      all panels in one figure, at the journal's column
                                      width -- this is the file to submit
    fig_cd_<regime>_<metric>.png      the same diagrams one per file, for slides
    cd_ranks.csv                      mean ranks, CD, and significance groupings
    table_s2.tex / table_s2.md        the optimizer summary table
    cd_analysis.md                    paste-ready sentences with the actual numbers
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

# Nemenyi critical values: q_alpha = studentized range / sqrt(2), alpha = 0.05.
# CD = q_alpha * sqrt(k(k+1) / (6N)).
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
       8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268}

HIGHER_IS_BETTER = {"hv": True, "igd": False, "front_recovery": True,
                    "n_evals": False, "spacing": False}


def mean_ranks(df: pd.DataFrame, metric: str):
    """Rank methods within each (problem, seed) block; rank 1 = best."""
    asc = not HIGHER_IS_BETTER.get(metric, True)     # rank ascending when lower is better
    blocks = df.pivot_table(index=["problem", "seed"], columns="method",
                            values=metric, aggfunc="mean")
    blocks = blocks.dropna()
    if blocks.empty:
        return None, None, 0
    ranks = blocks.rank(axis=1, ascending=asc)
    return ranks.mean().sort_values(), blocks, len(blocks)


def friedman(blocks: pd.DataFrame, metric: str):
    from scipy.stats import friedmanchisquare
    asc = not HIGHER_IS_BETTER.get(metric, True)
    cols = [blocks[c].values for c in blocks.columns]
    if asc:
        cols = [-c for c in cols]
    try:
        stat, p = friedmanchisquare(*cols)
        return float(stat), float(p)
    except Exception:
        return None, None


def critical_difference(k: int, n: int) -> float:
    if k not in Q05:
        raise SystemExit(f"no tabulated Nemenyi q for k={k}")
    return Q05[k] * np.sqrt(k * (k + 1) / (6.0 * n))


def groups_within_cd(ranks: pd.Series, cd: float):
    """Maximal sets of consecutive methods whose mean ranks span less than CD."""
    names = list(ranks.index)
    vals = list(ranks.values)
    out = []
    for i in range(len(names)):
        j = i
        while j + 1 < len(names) and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i:
            out.append((i, j))
    # drop any group contained in another
    return [g for g in out if not any(g != o and o[0] <= g[0] and g[1] <= o[1] for o in out)]


def _draw_cd_on_ax(ax, ranks, cd, title, fs=10):
    """Draw one Demsar-style critical-difference diagram onto an existing axes.

    Labels are placed inside the axes limits so a saved canvas does not expand to
    accommodate overflowing text, and so panels in a composite stay the same size.
    """
    k = len(ranks)
    lo, hi = 1, k
    pad = 3.4                       # rank units reserved for labels on each side
    half = (k + 1) // 2
    step = 0.9                      # vertical spacing between label rows, in rank units

    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(-(0.75 + (half - 1) * step + 0.45), 1.9)
    ax.axis("off")
    ax.set_title(title, fontsize=fs + 3, fontweight="bold", pad=8)
    ax.text((lo + hi) / 2, 1.55, "mean rank (1 = best)", ha="center", fontsize=fs)

    # rank axis
    ax.plot([lo, hi], [0, 0], "k-", lw=1.6)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [0, 0.16], "k-", lw=1.3)
        ax.text(t, 0.30, str(t), ha="center", fontsize=fs)

    # critical-difference bar
    ax.plot([lo, lo + cd], [1.05, 1.05], "k-", lw=2.4)
    ax.plot([lo, lo], [0.98, 1.12], "k-", lw=1.4)
    ax.plot([lo + cd, lo + cd], [0.98, 1.12], "k-", lw=1.4)
    ax.text(lo, 1.22, f"CD = {cd:.2f}", ha="left", fontsize=fs)

    names, vals = list(ranks.index), list(ranks.values)
    for i, (nm, v) in enumerate(zip(names, vals)):
        left = i < half
        row = i if left else (k - 1 - i)
        y = -(0.75 + row * step)
        # the connector stops short of the label; the text then runs outward from it
        xend = (lo - 0.35) if left else (hi + 0.35)
        ax.plot([v, v], [0, y], "k-", lw=1.1)
        ax.plot([v, xend], [y, y], "k-", lw=1.1)
        ax.text(xend + (-0.15 if left else 0.15), y, f"{nm} ({v:.2f})",
                ha="right" if left else "left", va="center", fontsize=fs)

    # grey bars joining methods that are not separable
    for gi, (a, b) in enumerate(groups_within_cd(ranks, cd)):
        y = -0.22 - gi * 0.20
        ax.plot([vals[a] - 0.08, vals[b] + 0.08], [y, y],
                color="0.42", lw=5, solid_capstyle="butt")


def draw_cd(ranks, cd, n, title, path):
    """One diagram, one file."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    half = (len(ranks) + 1) // 2
    fig, ax = plt.subplots(figsize=(10, 2.0 + 0.42 * half))
    _draw_cd_on_ax(ax, ranks, cd, title, fs=10)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def draw_cd_composite(panels, path, width_mm=178, dpi=300):
    """All panels in one figure, laid out indicator (columns) x regime (rows).

    This is the file to submit as Figure S1: the supplement describes four panels, and four
    separate PNGs would have to be assembled by hand -- which is how the figure and the text
    drifted apart in the first place. Sized to the journal's double-column width so it needs
    no rescaling.

    panels: list of (regime, metric, title, ranks, cd)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pref = {"small": 0, "scaled": 1}
    regimes = sorted({p[0] for p in panels}, key=lambda r: (pref.get(r, 99), r))
    metrics = sorted({p[1] for p in panels}, key=lambda m: 0 if m == "hv" else 1)
    nrow, ncol = len(regimes), len(metrics)
    if nrow == 0 or ncol == 0:
        return None

    w_in = width_mm / 25.4
    h_in = w_in * 0.40 * nrow
    fig, axes = plt.subplots(nrow, ncol, figsize=(w_in, h_in), squeeze=False)
    placed = 0
    for r, regime in enumerate(regimes):
        for c, metric in enumerate(metrics):
            ax = axes[r][c]
            hit = [p for p in panels if p[0] == regime and p[1] == metric]
            if not hit:
                ax.axis("off")
                continue
            _, _, title, ranks, cd = hit[0]
            _draw_cd_on_ax(ax, ranks, cd, title, fs=6)
            ax.text(-0.02, 1.02, "ABCDEFGH"[r * ncol + c], transform=ax.transAxes,
                    fontsize=9, fontweight="bold", va="bottom", ha="left")
            placed += 1

    fig.tight_layout(pad=0.6)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return placed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="out/benchmark_raw.csv")
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--metrics", default="hv,igd")
    ap.add_argument("--width-mm", type=float, default=178.0,
                    help="composite figure width in mm (NAR GAB double column = 178)")
    a = ap.parse_args()

    if not os.path.exists(a.raw):
        raise SystemExit(f"{a.raw} not found. Run experiments/benchmark.py first.")
    df = pd.read_csv(a.raw)
    os.makedirs(a.outdir, exist_ok=True)
    metrics = [m.strip() for m in a.metrics.split(",")]

    rank_rows, md, panels = [], [], []
    md.append("# Friedman / Nemenyi analysis\n")
    md.append(f"Source: `{os.path.basename(a.raw)}` "
              f"({len(df)} runs, {df['method'].nunique()} methods, "
              f"{df['regime'].nunique()} regimes)\n")
    md.append("\nEvery number below, and both figures, come from this one file.\n")

    _pref = {"small": 0, "scaled": 1}
    for regime in sorted(df["regime"].unique(), key=lambda r: (_pref.get(r, 99), r)):
        sub = df[df["regime"] == regime]
        for metric in metrics:
            if metric not in sub.columns:
                continue
            ranks, blocks, n = mean_ranks(sub, metric)
            if ranks is None:
                continue
            k = len(ranks)
            cd = critical_difference(k, n)
            chi, p = friedman(blocks, metric)
            label = {"hv": "Hypervolume", "igd": "IGD"}.get(metric, metric)
            title = f"{label} ({regime} regime)"
            fig_path = os.path.join(a.outdir, f"fig_cd_{regime}_{metric}.png")
            draw_cd(ranks, cd, n, title, fig_path)

            panels.append((regime, metric, title, ranks, cd))

            grps = groups_within_cd(ranks, cd)
            names = list(ranks.index)
            top = names[0]
            tied = [names[i] for g in grps if g[0] == 0 for i in range(g[0], g[1] + 1)]

            md.append(f"\n## {label}, {regime} regime\n")
            md.append(f"- blocks (problem x seed): **{n}**, methods: **{k}**, "
                      f"CD = **{cd:.2f}**")
            if chi is not None:
                md.append(f"- Friedman chi2 = {chi:.1f}, p = {p:.3g}")
            md.append(f"- mean ranks: " +
                      ", ".join(f"{m} {v:.2f}" for m, v in ranks.items()))
            if tied:
                md.append(f"- **{', '.join(tied)}** share the top ranks and are not "
                          f"separable at alpha = 0.05")
            else:
                md.append(f"- **{top}** ranks first and separates from all others")
            md.append(f"- figure: `{os.path.basename(fig_path)}`")

            for m, v in ranks.items():
                rank_rows.append({"regime": regime, "metric": metric, "method": m,
                                  "mean_rank": round(float(v), 3), "cd": round(cd, 3),
                                  "n_blocks": n, "k_methods": k})

    comp_path = os.path.join(a.outdir, "FigureS1.png")
    n_panels = draw_cd_composite(panels, comp_path, width_mm=a.width_mm)
    if n_panels:
        md.append(f"\n## Figure S1 (submit this one)\n")
        md.append(f"- `{os.path.basename(comp_path)}`: {n_panels} panels, "
                  f"{a.width_mm} mm wide at 300 dpi, laid out indicator x regime")
        md.append("- the per-panel PNGs above are the same diagrams, one per file, for slides")

    pd.DataFrame(rank_rows).to_csv(os.path.join(a.outdir, "cd_ranks.csv"), index=False)

    # ---- Table S2 from the same file
    agg = {"hv": "mean", "igd": "mean", "n_evals": "mean"}
    if "front_recovery" in df.columns:
        agg["front_recovery"] = "mean"
    t = df.groupby(["regime", "method"]).agg(agg).reset_index()
    t = t.sort_values(["regime", "hv"], ascending=[True, False])

    lines = ["\\begin{tabular}{llrrrr}", "\\toprule",
             "Regime & Method & HV $\\uparrow$ & IGD $\\downarrow$ & "
             "Recovery $\\uparrow$ & Unique evals $\\downarrow$ \\\\", "\\midrule"]
    mdt = ["\n## Table S2 (same source file)\n",
           "| Regime | Method | HV | IGD | Recovery | Unique evals |",
           "| --- | --- | --- | --- | --- | --- |"]
    for _, r in t.iterrows():
        rec = (f"{100 * r['front_recovery']:.1f}\\%"
               if "front_recovery" in t.columns and pd.notna(r.get("front_recovery"))
               and r["regime"] == "small" else "n/a")
        recmd = rec.replace("\\%", "%")
        lines.append(f"{r['regime'].capitalize()} & {r['method']} & {r['hv']:.4f} & "
                     f"{r['igd']:.4f} & {rec} & {r['n_evals']:.0f} \\\\")
        mdt.append(f"| {r['regime']} | {r['method']} | {r['hv']:.4f} | {r['igd']:.4f} "
                   f"| {recmd} | {r['n_evals']:.0f} |")
    lines += ["\\bottomrule", "\\end{tabular}"]

    open(os.path.join(a.outdir, "table_s2.tex"), "w").write("\n".join(lines))
    open(os.path.join(a.outdir, "table_s2.md"), "w").write("\n".join(mdt))
    md += mdt

    md.append("\n## Before you paste these in\n")
    md.append("Supplementary S3.3, Table S2, the Figure S1 caption and its alt text must all "
              "quote this run and no other. Give the method count and the block count alongside "
              "every rank, and if the claim is a cost comparison, say at what the budget was "
              "matched rather than leaving it to be inferred from the evaluation column. The "
              "earlier contradiction -- a four-method narrative beside a seven-method figure, "
              "disagreeing about which method ranked first -- came from exactly that gap.")

    out_md = os.path.join(a.outdir, "cd_analysis.md")
    open(out_md, "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))
    print(f"\n[wrote cd_ranks.csv, table_s2.tex, table_s2.md, cd_analysis.md and the "
          f"figures in {a.outdir}]", file=sys.stderr)


if __name__ == "__main__":
    main()
