#!/usr/bin/env python3
"""Table 1: within-locus association between predicted efficiency and bystander purity,
as the candidate set is restricted to progressively more efficient designs.

Rule (stated explicitly so the table is reproducible):
  * For each locus, take the enumerated designs whose predicted efficiency is at or above
    the floor.  "none" applies no floor.
  * Spearman rank correlation is computed between predicted efficiency and predicted purity
    over those designs, with average ranks for ties.
  * The correlation is defined only where the locus retains at least three qualifying designs
    AND both quantities vary across them.  Loci failing either condition are counted in
    "retaining" but excluded from the correlation columns.
  * "Median designs retained" is the median over the loci that retain at least one design.

Usage:  python experiments/correlation_table.py [candidates_strandfix.json]
Reads only the candidate dump; stdlib only, no third-party dependency.
"""
import json
import statistics as st
import sys

FLOORS = [None, 0.05, 0.20, 0.50]


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = (i + j) / 2 + 1
        for k in range(i, j + 1):
            out[order[k]] = average
        i = j + 1
    return out


def spearman(x, y):
    """Spearman rho with average ranks; None when either variable is constant."""
    rx, ry = _ranks(x), _ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    if sx == 0 or sy == 0:
        return None
    return cov / (sx * sy)


def row(loci, floor):
    retained, rhos = [], []
    for record in loci.values():
        designs = [c for c in record["candidates"]
                   if floor is None or c["efficiency"] >= floor]
        if not designs:
            continue
        retained.append(len(designs))
        if len(designs) >= 3:
            r = spearman([c["efficiency"] for c in designs],
                         [c["purity"] for c in designs])
            if r is not None:
                rhos.append(r)
    return retained, rhos


def main(path):
    loci = json.load(open(path, encoding="utf-8"))["loci"]
    print(f"{len(loci)} loci, "
          f"{sum(len(r['candidates']) for r in loci.values())} enumerated designs\n")
    header = f"{'Min eff':>8} {'Retaining':>10} {'Median kept':>12} {'rho defined':>12} {'Median rho':>11} {'rho < 0':>14}"
    print(header)
    print("-" * len(header))
    for floor in FLOORS:
        retained, rhos = row(loci, floor)
        label = "none" if floor is None else f"{floor:.2f}"
        if rhos:
            negative = sum(1 for r in rhos if r < 0)
            print(f"{label:>8} {len(retained):>10} {st.median(retained):>12.0f} "
                  f"{len(rhos):>12} {st.median(rhos):>+11.2f} "
                  f"{negative:>5}/{len(rhos):<3} ({100 * negative / len(rhos):.0f}%)")
        else:
            kept = f"{st.median(retained):.0f}" if retained else "--"
            print(f"{label:>8} {len(retained):>10} {kept:>12} {0:>12} {'--':>11} {'--':>14}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "candidates_strandfix.json")
