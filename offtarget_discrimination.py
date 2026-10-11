#!/usr/bin/env python3
r"""
Does the off-target objective actually do any work?

Post-processing only: reads the per-locus Pareto fronts you already have
(layer2_full_direct.json / layer2_full_aggot.json). No re-run, no oracle calls.

Core idea
---------
Adding an objective can only make domination harder, so the 2-objective front
F2 (efficiency, purity) is a SUBSET of the 3-objective front F3. Moreover F2 can
be recovered from F3 alone: a design in F3 is in F2 iff no other member of F3
dominates it on (efficiency, purity).

  Proof sketch of the second claim: if d in F3 were 2-dominated by some candidate,
  take a 2-maximal such dominator d''. Then d'' is in F2 (subset of F3) and
  2-dominates d. So checking against F3 members alone is sufficient.

Therefore  F3 \ F2  = designs that are on the front ONLY because of off-target.
If that set is near-empty, the third objective is inert and the problem is
effectively two-objective.

Usage
-----
    python3 offtarget_discrimination.py layer2_full_direct.json
    python3 offtarget_discrimination.py layer2_full_direct.json layer2_full_aggot.json

Writes a text report to stdout and offtarget_report.md next to the input.
"""

import json
import sys
import os
import statistics as stats
from itertools import combinations

# ---------------------------------------------------------------- schema sniffing
EFF_KEYS = ("efficiency", "eff", "on_target", "ontarget", "activity", "pred_efficiency")
PUR_KEYS = ("purity", "pur", "bystander_purity", "product_purity", "pred_purity")
OFF_KEYS = ("offtarget", "off_target", "off", "offtarget_risk", "off_target_risk",
            "cfd", "cfd_score", "specificity")
DESIGN_LIST_KEYS = ("front", "designs", "pareto", "pareto_front", "solutions",
                    "non_dominated", "members")


def _pick(d, candidates):
    """Find the first key in d matching one of candidates (case-insensitive)."""
    low = {k.lower(): k for k in d}
    for c in candidates:
        if c in low:
            return low[c]
    return None


def _as_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def extract_loci(obj):
    """
    Yield (locus_id, [ {eff, pur, off}, ... ]) from a variety of plausible layouts:
      {"locus1": [ {...}, ... ], ...}
      {"loci": {...}} / {"results": [...]}
      [ {"locus": "...", "front": [ {...} ]}, ... ]
    """
    # unwrap a single obvious container
    if isinstance(obj, dict):
        for wrap in ("loci", "results", "data", "layer2", "output"):
            if wrap in obj and isinstance(obj[wrap], (dict, list)):
                obj = obj[wrap]
                break

    items = []
    if isinstance(obj, dict):
        items = list(obj.items())
    elif isinstance(obj, list):
        for i, rec in enumerate(obj):
            if not isinstance(rec, dict):
                continue
            lid = rec.get("locus") or rec.get("id") or rec.get("variant") or f"locus_{i}"
            items.append((lid, rec))
    else:
        return

    for lid, val in items:
        designs = None
        if isinstance(val, list):
            designs = val
        elif isinstance(val, dict):
            k = _pick(val, DESIGN_LIST_KEYS)
            if k:
                designs = val[k]
        if not isinstance(designs, list) or not designs:
            continue

        parsed = []
        for d in designs:
            if not isinstance(d, dict):
                continue
            ke, kp, ko = _pick(d, EFF_KEYS), _pick(d, PUR_KEYS), _pick(d, OFF_KEYS)
            if not (ke and kp and ko):
                continue
            e, p, o = _as_float(d[ke]), _as_float(d[kp]), _as_float(d[ko])
            if None in (e, p, o):
                continue
            parsed.append({"eff": e, "pur": p, "off": o, "raw": d})
        if parsed:
            yield str(lid), parsed


# ---------------------------------------------------------------- domination
def dominates2(a, b, tol=0.0):
    """a dominates b on (eff, pur), both maximized."""
    ge = (a["eff"] >= b["eff"] - tol) and (a["pur"] >= b["pur"] - tol)
    gt = (a["eff"] > b["eff"] + tol) or (a["pur"] > b["pur"] + tol)
    return ge and gt


def front2(designs, tol=0.0):
    """Members of `designs` not 2-dominated by any other member."""
    return [d for d in designs
            if not any(dominates2(o, d, tol) for o in designs if o is not d)]


def spearman(xs, ys):
    """Spearman rho without scipy. Average ranks for ties."""
    n = len(xs)
    if n < 3:
        return None

    def rank(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return num / (dx * dy) if dx and dy else None


def med_iqr(v):
    if not v:
        return (float("nan"),) * 3
    s = sorted(v)
    q = lambda f: s[min(len(s) - 1, int(f * (len(s) - 1)))]
    return stats.median(s), q(0.25), q(0.75)


# ---------------------------------------------------------------- analysis
def analyse(path, off_tol=0.01):
    with open(path, encoding="utf-8") as fh:
        obj = json.load(fh)

    loci = list(extract_loci(obj))
    if not loci:
        raise SystemExit(
            f"Could not find per-locus design lists in {path}.\n"
            "Edit EFF_KEYS / PUR_KEYS / OFF_KEYS / DESIGN_LIST_KEYS at the top "
            "to match your field names, or send me one record and I'll adapt it."
        )

    spread = {"eff": [], "pur": [], "off": []}
    n_changed_exact = n_changed_tol = 0
    just_exact = just_tol = 0
    total_designs = 0
    all_e, all_p, all_o = [], [], []
    flat_loci = []

    for lid, designs in loci:
        total_designs += len(designs)
        for k in spread:
            vals = [d[k] for d in designs]
            spread[k].append(max(vals) - min(vals))
        for d in designs:
            all_e.append(d["eff"]); all_p.append(d["pur"]); all_o.append(d["off"])

        if len(designs) > 1:
            f2 = front2(designs)
            extra = len(designs) - len(f2)
            if extra:
                n_changed_exact += 1
                just_exact += extra

            # tolerance version: an off-target edge smaller than off_tol is noise,
            # so treat near-equal off-target designs as 2-dominated.
            f2t = [d for d in designs
                   if not any(dominates2(o, d) and (d["off"] - o["off"]) < off_tol
                              for o in designs if o is not d)]
            extra_t = len(designs) - len(f2t)
            if extra_t:
                n_changed_tol += 1
                just_tol += extra_t

        if max(d["off"] for d in designs) - min(d["off"] for d in designs) < 1e-9:
            flat_loci.append(lid)

    L = len(loci)
    out = []
    w = out.append
    w(f"# Off-target discrimination report — {os.path.basename(path)}\n")
    w(f"Loci parsed: {L}   Front designs: {total_designs}   "
      f"Mean front size: {total_designs / L:.2f}\n")

    w("\n## 1. Within-front spread of each objective\n")
    w("If the off-target spread is an order of magnitude below the other two, "
      "the axis is flat where it matters.\n")
    w("\n| Objective | Median range | IQR |")
    w("| --- | --- | --- |")
    for k, label in (("eff", "Efficiency"), ("pur", "Bystander purity"),
                     ("off", "Off-target risk")):
        m, lo, hi = med_iqr(spread[k])
        w(f"| {label} | {m:.4f} | {lo:.4f}–{hi:.4f} |")
    mo = med_iqr(spread["off"])[0]
    me = med_iqr(spread["eff"])[0]
    mp = med_iqr(spread["pur"])[0]
    if mo > 0:
        w(f"\nOff-target spread relative to efficiency: {mo / me:.2f}x; "
          f"to purity: {mo / mp:.2f}x "
          f"(values well below 1 mean the axis barely moves).")
    w(f"\nLoci where off-target is identical across the whole front: "
      f"{len(flat_loci)}/{L} ({100 * len(flat_loci) / L:.0f}%)")

    w("\n## 2. Does off-target change the front? (the decisive test)\n")
    w("F3 \\ F2 = designs that are dominated on (efficiency, purity) and survive "
      "only because of off-target.\n")
    w(f"\n- Loci where dropping off-target shrinks the front: "
      f"**{n_changed_exact}/{L} ({100 * n_changed_exact / L:.0f}%)**")
    w(f"- Front designs justified only by off-target: "
      f"**{just_exact}/{total_designs} ({100 * just_exact / total_designs:.0f}%)**")
    w(f"- With a {off_tol} tolerance on the off-target axis (differences below "
      f"this treated as noise): {n_changed_tol}/{L} loci "
      f"({100 * n_changed_tol / L:.0f}%), {just_tol} designs")

    w("\n## 3. Is off-target redundant with the other objectives?\n")
    re_ = spearman(all_o, all_e)
    rp_ = spearman(all_o, all_p)
    rep = spearman(all_e, all_p)
    fmt = lambda r: "n/a" if r is None else f"{r:+.3f}"
    w(f"\n- Spearman(off-target, efficiency) = {fmt(re_)}")
    w(f"- Spearman(off-target, purity)     = {fmt(rp_)}")
    w(f"- Spearman(efficiency, purity)     = {fmt(rep)}  "
      f"(negative here is the trade-off your paper is about)")
    w("\nA strong correlation with efficiency would mean off-target is redundant "
      "rather than inert — a different problem with the same conclusion.")

    # ------------------------------------------------------------ verdict
    pct = 100 * n_changed_tol / L
    w("\n## 4. What this means for the manuscript\n")
    if pct < 10:
        w(f"**The third objective is inert ({pct:.0f}% of loci).** Present the work "
          "as a two-objective efficiency-purity analysis and keep off-target as a "
          "reported attribute or a hard constraint, not an objective. This is a "
          "simplification, not a loss: your central finding (96% / 0.74 vs 0.29 / 19%) "
          "is untouched, the formulation gets easier to defend, and you pre-empt the "
          "reviewer who notices it. Switch to title option 3.")
    elif pct < 30:
        w(f"**The third objective does limited work ({pct:.0f}% of loci).** Keep it, "
          "but report this number in the Results and say plainly that the trade-off "
          "is dominated by efficiency and purity at most loci. Stating the limit "
          "yourself is far better than having it found.")
    else:
        w(f"**The third objective earns its place ({pct:.0f}% of loci).** Report this "
          "number — it is direct evidence for the three-objective framing and answers "
          "the obvious reviewer question before it is asked.")

    w("\n### Paste-ready sentence (fill from above)\n")
    w("> Across the 150 loci, the off-target objective altered the non-dominated set "
      f"at {n_changed_tol} loci ({pct:.0f}%), contributing {just_tol} designs that are "
      "dominated on efficiency and purity alone; the median within-front range of the "
      f"off-target score was {mo:.3f}, against {me:.3f} for efficiency and {mp:.3f} "
      "for purity.")

    return "\n".join(out)


def main():
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit(__doc__)
    chunks = [analyse(p) for p in paths]
    if len(chunks) > 1:
        chunks.append(
            "\n---\n\n## Comparing the two off-target models\n\n"
            "You have two variants: the single-mismatch propensity (direct) and the "
            "aggregate-CFD score (aggot). If the aggregate score discriminates and the "
            "single-mismatch one does not, that is a small result in itself and an "
            "argument for making the aggregate score the default rather than the "
            "robustness check."
        )
    report = "\n".join(chunks)
    print(report)
    out = os.path.join(os.path.dirname(os.path.abspath(paths[0])), "offtarget_report.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(report)
    print(f"\n[written to {out}]", file=sys.stderr)


if __name__ == "__main__":
    main()
