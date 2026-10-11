#!/usr/bin/env python3
r"""
celltype_compare.py -- does the paper's conclusion survive recomputing purity in a
different cell type?

WHAT THIS IS. A robustness check, not an independent-model validation. Both runs use the
BE-Hive bystander model; only the cell type it is conditioned on changes. That tests
whether the findings are an artefact of ONE model configuration. It does not test whether
they are an artefact of that model. Say so when you report it -- the stronger claim needs
an independent predictor, and overstating this one is the easiest way to lose a referee's
trust on everything else.

WHY IT IS WORTH RUNNING ANYWAY. The efficiency model is HEK293T-trained while purity has
been taken from mES, and the Limitations section already concedes that mixing. A HEK293
purity run makes the pair cell-type-consistent, so this check answers two objections at
once: whether the result is configuration-dependent, and whether the mixed-celltype
simplification was doing any work.

    python celltype_compare.py candidates_seqmodel.json candidates_hek293.json

Reports every headline number side by side and names any that move.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from d6_rules import load_designs, front2, apply_rule


def provenance(path):
    """Configuration the dump was built with, if it recorded one."""
    import json
    try:
        obj = json.load(open(path, encoding="utf-8"))
    except Exception:
        return {}
    return obj.get("provenance", {}) if isinstance(obj, dict) else {}


def provenance_diff(pa, pb):
    """Fields that differ, excluding the one we intend to change."""
    keys = sorted(set(pa) | set(pb))
    return [(k, pa.get(k), pb.get(k)) for k in keys
            if k != "celltype" and pa.get(k) != pb.get(k)]

PURITY_THRESHOLD = 0.50
ARBAB_GATE = 0.90


def headline(loci):
    """The numbers the paper actually claims."""
    n = len(loci)
    outranked, gaps, no_clean, no_gate = 0, [], 0, 0
    best_pur, best_eff, setsize = [], [], []

    for lid, ds in loci.items():
        f2 = front2(ds)
        setsize.append(len(f2))
        mp = max(d["pur"] for d in ds)
        best_pur.append(mp)
        best_eff.append(max(d["eff"] for d in ds))
        if mp < PURITY_THRESHOLD:
            no_clean += 1
        if mp < ARBAB_GATE:
            no_gate += 1
        af, _ = apply_rule(ds, "activity_first", PURITY_THRESHOLD)
        # is there a non-dominated design strictly purer than the activity-first pick?
        purer = [d for d in f2 if d["pur"] > af["pur"]]
        if purer:
            outranked += 1
            gaps.append(max(d["pur"] for d in purer) - af["pur"])

    def mean(v):
        return sum(v) / len(v) if v else float("nan")

    return {
        "loci": n,
        "mean_set_size": mean(setsize),
        "activity_outranked": outranked,
        "activity_outranked_pct": 100.0 * outranked / n,
        "mean_purity_gap": mean(gaps),
        "no_clean_050": no_clean,
        "no_clean_050_pct": 100.0 * no_clean / n,
        "no_design_090": no_gate,
        "no_design_090_pct": 100.0 * no_gate / n,
        "mean_best_purity": mean(best_pur),
        "mean_best_efficiency": mean(best_eff),
    }


ROWS = [
    ("Loci", "loci", "{:.0f}", None),
    ("Mean non-dominated set size", "mean_set_size", "{:.2f}", 0.50),
    ("Activity-first outranked in purity", "activity_outranked", "{:.0f}", 8),
    ("  as a percentage", "activity_outranked_pct", "{:.0f}%", 5.0),
    ("Mean purity gap", "mean_purity_gap", "{:.3f}", 0.08),
    ("Loci with no design >= 0.50 purity", "no_clean_050", "{:.0f}", 8),
    ("  as a percentage", "no_clean_050_pct", "{:.0f}%", 5.0),
    ("Loci with no design >= 0.90 purity", "no_design_090", "{:.0f}", 12),
    ("  as a percentage", "no_design_090_pct", "{:.0f}%", 8.0),
    ("Mean per-locus best purity", "mean_best_purity", "{:.4f}", 0.08),
    ("Mean per-locus best efficiency", "mean_best_efficiency", "{:.4f}", 0.02),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", help="the mES dump used for the paper's results")
    ap.add_argument("alternate", help="the dump recomputed in the other celltype")
    ap.add_argument("--label-a", default="mES")
    ap.add_argument("--label-b", default="HEK293")
    ap.add_argument("--out", default="celltype_compare.md")
    a = ap.parse_args()

    for p in (a.baseline, a.alternate):
        if not os.path.exists(p):
            raise SystemExit(f"{p} not found.")

    # Configuration first. A dump built with a different efficiency model or a different
    # PAM treatment will differ in every quantity below for reasons that have nothing to
    # do with cell type, and the resulting table reads like a finding.
    pa, pb = provenance(a.baseline), provenance(a.alternate)
    if pa and not pb or pb and not pa:
        which = a.baseline if not pa else a.alternate
        print(f"NOTE: only one dump records its provenance ({os.path.basename(which)} "
              f"does not), so the configurations cannot be checked against each other. "
              f"The dump without it predates provenance recording. Confirm by hand that "
              f"only the cell type differs -- in particular the efficiency model and "
              f"--collapse-pam -- before trusting anything below.\n", file=sys.stderr)
        if pb:
            print(f"  {os.path.basename(a.alternate)} was built with:", file=sys.stderr)
            for k in sorted(pb):
                print(f"    {k:<24} {pb[k]!r}", file=sys.stderr)
            print("", file=sys.stderr)
    elif pa and pb:
        diff = provenance_diff(pa, pb)
        if diff:
            print("The two dumps were NOT built with the same configuration:\n",
                  file=sys.stderr)
            for k, va, vb in diff:
                print(f"  {k:<24} {a.label_a}={va!r}   {a.label_b}={vb!r}", file=sys.stderr)
            raise SystemExit(
                "\nOnly the cell type may differ. Rebuild the alternate dump with the "
                "flags above matched to the baseline, then rerun. Comparing these two "
                "would attribute a configuration change to biology.")
        print(f"configuration matches except celltype "
              f"({pa.get('celltype')} vs {pb.get('celltype')})", file=sys.stderr)
    else:
        print("NOTE: neither dump records its provenance, so the configurations cannot "
              "be checked automatically. Confirm by hand that only the cell type "
              "differs before trusting anything below.", file=sys.stderr)

    A, B = load_designs(a.baseline), load_designs(a.alternate)
    shared = set(A) & set(B)
    if not shared:
        raise SystemExit(
            "the two dumps share no locus identifiers, so they cannot be compared. They "
            "must come from the same panel with the same ids.")
    if len(shared) != len(A) or len(shared) != len(B):
        print(f"NOTE: {len(A)} loci in {a.label_a}, {len(B)} in {a.label_b}, "
              f"{len(shared)} shared. Comparing the shared set only; a large shortfall "
              f"means an editor or a locus dropped out and must be explained, not "
              f"averaged over.", file=sys.stderr)
    A = {k: v for k, v in A.items() if k in shared}
    B = {k: v for k, v in B.items() if k in shared}

    # design-space identity check: the two runs must enumerate the same designs, or the
    # comparison confounds a celltype change with a catalogue change
    ka = {lid: {d["key"] for d in ds} for lid, ds in A.items()}
    kb = {lid: {d["key"] for d in ds} for lid, ds in B.items()}
    mismatched = [l for l in shared if ka[l] != kb[l]]

    ha, hb = headline(A), headline(B)

    md = [f"# Purity recomputed in {a.label_b}: do the findings hold?\n",
          f"Baseline `{os.path.basename(a.baseline)}` ({a.label_a}) against "
          f"`{os.path.basename(a.alternate)}` ({a.label_b}), {len(shared)} shared loci.\n",
          "\nBoth runs use the same bystander model conditioned on a different cell type. "
          "This tests configuration-dependence, **not** independence from the model.\n"]

    if mismatched:
        md.append(f"\n> **The two runs do not enumerate the same designs** at "
                  f"{len(mismatched)} loci (for example {mismatched[:3]}). A celltype "
                  f"change alone cannot do that, so an editor is probably unavailable in "
                  f"{a.label_b}. Resolve this before reading anything below: the "
                  f"comparison would otherwise confound a cell type with a catalogue.\n")
    else:
        md.append(f"\nBoth runs enumerate identical designs at every shared locus, so the "
                  f"only thing that changed is the purity model's cell type.\n")

    md += [f"\n| Quantity | {a.label_a} | {a.label_b} | change |",
           "| --- | --- | --- | --- |"]
    moved = []
    for label, key, fmt, tol in ROWS:
        va, vb = ha[key], hb[key]
        d = vb - va
        flag = ""
        if tol is not None and abs(d) > tol:
            flag = " **moved**"
            moved.append((label, va, vb))
        md.append(f"| {label} | {fmt.format(va)} | {fmt.format(vb)} | "
                  f"{d:+.3f}{flag} |")

    md.append("\n## Verdict\n")
    if not moved:
        md.append(f"No headline quantity moves beyond the tolerance set for it. The "
                  f"conclusions are not an artefact of the {a.label_a} configuration. "
                  f"Report this as a cell-type robustness check and keep the independent-"
                  f"model limitation as it stands.")
    else:
        md.append(f"**{len(moved)} quantities move beyond tolerance.** Do not describe "
                  f"the findings as cell-type robust until each is explained:\n")
        for label, va, vb in moved:
            md.append(f"- {label}: {va:.3f} -> {vb:.3f}")
        md.append(f"\nA shift is not automatically bad news -- the two cell types are "
                  f"genuinely different biology, and the paper already says purity is "
                  f"cell-type dependent. What matters is whether the DIRECTION of the "
                  f"claim survives. If activity-first is still outranked at most loci, "
                  f"the thesis holds and the magnitudes are simply conditioned on cell "
                  f"type; say that explicitly rather than quoting whichever run is "
                  f"more favourable.")

    md.append("\n## How to report this\n")
    md.append(f"Add it to the threshold-sensitivity section, not the Results headline, "
              f"and state the design: same loci, same candidate designs, same bystander "
              f"model, cell type changed from {a.label_a} to {a.label_b}. Note that the "
              f"efficiency model is HEK293T-trained, so the {a.label_b} run is the "
              f"cell-type-consistent one and the {a.label_a} run is the mixed one the "
              f"Limitations section concedes. If the numbers agree, that concession "
              f"becomes much weaker and should be rewritten to say so.")

    open(a.out, "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))
    print(f"\n[wrote {a.out}]", file=sys.stderr)


if __name__ == "__main__":
    main()
