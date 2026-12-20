#!/usr/bin/env python3
r"""
d6_close.py -- settle the two loose ends in D6 before the comparison is quoted.

1. THE COUNT. Three numbers are in circulation for "loci with no design reaching 0.50
   purity": 28 in the Results text, 29 in the threshold-sensitivity section, 27 from the
   gate sweep. The figure appears in the Abstract, so it cannot stay ambiguous. This
   reports the count under both >= and >, and lists the loci whose maximum purity sits
   within a hair of 0.50 -- those are the ones that flip, and seeing them tells you
   immediately whether the discrepancy is a comparison operator or two different runs.

2. THE GENES. d6_compare.py falls back to locus-level figures when no gene annotation is
   available, and a reviewer will object that 150 loci drawn from fewer genes are not 150
   independent observations. This looks for gene annotations in the places they could
   legitimately be and writes genes.csv if it finds them. It does not invent them: if
   nothing is found it says where to get them and stops.

    python d6_close.py candidates_seqmodel.json
    python d6_close.py candidates_seqmodel.json --summary layer2_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from d6_rules import load_designs

EPS = 1e-9


def reconcile(loci, thr):
    """Count loci with no design reaching thr, under both conventions."""
    maxpur = {lid: max(d["pur"] for d in ds) for lid, ds in loci.items()}
    ge = [l for l, m in maxpur.items() if not (m >= thr)]        # 'reaching' = >=
    gt = [l for l, m in maxpur.items() if not (m > thr)]         # 'reaching' = strictly >
    borderline = sorted([(l, m) for l, m in maxpur.items() if abs(m - thr) < 1e-6])
    return ge, gt, borderline, maxpur


def find_genes(loci, cand_path, extra):
    """Look for gene annotations. Returns {locus: gene} or {}."""
    genes = {}

    # (a) a gene field already on each locus record in the dump
    raw = json.load(open(cand_path, encoding="utf-8")) if cand_path.endswith(".json") else None
    if isinstance(raw, dict):
        for w in ("loci", "results", "data", "candidates", "output"):
            if w in raw and isinstance(raw[w], dict):
                raw = raw[w]
                break
        if isinstance(raw, dict):
            for lid, val in raw.items():
                if isinstance(val, dict) and val.get("gene"):
                    genes[str(lid)] = str(val["gene"])
    if genes:
        print(f"  found gene field on {len(genes)} loci inside the candidate dump")
        return genes

    # (b) a sidecar the user already has
    for p in extra + ["genes.csv", "loci.csv", "clinvar_loci.csv"]:
        if p and os.path.exists(p):
            try:
                with open(p, newline="", encoding="utf-8-sig") as fh:
                    for row in csv.DictReader(fh):
                        row = {str(k).strip().lower(): v for k, v in row.items() if k}
                        lid = row.get("locus") or row.get("locus_id") or row.get("id")
                        g = row.get("gene") or row.get("symbol") or row.get("gene_symbol")
                        if lid and g:
                            genes[str(lid).strip()] = str(g).strip()
            except Exception as e:
                print(f"  could not read {p}: {e}")
            if genes:
                print(f"  found {len(genes)} locus->gene pairs in {p}")
                return genes

    # (c) the repo's own ClinVar loader, if the locus ids match
    try:
        from data.clinvar import load_clinvar_problems  # noqa
        print("  data.clinvar imports, but this script will not guess its signature or "
              "assume locus ids match. Export gene symbols yourself with the same loader "
              "and id convention used to build the candidate dump, then rerun.")
    except Exception:
        pass
    return genes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates")
    ap.add_argument("--threshold", type=float, default=0.50)
    ap.add_argument("--summary", default=None,
                    help="layer-2 summary JSON, if you want its stored count cross-checked")
    ap.add_argument("--genes-from", action="append", default=[],
                    help="extra CSV to search for locus,gene pairs")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    if not os.path.exists(a.candidates):
        raise SystemExit(f"{a.candidates} not found.")
    loci = load_designs(a.candidates)
    os.makedirs(a.outdir, exist_ok=True)

    print(f"# D6 closure checks\n\nSource: {os.path.basename(a.candidates)}, "
          f"{len(loci)} loci\n")

    # ---------------------------------------------------------------- 1. count
    ge, gt, borderline, maxpur = reconcile(loci, a.threshold)
    print(f"## Loci with no design reaching {a.threshold:.2f} purity\n")
    print(f"- treating 'reaching' as purity >= {a.threshold:.2f}:  **{len(ge)}** loci "
          f"({100.0*len(ge)/len(loci):.0f}%)")
    print(f"- treating 'reaching' as purity >  {a.threshold:.2f}:  **{len(gt)}** loci "
          f"({100.0*len(gt)/len(loci):.0f}%)")
    if len(ge) == len(gt):
        print(f"\nThe two conventions agree, so the operator is NOT the cause of the "
              f"discrepancy. The other counts must come from a different candidate set or "
              f"a different purity model -- find which run produced them before quoting "
              f"any of the three.")
    else:
        flip = sorted(set(gt) - set(ge))
        print(f"\nThe conventions differ by {len(gt)-len(ge)} locus/loci: {flip}")
        print(f"Their maximum purity is exactly {a.threshold:.2f}. Pick one convention, "
              f"state it in the Methods, and use it everywhere.")
    if borderline:
        print(f"\nLoci whose best purity sits within 1e-6 of the threshold:")
        for l, m in borderline:
            print(f"  {l}: {m:.9f}")

    if a.summary and os.path.exists(a.summary):
        try:
            sm = json.load(open(a.summary, encoding="utf-8"))
            hits = {k: v for k, v in sm.items()
                    if isinstance(v, (int, float)) and 20 <= float(v) <= 40}
            print(f"\n### Cross-check against {os.path.basename(a.summary)}\n")
            print(f"  fields with a plausible count: {hits if hits else 'none found'}")
        except Exception as e:
            print(f"\n  could not read {a.summary}: {e}")

    # also restate the Arbab gate here so all gate numbers come from one place
    ge90, _, _, _ = reconcile(loci, 0.90)
    print(f"\n- at the 0.90 gate (Arbab et al.'s reported threshold): **{len(ge90)}** loci "
          f"({100.0*len(ge90)/len(loci):.0f}%) have no qualifying design")

    # ---------------------------------------------------------------- 2. genes
    print(f"\n## Gene annotation\n")
    genes = find_genes(loci, a.candidates, a.genes_from)
    if genes:
        covered = sum(1 for l in loci if l in genes)
        distinct = len(set(genes[l] for l in loci if l in genes))
        out = os.path.join(a.outdir, "genes.csv")
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["locus", "gene"])
            for l in sorted(loci):
                if l in genes:
                    w.writerow([l, genes[l]])
        print(f"- {covered}/{len(loci)} loci annotated, **{distinct} distinct genes**")
        print(f"- wrote {out}")
        print(f"\nRerun the comparison with gene-level figures:\n")
        # one line: backslash continuation is bash syntax and fails in PowerShell
        print(f"    python d6_compare.py {os.path.basename(a.candidates)} "
              f"--tool activity_first=d6/picks_activity_first.csv "
              f"--tool precision_gated=d6/picks_precision_gated.csv --genes {out}")
        if distinct < len(loci):
            print(f"\nReport the headline percentages at gene level as well as locus level. "
                  f"{len(loci)} loci over {distinct} genes are not {len(loci)} independent "
                  f"observations, and a reviewer will say so.")
    else:
        print("- no gene annotation found.\n")
        print("  Nothing here invents one. The symbols have to come from the same ClinVar "
              "records that produced the 150 loci, keyed by the same locus ids as the "
              "candidate dump. Export them from whatever built the panel, write a CSV with "
              "columns locus,gene, and pass it with --genes-from.")


if __name__ == "__main__":
    main()
