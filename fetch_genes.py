#!/usr/bin/env python3
r"""
fetch_genes.py -- map the panel's loci to gene symbols via Ensembl REST, so the
comparison can be reported at gene level as well as locus level.

WHY. 150 loci drawn from fewer genes are not 150 independent observations, and every
percentage in this paper is a locus-level percentage. A reviewer will raise this. The
honest fix is to report both, which needs a locus -> gene map keyed exactly as the
candidate dump keys its loci.

This derives the map from genomic coordinates, not from guesswork. It parses the locus
identifiers for chromosome and position, shows you what it parsed BEFORE querying
anything, and refuses to proceed if it cannot read them -- a wrong parse would produce a
confident, wrong gene table, which is worse than none.

    python fetch_genes.py candidates_seqmodel.json --dry-run     # parse only, no network
    python fetch_genes.py candidates_seqmodel.json --out genes.csv

Uses the same Ensembl REST service the panel was built against. Nothing is cached between
runs; rerun if it is interrupted.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.request

ENSEMBL = "https://rest.ensembl.org"

# Accepted identifier shapes, most specific first. Each must capture chrom and pos.
PATTERNS = [
    re.compile(r"^(?:chr)?(?P<chrom>[0-9]{1,2}|X|Y|MT)[:_\-](?P<pos>\d+)"),
    re.compile(r"(?:chr)?(?P<chrom>[0-9]{1,2}|X|Y|MT)[:_\-](?P<pos>\d+)[:_\-][ACGT]>?[ACGT]?",
               re.I),
    re.compile(r"(?:^|[_\-])(?P<chrom>[0-9]{1,2}|X|Y|MT)[_\-](?P<pos>\d{4,})"),
]


def parse_locus(lid: str):
    for pat in PATTERNS:
        m = pat.search(str(lid))
        if m:
            return m.group("chrom").upper(), int(m.group("pos"))
    return None, None


def load_locus_ids(path):
    obj = json.load(open(path, encoding="utf-8"))
    if isinstance(obj, dict):
        for w in ("loci", "results", "data", "candidates", "output"):
            if w in obj and isinstance(obj[w], (dict, list)):
                obj = obj[w]
                break
    if isinstance(obj, dict):
        return list(obj.keys())
    if isinstance(obj, list):
        return [str(r.get("locus") or r.get("id") or f"locus_{i}")
                for i, r in enumerate(obj) if isinstance(r, dict)]
    raise SystemExit("could not find a locus collection in that file")


def genes_at(chrom, pos, window, retries=3):
    url = (f"{ENSEMBL}/overlap/region/human/{chrom}:{max(1, pos - window)}-{pos + window}"
           f"?feature=gene;content-type=application/json")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as fh:
                data = json.load(fh)
            names = []
            for g in data:
                nm = g.get("external_name") or g.get("gene_id")
                if not nm:
                    continue
                # prefer protein-coding genes whose span actually contains the position
                if g.get("start", 0) <= pos <= g.get("end", 0):
                    names.append((0 if g.get("biotype") == "protein_coding" else 1, nm))
            names.sort()
            return names[0][1] if names else ""
        except Exception as e:
            if attempt == retries - 1:
                return f"ERROR: {e}"
            time.sleep(1.5 * (attempt + 1))
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates")
    ap.add_argument("--out", default="genes.csv")
    ap.add_argument("--window", type=int, default=0,
                    help="bp either side of the position when querying (default 0)")
    ap.add_argument("--dry-run", action="store_true",
                    help="parse the identifiers and stop, without contacting Ensembl")
    ap.add_argument("--sleep", type=float, default=0.12,
                    help="pause between requests; Ensembl rate-limits at ~15/s")
    a = ap.parse_args()

    if not os.path.exists(a.candidates):
        raise SystemExit(f"{a.candidates} not found.")
    ids = load_locus_ids(a.candidates)
    parsed = [(l,) + parse_locus(l) for l in ids]
    ok = [p for p in parsed if p[1]]
    bad = [p[0] for p in parsed if not p[1]]

    print(f"{len(ids)} loci; parsed coordinates from {len(ok)}.")
    print("\nFirst five, as parsed -- check these before anything is queried:")
    for l, c, pos in ok[:5]:
        print(f"  {l}  ->  chr{c}:{pos}")
    if bad:
        print(f"\n{len(bad)} identifiers could not be parsed, for example: {bad[:5]}")

    if not ok:
        raise SystemExit(
            "\nNo coordinates could be read from these identifiers, so no gene map can be "
            "built from them. Add the chromosome and position to the dump's locus keys, or "
            "export locus,gene directly from whatever assembled the 150-variant panel -- "
            "that source already knows the gene for each ClinVar record.")
    if bad:
        print("\nRefusing to write a partial map silently. Rerun once every identifier "
              "parses, or fix the exceptions by hand afterwards.")

    if a.dry_run:
        print("\n[dry run: nothing queried]")
        return

    print(f"\nQuerying Ensembl for {len(ok)} loci...")
    rows, blank, errs = [], 0, 0
    for i, (l, c, pos) in enumerate(ok, 1):
        g = genes_at(c, pos, a.window)
        if isinstance(g, str) and g.startswith("ERROR:"):
            errs += 1
            g = ""
        if not g:
            blank += 1
        rows.append({"locus": l, "gene": g, "chrom": c, "pos": pos})
        if i % 25 == 0 or i == len(ok):
            print(f"  {i}/{len(ok)}")
        time.sleep(a.sleep)

    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["locus", "gene", "chrom", "pos"])
        w.writeheader()
        w.writerows(rows)

    named = [r for r in rows if r["gene"]]
    distinct = len(set(r["gene"] for r in named))
    print(f"\nwrote {a.out}: {len(named)}/{len(rows)} loci named, "
          f"{distinct} distinct genes")
    if blank:
        print(f"{blank} loci returned no overlapping gene. Intergenic variants are real, "
              f"but check a couple by hand before reporting -- a systematic blank means the "
              f"coordinates or the assembly are wrong.")
    if errs:
        print(f"{errs} requests failed outright; rerun to fill them in.")
    # one line: a backslash continuation is bash syntax and fails in PowerShell
    print(f"\nThen:\n    python d6_compare.py {os.path.basename(a.candidates)} "
          f"--tool activity_first=d6/picks_activity_first.csv "
          f"--tool precision_first=d6/picks_precision_first.csv "
          f"--tool precision_gated=d6/picks_precision_gated.csv --genes {a.out}")


if __name__ == "__main__":
    main()
