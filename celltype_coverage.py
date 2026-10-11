#!/usr/bin/env python3
r"""
celltype_coverage.py -- which (editor, celltype) pairs does the installed BE-Hive
actually model?

test_oracle_sanity.py stops at the first unsupported editor, which tells you that a
problem exists but not how big it is. That distinction decides whether a cell-type
robustness check is worth running at all: one missing editor can be excluded from both
runs, several cannot without changing what the paper is about.

This probes every catalogue editor against every celltype and prints the matrix. It
contacts no network and scores one locus per cell, so it finishes in seconds.

    python celltype_coverage.py --bystander ./be_predict_bystander
    python celltype_coverage.py --bystander ./be_predict_bystander --celltypes mES,HEK293
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from design_space import enumerate_designs


def loci_covering_all_editors():
    """Return enough loci to exercise EVERY catalogue editor.

    One locus is not enough and the first version of this script wrongly used one. A
    locus has a chemistry: a G>A variant is ABE-correctable and enumerates only ABE
    editors, so probing it says nothing about the CBEs. Sampling until every editor has
    appeared is the difference between "no editor works in HEK293" and "the ABEs do not".
    """
    from data.clinvar import synthetic_clinvar_problems, variant_to_snv
    seen, out = set(), []
    for v in synthetic_clinvar_problems(n=400, seed=0):
        snv = variant_to_snv(v)
        ds = enumerate_designs(snv, collapse_pam=True)
        if not ds:
            continue
        eds = {d.editor for d in ds}
        if eds - seen:
            seen |= eds
            out.append((snv, ds))
    if not out:
        raise SystemExit("no synthetic locus produced feasible designs")
    return out, sorted(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bystander", default="./be_predict_bystander")
    ap.add_argument("--celltypes", default="mES,HEK293")
    ap.add_argument("--candidates", default=None,
                    help="existing candidate dump; reports what each editor contributes "
                         "to the published result, which is what decides whether a "
                         "restricted comparison is worth running")
    a = ap.parse_args()

    from oracles.behive import BEHiveOracle
    try:
        from oracles.behive import UnsupportedDesign
    except ImportError:
        UnsupportedDesign = Exception
    try:
        from oracles.behive import BEHIVE_EDITOR_IS_PROXY as PROXY
    except ImportError:
        PROXY = {}

    celltypes = [c.strip() for c in a.celltypes.split(",") if c.strip()]
    samples, editors = loci_covering_all_editors()

    print(f"catalogue editors: {editors}")
    print(f"(probed across {len(samples)} loci of differing chemistry, so every editor "
          f"is exercised)")
    if PROXY:
        proxied = [e for e, p in PROXY.items() if p]
        print(f"proxy-mapped (excluded by --direct-only): {proxied or 'none'}")
    print()

    table, oracles = {}, {}
    for ct in celltypes:
        try:
            oracles[ct] = BEHiveOracle(repo_bystander=a.bystander,
                                       repo_efficiency=None, celltype=ct)
        except Exception as e:
            print(f"could not construct the oracle for celltype {ct}: {e}")
            oracles[ct] = None

    for ed in editors:
        row = {}
        sub, snv = [], None
        for s_, ds_ in samples:
            hit = [d for d in ds_ if d.editor == ed]
            if hit:
                sub, snv = hit, s_
                break
        for ct in celltypes:
            be = oracles.get(ct)
            if be is None:
                row[ct] = "no oracle"
                continue
            try:
                vals = [be.predict(d, snv).bystander_purity for d in sub]
                spread = max(vals) - min(vals)
                row[ct] = "ok" if spread > 1e-9 else "CONSTANT"
            except UnsupportedDesign:
                row[ct] = "no model"
            except Exception as e:
                row[ct] = f"error: {type(e).__name__}"
        table[ed] = row

    w = max(len(e) for e in editors) + 2
    print(f"{'editor':<{w}}" + "".join(f"{ct:<14}" for ct in celltypes))
    print("-" * (w + 14 * len(celltypes)))
    for ed in editors:
        print(f"{ed:<{w}}" + "".join(f"{table[ed][ct]:<14}" for ct in celltypes))

    supported = {ct: [e for e in editors if table[e][ct] == "ok"] for ct in celltypes}
    print()
    for ct in celltypes:
        print(f"{ct}: {len(supported[ct])}/{len(editors)} editors -> {supported[ct]}")

    if len(celltypes) >= 2:
        a_, b_ = celltypes[0], celltypes[1]
        shared = [e for e in editors if e in supported[a_] and e in supported[b_]]
        only_a = [e for e in supported[a_] if e not in supported[b_]]
        print(f"\nmodelled in both: {shared}")
        if only_a:
            print(f"in {a_} only: {only_a}")
        print()
        if not shared:
            print("No editor is modelled in both cell types, so a cell-type comparison "
                  "is not possible with this installation.")
        elif not only_a:
            print("Every editor is modelled in both cell types. Run the comparison "
                  "directly; no catalogue restriction is needed.")
        else:
            excl = ",".join(only_a)
            print(f"A comparison is possible, but ONLY on the {len(shared)} shared "
                  f"editors. Both runs must use the same catalogue, or the comparison "
                  f"confounds a cell type with a catalogue -- including the {a_} baseline, "
                  f"which must be regenerated rather than reused.")
            print(f"\nExclude: {excl}")
            print(f"\nWhether that is worth doing depends on what {excl} contributes to "
                  f"the published result. Pass --candidates to measure it.")

    if a.candidates and os.path.exists(a.candidates):
        report_editor_share(a.candidates, supported, celltypes)


def report_editor_share(path, supported, celltypes):
    """How much of the published result would a restricted catalogue throw away?"""
    from d6_rules import load_designs, front2
    loci = load_designs(path)
    if not loci:
        print(f"\ncould not read designs from {path}")
        return
    import re
    def ed_of(key):
        return key[0] if isinstance(key, tuple) else str(key)

    tot_front, by_ed, loci_with = 0, {}, {}
    for lid, ds in loci.items():
        f2 = front2(ds)
        tot_front += len(f2)
        for d in f2:
            e = ed_of(d["key"])
            by_ed[e] = by_ed.get(e, 0) + 1
            loci_with.setdefault(e, set()).add(lid)

    print(f"\n## What each editor contributes in {os.path.basename(path)}\n")
    print(f"{'editor (normalised)':<24}{'front designs':<16}{'% of front':<14}loci")
    print("-" * 68)
    for e in sorted(by_ed, key=lambda x: -by_ed[x]):
        print(f"{e:<24}{by_ed[e]:<16}{100.0*by_ed[e]/tot_front:<14.1f}"
              f"{len(loci_with[e])}/{len(loci)}")

    if len(celltypes) >= 2:
        a_, b_ = celltypes[0], celltypes[1]
        dropped = [e for e in supported[a_] if e not in supported[b_]]
        if dropped:
            norm = {re.sub(r"[^a-z0-9]", "", e.lower()): e for e in dropped}
            lost = sum(by_ed.get(k, 0) for k in norm)
            lost_loci = set()
            for k in norm:
                lost_loci |= loci_with.get(k, set())
            print(f"\nRestricting to editors modelled in both cell types would remove "
                  f"{lost}/{tot_front} non-dominated designs ({100.0*lost/tot_front:.0f}%), "
                  f"affecting {len(lost_loci)}/{len(loci)} loci.")
            if tot_front and lost / tot_front > 0.25:
                print("That is too much of the result. A comparison on what remains "
                      "answers a different question than the paper asks; report the "
                      "cell-type restriction as a limitation instead of running it.")


if __name__ == "__main__":
    main()
