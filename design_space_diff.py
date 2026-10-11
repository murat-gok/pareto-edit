#!/usr/bin/env python3
r"""
design_space_diff.py -- what differs between the design spaces of two runs?

The optimizer-based application and the exhaustive candidate dump report different
per-locus best purity (0.7423 against 0.7514). If both scored the same designs that
could not happen: the maximum of a set does not depend on how you search it. So the two
scored different designs, and the paper needs one clause saying how they differ.

This answers that by comparing the design keys directly -- PAM variants present, editors
present, designs per locus, and whether one space contains the other. It computes
nothing about objectives, so nothing here can be confused with a result.

    python design_space_diff.py layer2_seqmodel.json candidates_seqmodel.json
"""

from __future__ import annotations

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from d6_rules import load_designs
from d6_compare import POS_KEYS, ED_KEYS, PAM_KEYS


def raw_fields(path):
    """Field names actually present on a design record, and whether a position is among
    them. A key of (editor, pam, '?') means the position was not found, and then every
    comparison below is meaningless -- two spaces can never match on a field one of them
    does not expose."""
    import json
    obj = json.load(open(path, encoding="utf-8"))
    if isinstance(obj, dict):
        for w in ("loci", "results", "data", "candidates", "output"):
            if w in obj and isinstance(obj[w], (dict, list)):
                obj = obj[w]
                break
    items = list(obj.values()) if isinstance(obj, dict) else obj
    for val in items:
        lst = val
        if isinstance(val, dict):
            for k in ("candidates", "all_designs", "enumerated", "designs", "front",
                      "feasible", "pareto", "non_dominated", "members", "solutions"):
                if isinstance(val.get(k), list) and val[k]:
                    lst = val[k]
                    break
        if isinstance(lst, list) and lst and isinstance(lst[0], dict):
            f = sorted(lst[0])
            return f, any(k in lst[0] for k in POS_KEYS), lst[0]
    return [], False, {}


def profile(path):
    loci = load_designs(path)
    pams, eds, per = Counter(), Counter(), []
    keys = {}
    for lid, ds in loci.items():
        per.append(len(ds))
        keys[lid] = {d["key"] for d in ds}
        for d in ds:
            k = d["key"]
            if isinstance(k, tuple) and len(k) >= 2:
                eds[k[0]] += 1
                pams[k[1]] += 1
    return loci, keys, pams, eds, per


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    pa, pb = sys.argv[1], sys.argv[2]
    for p in (pa, pb):
        if not os.path.exists(p):
            raise SystemExit(f"{p} not found.")

    blocked = False
    for p in (pa, pb):
        fields, has_pos, sample = raw_fields(p)
        if not has_pos:
            blocked = True
            print(f"\n!! {os.path.basename(p)} exposes no protospacer position.")
            print(f"   fields on a design record: {fields}")
            print(f"   recognised position names : {list(POS_KEYS)}")
            print(f"   example record            : "
                  f"{ {k: sample[k] for k in list(sample)[:8]} }")
    if blocked:
        raise SystemExit(
            "\nWithout a position on both sides, design keys cannot be matched and every "
            "overlap figure below would be an artefact rather than a finding. Add the "
            "field's real name to POS_KEYS in d6_compare.py (one line) and rerun; the "
            "fields are listed above.")

    A = profile(pa)
    B = profile(pb)

    for name, (loci, keys, pams, eds, per) in ((pa, A), (pb, B)):
        print(f"\n## {os.path.basename(name)}")
        print(f"  loci              : {len(loci)}")
        print(f"  designs per locus : mean {sum(per)/len(per):.2f}, "
              f"min {min(per)}, max {max(per)}")
        print(f"  PAM variants      : {dict(pams)}")
        print(f"  editors           : {dict(eds)}")

    _, ka, pam_a, _, _ = A
    _, kb, pam_b, _, _ = B
    shared = set(ka) & set(kb)
    print(f"\n## Overlap over {len(shared)} shared loci\n")
    a_in_b = sum(1 for l in shared if ka[l] <= kb[l])
    b_in_a = sum(1 for l in shared if kb[l] <= ka[l])
    identical = sum(1 for l in shared if ka[l] == kb[l])
    print(f"  identical design sets        : {identical}/{len(shared)}")
    print(f"  {os.path.basename(pa)[:28]:<28} contained in the other: {a_in_b}/{len(shared)}")
    print(f"  {os.path.basename(pb)[:28]:<28} contained in the other: {b_in_a}/{len(shared)}")

    ex_a = [l for l in shared if ka[l] - kb[l]]
    ex_b = [l for l in shared if kb[l] - ka[l]]
    if ex_a:
        l = ex_a[0]
        print(f"\n  only in {os.path.basename(pa)} at {l}: "
              f"{sorted(ka[l] - kb[l])[:4]}")
    if ex_b:
        l = ex_b[0]
        print(f"  only in {os.path.basename(pb)} at {l}: "
              f"{sorted(kb[l] - ka[l])[:4]}")

    print("\n## Reading this\n")
    if len(pam_a) != len(pam_b):
        more = pa if len(pam_a) > len(pam_b) else pb
        print(f"  The two spaces carry different numbers of PAM variants "
              f"({len(pam_a)} against {len(pam_b)}); {os.path.basename(more)} was built "
              f"without --collapse-pam. That alone explains different design counts, and "
              f"it is the clause to put in the paper.")
    elif identical == len(shared):
        print("  The design sets are identical at every shared locus, so a difference in "
              "per-locus best purity cannot come from the design space. Look at the "
              "objective configuration instead -- the purity celltype, or the efficiency "
              "model.")
    else:
        print("  Same PAM treatment but different designs. One run is sampling rather than "
              "enumerating: if one space is contained in the other, the smaller is a "
              "subset the optimizer visited, and the per-locus best purity gap is the "
              "cost of incomplete recovery. Say that, and give the recovery fraction.")


if __name__ == "__main__":
    main()
