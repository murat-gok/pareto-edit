#!/usr/bin/env python3
r"""
What actually differs between the two runs, and what does a clean
two-objective ablation look like?

Two jobs:

 1. Diagnose. If layer2_full_aggot.json were layer2_full_direct.json with a
    different off-target model, then for any design present in both the
    efficiency and purity values would be identical, and the per-locus maximum
    purity would match exactly. This checks that. If other fields differ, the
    aggot file is a different configuration and cannot be relabelled as an
    ablation of the direct run.

 2. Produce the ablation you actually want, from the direct run alone: recompute
    each locus on efficiency and purity only, and report what changes. No re-run,
    no oracle calls, same models, same candidates - the only thing removed is the
    off-target objective.

Usage
    python compare_runs.py layer2_full_direct.json [layer2_full_aggot.json]
"""

import json
import sys
import os
import statistics as stats

EFF_KEYS = ("efficiency", "eff", "on_target", "ontarget", "activity", "pred_efficiency")
PUR_KEYS = ("purity", "pur", "bystander_purity", "product_purity", "pred_purity")
OFF_KEYS = ("offtarget", "off_target", "off", "offtarget_risk", "off_target_risk",
            "cfd", "cfd_score", "specificity")
ED_KEYS = ("editor", "be", "base_editor", "enzyme")
PAM_KEYS = ("pam", "pam_variant", "cas", "cas9")
POS_KEYS = ("position", "pos", "target_pos", "target_position", "t",
            "protospacer_pos")   # target_pos is design_space.Design's own name
LIST_KEYS = ("candidates", "front", "designs", "pareto", "pareto_front", "solutions",
             "non_dominated", "members", "all_designs", "enumerated", "feasible")

PURITY_THRESHOLD = 0.50


def _pick(d, c):
    low = {k.lower(): k for k in d}
    for x in c:
        if x in low:
            return low[x]
    return None


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path):
    obj = json.load(open(path, encoding="utf-8"))
    if isinstance(obj, dict):
        for w in ("loci", "results", "data", "layer2", "output"):
            if w in obj and isinstance(obj[w], (dict, list)):
                obj = obj[w]
                break
    items = (list(obj.items()) if isinstance(obj, dict)
             else [(r.get("locus") or r.get("id") or f"locus_{i}", r)
                   for i, r in enumerate(obj) if isinstance(r, dict)])
    out = {}
    for lid, val in items:
        lst = val if isinstance(val, list) else (
            val.get(_pick(val, LIST_KEYS)) if isinstance(val, dict)
            and _pick(val, LIST_KEYS) else None)
        if not isinstance(lst, list):
            continue
        ds = []
        for d in lst:
            if not isinstance(d, dict):
                continue
            ke, kp, ko = _pick(d, EFF_KEYS), _pick(d, PUR_KEYS), _pick(d, OFF_KEYS)
            if not (ke and kp and ko):
                continue
            e, p, o = _f(d[ke]), _f(d[kp]), _f(d[ko])
            if None in (e, p, o):
                continue
            ked, kpa, kpo = _pick(d, ED_KEYS), _pick(d, PAM_KEYS), _pick(d, POS_KEYS)
            ds.append({
                "eff": e, "pur": p, "off": o,
                "ed": str(d.get(ked, "?")) if ked else "?",
                "pam": str(d.get(kpa, "?")) if kpa else "?",
                "pos": str(d.get(kpo, "?")) if kpo else "?",
            })
        if ds:
            out[str(lid)] = ds
    return out


def key(d):
    return (d["ed"], d["pam"], d["pos"])


def dom2(a, b):
    return ((a["eff"] >= b["eff"] and a["pur"] >= b["pur"])
            and (a["eff"] > b["eff"] or a["pur"] > b["pur"]))


def front2(ds):
    return [d for d in ds if not any(dom2(o, d) for o in ds if o is not d)]


def dom3(a, b):
    """Dominance on (efficiency up, purity up, off-target RISK down).

    The earlier version of this script had no such function: its "Three objectives" column
    reported len(ds), the raw candidate count, so it compared the full candidate list
    against a two-objective front while labelling the first column as a front. The
    invariance figures were unaffected -- they compare a maximum over all candidates
    against a maximum on the two-objective set, which is the structural claim -- but the
    set-size line was not a three-objective result and must not be quoted as one.
    """
    ao, bo = a.get("off"), b.get("off")
    if ao is None or bo is None:
        return dom2(a, b)
    ge = a["eff"] >= b["eff"] and a["pur"] >= b["pur"] and ao <= bo
    gt = a["eff"] > b["eff"] or a["pur"] > b["pur"] or ao < bo
    return ge and gt


def front3(ds):
    return [d for d in ds if not any(dom3(o, d) for o in ds if o is not d)]


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    direct = load(sys.argv[1])
    if not direct:
        raise SystemExit(
            f"no loci with both efficiency and purity were read from {sys.argv[1]}.\n"
            f"This script looks for a per-locus list under one of: {', '.join(LIST_KEYS)}, "
            f"and within it fields naming efficiency and purity.\n"
            f"Check that the file is a per-locus design dump and not a summary.")
    O = []
    w = O.append
    w("# Run comparison and two-objective ablation\n")

    # ---------- part 2 first: the ablation (this is the deliverable) ----------
    n3 = n2 = 0
    best_pur3, best_pur2, best_eff3, best_eff2 = [], [], [], []
    low3 = low2 = 0
    sizes3, sizes2 = [], []
    n_cand = 0
    sizes_cand = []
    no_off = 0
    for lid, ds in direct.items():
        if any(d.get("off") is None for d in ds):
            no_off += 1
        f3, f2 = front3(ds), front2(ds)
        # Three properties of dominance, not of this panel. If any fails, the fronts are
        # computed wrongly and nothing below should be reported.
        #   (a) adding an objective can only ADD non-dominated points
        #   (b) the highest-purity design survives on every front
        #   (c) the LOWEST-risk design survives on the three-objective front
        # Only (c) is sensitive to the direction of the off-target axis: with continuous
        # values exact ties are vanishingly rare, so (a) and (b) hold whichever way the
        # comparison points, and neither would catch a flipped sign.
        k3 = {id(d) for d in f3}
        assert all(id(d) in k3 for d in f2), (
            f"locus {lid}: the two-objective set is not contained in the three-objective "
            f"set. Adding an objective cannot remove a non-dominated design, so dom3 or "
            f"the off-target direction is wrong.")
        mp = max(d["pur"] for d in ds)
        assert abs(max(d["pur"] for d in f3) - mp) < 1e-12 and \
               abs(max(d["pur"] for d in f2) - mp) < 1e-12, (
            f"locus {lid}: the highest-purity candidate is missing from a front. It can "
            f"only be dominated by a design of equal purity, so a front that drops it is "
            f"computed wrongly.")
        offs = [d["off"] for d in ds if d.get("off") is not None]
        if offs and len(offs) == len(ds):
            lo = min(offs)
            assert abs(min(d["off"] for d in f3) - lo) < 1e-12, (
                f"locus {lid}: the lowest off-target-risk candidate is not on the "
                f"three-objective front. Off-target is a RISK and lower is better, so that "
                f"design can only be dominated by one of equal risk. This is the signature "
                f"of a flipped comparison on the off-target axis.")
        n_cand += len(ds); sizes_cand.append(len(ds))
        n3 += len(f3); n2 += len(f2)
        sizes3.append(len(f3)); sizes2.append(len(f2))
        b3, b2 = max(d["pur"] for d in f3), max(d["pur"] for d in f2)
        best_pur3.append(b3); best_pur2.append(b2)
        best_eff3.append(max(d["eff"] for d in f3))
        best_eff2.append(max(d["eff"] for d in f2))
        low3 += b3 < PURITY_THRESHOLD
        low2 += b2 < PURITY_THRESHOLD

    L = len(direct)
    w(f"## Dropping the off-target objective ({os.path.basename(sys.argv[1])}, {L} loci)\n")
    w("Same candidates, same efficiency and purity models. The only change is that "
      "dominance is computed on two objectives instead of three.\n")
    if no_off:
        w(f"\n> **{no_off} of {L} loci carry no off-target value.** Dominance there falls "
          f"back to two objectives, so the three-objective column is not a clean "
          f"three-objective result. Fix the input before quoting it.\n")
    w(f"\nCandidate designs scored: {n_cand} ({n_cand / L:.2f} per locus, median "
      f"{stats.median(sizes_cand):.1f}). Both columns below are non-dominated SETS drawn "
      f"from these.\n")
    w("\n| Quantity | Three objectives | Two objectives |")
    w("| --- | --- | --- |")
    w(f"| Designs on the set | {n3} | {n2} |")
    w(f"| Mean set size | {n3 / L:.2f} | {n2 / L:.2f} |")
    w(f"| Median set size | {stats.median(sizes3):.1f} | {stats.median(sizes2):.1f} |")
    w(f"| Mean per-locus best purity | {stats.mean(best_pur3):.4f} | {stats.mean(best_pur2):.4f} |")
    w(f"| Mean per-locus best efficiency | {stats.mean(best_eff3):.4f} | {stats.mean(best_eff2):.4f} |")
    w(f"| Loci with no design at purity > {PURITY_THRESHOLD} | "
      f"{low3} ({100 * low3 / L:.0f}%) | {low2} ({100 * low2 / L:.0f}%) |")

    same = (low3 == low2 and
            all(abs(a - b) < 1e-12 for a, b in zip(best_pur3, best_pur2)))
    w("\n" + ("**Per-locus best purity is identical under both, so the "
              "no-clean-correction result is unchanged by construction.** This is not a "
              "coincidence: the highest-purity design at a locus can only be dominated by "
              "another design of equal purity, so the maximum purity always survives on the "
              "two-objective set. The headline does not depend on the third objective, and "
              "this can be stated as a property rather than an empirical check."
              if same else
              "Per-locus best purity differs between the two, which should not happen - "
              "check for ties being dropped in the dominance filter."))

    # ---------- part 1: the diagnosis ----------
    if len(sys.argv) > 2:
        agg = load(sys.argv[2])
        w(f"\n## Is {os.path.basename(sys.argv[2])} the same run with another "
          "off-target model?\n")
        shared_loci = set(direct) & set(agg)
        w(f"- Loci: {len(direct)} direct, {len(agg)} aggregate, "
          f"{len(shared_loci)} shared")

        offs = {d["off"] for ds in agg.values() for d in ds}
        w(f"- Distinct off-target values in the aggregate run: **{len(offs)}**"
          + (f" (constant {next(iter(offs))})" if len(offs) == 1 else ""))

        keyed = sum(1 for ds in direct.values() for d in ds if d["ed"] != "?")
        if not keyed:
            w("\nDesigns carry no editor/PAM/position fields in this file, so they cannot "
              "be matched one to one. Compare per-locus maxima instead:")
        matched = mism_e = mism_p = 0
        for lid in shared_loci:
            a = {key(d): d for d in direct[lid]}
            b = {key(d): d for d in agg[lid]}
            for k in set(a) & set(b):
                if k == ("?", "?", "?"):
                    continue
                matched += 1
                if abs(a[k]["eff"] - b[k]["eff"]) > 1e-9:
                    mism_e += 1
                if abs(a[k]["pur"] - b[k]["pur"]) > 1e-9:
                    mism_p += 1
        if matched:
            w(f"- Designs present in both by (editor, PAM, position): {matched}")
            w(f"- Of those, efficiency differs at {mism_e}; purity differs at {mism_p}")

        dp = [max(d["pur"] for d in direct[l]) for l in sorted(shared_loci)]
        ap = [max(d["pur"] for d in agg[l]) for l in sorted(shared_loci)]
        diff = sum(abs(x - y) > 1e-9 for x, y in zip(dp, ap))
        w(f"- Per-locus maximum purity differs at **{diff}/{len(shared_loci)} loci** "
          f"(mean {stats.mean(dp):.4f} direct against {stats.mean(ap):.4f} aggregate)")

        w("")
        if diff == 0 and mism_e == 0 and mism_p == 0:
            w("**The two runs agree everywhere except off-target.** The aggregate file is "
              "then the same configuration with a broken off-target column, and nothing is "
              "lost by dropping it: the ablation above already says what it was meant to "
              "say, exactly and from one run.")
        else:
            w("**The two runs differ in more than the off-target column.** The aggregate "
              "file is a different configuration, so it cannot be relabelled as an ablation "
              "of the direct run, and its numbers should not be reported alongside the "
              "direct run as if only the off-target model had changed. Either rebuild it "
              "from the direct configuration, or drop it and report the ablation above, "
              "which is exact and needs no re-run.")

    rep = "\n".join(O)
    print(rep)
    out = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "run_comparison.md")
    open(out, "w", encoding="utf-8").write(rep)
    print(f"\n[written to {out}]", file=sys.stderr)


if __name__ == "__main__":
    main()
