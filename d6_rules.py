#!/usr/bin/env python3
r"""
d6_rules.py -- head-to-head against the single-design selection rules that the
base-editing literature actually documents.

WHY THIS SHAPE. The obvious D6 design is "run BE-Hive and compare". That turns out to
be impossible as stated: the public BE-Hive release (be_predict_bystander,
be_predict_efficiency) exposes predict(seq) and nothing else. There is no recommender,
no ranking function, no design selector. Arbab et al. (2020) designed and MEASURED a
library; they did not publish a procedure that chooses among candidate designs.

So the comparator cannot be "their tool". It has to be their RULE, reimplemented
explicitly and labelled as such. Three rules are defensible from their own text:

  activity_first      argmax efficiency. What a user does when purity is not modelled;
                      the common practice this paper argues against.
  precision_first     argmax purity. The mirror image. Included because it is the rule
                      that beats us on purity by construction -- omitting it would be
                      choosing a weak opponent.
  precision_gated     keep designs with purity >= GATE, then argmax efficiency. This is
                      the strongest single-design baseline and the one that matters:
                      Arbab et al. report correcting 3,388 SNVs at ">=90% correction
                      precision", so GATE = 0.90 is THEIR operating point, not one we
                      invented. A reader following that paper literally does this.

WHY IT RUNS ON THE CANDIDATE DUMP. Every rule reads the same candidates_*.json that
produced the paper's results, so all four methods (three rules + the Pareto set) see
numerically identical efficiency and purity values. The only thing that differs is the
rule. There is no model confound to argue about -- which is the whole point, and is
stronger than running a second model would have been.

WHAT THIS DOES NOT SHOW. It does not test whether the finding survives a DIFFERENT
outcome model. That needs an independent predictor (BE-DICT), is a separate experiment,
and must stay in Limitations until it is done. Do not let this script be described as
an independent-model validation. It is not.

    python d6_rules.py candidates_seqmodel.json
    python d6_rules.py candidates_seqmodel.json --gate 0.90 --outdir d6

Writes picks_<rule>.csv (consumable by d6_compare.py) and d6_rules_report.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from d6_compare import (EFF_KEYS, PUR_KEYS, OFF_KEYS, ED_KEYS, PAM_KEYS, POS_KEYS,
                        pick, num, dkey, load_jsonl)

RULES = ("activity_first", "precision_first", "precision_gated")


# ------------------------------------------------------------------ loading
def load_designs(path):
    """locus -> [design dicts], keeping the raw editor/pam/position so picks can be
    written back out as CSV. Deliberately mirrors d6_compare.load_candidates; it keeps
    the fields that one drops."""
    obj = load_jsonl(path) if path.endswith(".jsonl") else json.load(
        open(path, encoding="utf-8"))
    if isinstance(obj, dict):
        for w in ("loci", "results", "data", "candidates", "output"):
            if w in obj and isinstance(obj[w], (dict, list)):
                obj = obj[w]
                break
    items = (list(obj.items()) if isinstance(obj, dict)
             else [(r.get("locus") or r.get("id") or f"locus_{i}", r)
                   for i, r in enumerate(obj) if isinstance(r, dict)])

    out = {}
    for lid, val in items:
        lst = val
        if isinstance(val, dict):
            for k in ("candidates", "all_designs", "enumerated", "designs",
                      "front", "feasible"):
                if isinstance(val.get(k), list):
                    lst = val[k]
                    break
        if not isinstance(lst, list):
            continue
        ds = []
        for d in lst:
            if not isinstance(d, dict):
                continue
            ke, kp = pick(d, EFF_KEYS), pick(d, PUR_KEYS)
            if not (ke and kp):
                continue
            e, p = num(d[ke]), num(d[kp])
            if e is None or p is None:
                continue
            ko = pick(d, OFF_KEYS)
            ked, kpa, kpo = pick(d, ED_KEYS), pick(d, PAM_KEYS), pick(d, POS_KEYS)
            ds.append({
                "eff": e, "pur": p,
                "off": num(d[ko]) if ko else None,
                "editor": d.get(ked, "?"), "pam": d.get(kpa, "?"),
                "pos": d.get(kpo, "?"),
                "key": dkey(d.get(ked, "?"), d.get(kpa, "?"), d.get(kpo, "?")),
            })
        if ds:
            out[str(lid)] = ds
    return out


# ------------------------------------------------------------------ fronts
def front2(ds):
    """Non-dominated set on (efficiency up, purity up)."""
    out = []
    for a in ds:
        if not any((b["eff"] >= a["eff"] and b["pur"] >= a["pur"]) and
                   (b["eff"] > a["eff"] or b["pur"] > a["pur"]) for b in ds):
            out.append(a)
    return out


# ------------------------------------------------------------------ rules
def _argmax(ds, primary, secondary):
    """Deterministic argmax. Ties on the primary objective are broken by the secondary,
    then by the design key, so a rerun cannot silently pick a different design. The tie
    count is reported: a large one means the design space contains exact duplicates
    (the PAM-enumeration artefact), not that the rule is indecisive."""
    best = max(ds, key=lambda d: (d[primary], d[secondary]))
    ties = sum(1 for d in ds if d[primary] == best[primary])
    if ties > 1:
        best = min([d for d in ds if d[primary] == best[primary]
                    and d[secondary] == best[secondary]],
                   key=lambda d: str(d["key"]))
    return best, ties


def apply_rule(ds, rule, gate):
    """-> (pick or None, n_ties). None means the rule abstains at this locus."""
    if rule == "activity_first":
        return _argmax(ds, "eff", "pur")
    if rule == "precision_first":
        return _argmax(ds, "pur", "eff")
    if rule == "precision_gated":
        ok = [d for d in ds if d["pur"] >= gate]
        if not ok:
            return None, 0
        return _argmax(ok, "eff", "pur")
    raise ValueError(rule)


# ------------------------------------------------------------------ analysis
def analyse(loci, rule, gate):
    n = len(loci)
    abstain, on_front, tie_loci = 0, 0, 0
    eff_loss, pur_loss = [], []
    picks = []

    for lid, ds in sorted(loci.items()):
        p, ties = apply_rule(ds, rule, gate)
        if ties > 1:
            tie_loci += 1
        if p is None:
            abstain += 1
            continue
        picks.append((lid, p))
        f2 = front2(ds)
        if p["key"] in {d["key"] for d in f2}:
            on_front += 1
        # what the pick gives up against the best value available anywhere at this locus
        eff_loss.append(max(d["eff"] for d in ds) - p["eff"])
        pur_loss.append(max(d["pur"] for d in ds) - p["pur"])

    def mean(v):
        return sum(v) / len(v) if v else float("nan")

    return {
        "rule": rule, "n_loci": n, "n_decided": len(picks), "n_abstain": abstain,
        "on_front": on_front, "tie_loci": tie_loci,
        "mean_eff_forgone": mean(eff_loss), "mean_pur_forgone": mean(pur_loss),
        "picks": picks,
    }


def write_picks(path, picks):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["locus", "editor", "pam", "position", "rank"])
        for lid, p in picks:
            w.writerow([lid, p["editor"], p["pam"], p["pos"], 1])


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates")
    ap.add_argument("--gate", type=float, default=0.90,
                    help="purity gate for precision_gated (Arbab et al. report >=0.90)")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    if not os.path.exists(a.candidates):
        raise SystemExit(f"{a.candidates} not found. Run dump_candidates.py first.")
    os.makedirs(a.outdir, exist_ok=True)

    loci = load_designs(a.candidates)
    if not loci:
        raise SystemExit(f"no loci with both efficiency and purity found in {a.candidates}")
    sizes = [len(v) for v in loci.values()]
    md = ["# D6: documented single-design selection rules vs the non-dominated set\n",
          f"Source: `{os.path.basename(a.candidates)}` -- {len(loci)} loci, "
          f"{sum(sizes)} candidate designs "
          f"({min(sizes)}-{max(sizes)} per locus).\n",
          "\nAll rules read these same numbers. Only the rule differs, so nothing here "
          "depends on whose outcome model is better.\n"]

    rows = []
    for rule in RULES:
        r = analyse(loci, rule, a.gate)
        write_picks(os.path.join(a.outdir, f"picks_{rule}.csv"), r["picks"])
        rows.append(r)

        # A rule that maximizes one objective MUST land on the 2-objective front. If it
        # does not, the front is being computed wrong -- fail loudly rather than report.
        if rule in ("activity_first", "precision_first"):
            assert r["on_front"] == r["n_decided"], (
                f"{rule} produced {r['n_decided'] - r['on_front']} picks off the "
                f"non-dominated front. That is impossible if front2() is correct; the "
                f"front computation or the objective signs are wrong. Do not report "
                f"these numbers.")

        md.append(f"\n## {rule}\n")
        md.append(f"- decided at {r['n_decided']}/{r['n_loci']} loci"
                  + (f", **abstained at {r['n_abstain']}**" if r["n_abstain"] else ""))
        md.append(f"- pick lies on the non-dominated front at {r['on_front']}/"
                  f"{r['n_decided']} decided loci")
        md.append(f"- mean efficiency forgone vs the best available: "
                  f"{r['mean_eff_forgone']:.3f}")
        md.append(f"- mean purity forgone vs the best available: "
                  f"{r['mean_pur_forgone']:.3f}")
        if r["tie_loci"]:
            md.append(f"- ties on the primary objective at {r['tie_loci']} loci "
                      f"(broken deterministically; a large count means duplicate designs)")

    gated = [r for r in rows if r["rule"] == "precision_gated"][0]
    md.append("\n## What the gate cannot do\n")
    md.append(f"At the gate the paper itself reports ({a.gate:.2f}), the rule has no "
              f"answer at **{gated['n_abstain']}/{gated['n_loci']} loci** "
              f"({100.0 * gated['n_abstain'] / gated['n_loci']:.0f}%). At those loci a "
              f"user following that threshold learns only that nothing qualifies. The "
              f"non-dominated set still returns the achievable options and what each "
              f"costs, which is the difference this paper is about.")

    md.append("\n## Gate sensitivity\n")
    md.append("| gate | abstains | decided | mean efficiency forgone |")
    md.append("| --- | --- | --- | --- |")
    for g in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
        r = analyse(loci, "precision_gated", g)
        md.append(f"| {g:.2f} | {r['n_abstain']} | {r['n_decided']} | "
                  f"{r['mean_eff_forgone']:.3f} |")
    md.append("\nThe gate is a free parameter the rule gives no way to set. That is not "
              "a criticism of the threshold; it is the reason a single number cannot "
              "stand in for the trade-off.")

    md.append("\n## Before you quote these\n")
    md.append("State in the Methods that these are REIMPLEMENTATIONS of documented "
              "rules, not runs of BE-Hive: the public release predicts outcomes for a "
              "supplied sequence and exposes no recommender, so there is no tool call to "
              "make. Say that all rules were applied to one candidate set so the "
              "comparison isolates the rule. And say plainly that this is NOT an "
              "independent-model check -- that still requires BE-DICT.")

    out = os.path.join(a.outdir, "d6_rules_report.md")
    open(out, "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))
    print(f"\n[wrote picks_*.csv and d6_rules_report.md in {a.outdir}]", file=sys.stderr)


if __name__ == "__main__":
    main()
