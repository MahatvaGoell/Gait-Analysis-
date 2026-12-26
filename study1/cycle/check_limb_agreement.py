"""Does the second limb of a walk agree with the first about the walking direction?

The letter's amputee-direction paragraph rests on one sentence: "Both limbs of a walk share its
direction, so the second limb independently checks the CoP-excursion rule: the limbs agree in 266 of
271 healthy walks but in 1 of 12 amputee walks". Those two figures were recorded only in the docstring
of common/amputee_labels.py and in no result file, so nothing could re-derive them and
check_letter_numbers.py could not hold them. This script produces them.

What is counted, precisely, because the denominators are easy to get wrong:

  * A walk is one (subject, record, trial). Each walk has up to two limb graphs, one per side.
  * Only walks where BOTH limbs were recorded and BOTH give clear evidence are counted. "Clear" is
    common/labels.py's own rule: the ratio of the median CoP excursion of the last five steps to the
    first five is > 1.05 (short_to_long) or < 0.95 (long_to_short); anything between is "unclear".
  * So the healthy denominator is 271 and not 296 (walks with both limbs) and not 331 (walks). The
    difference is walks where at least one limb's evidence was unclear, which cannot agree or
    disagree about anything.

The healthy side is recomputed from datasets/healthy_graphs.pkl through labels.excursion_ratio and
labels.evidence, so it uses the same two functions the labelling itself uses rather than a reimplemented
rule. The amputee side cannot be: datasets/amputee_graphs_*.pkl is post-processing and carries
walking_direction but no cop_excursion, so the per-limb evidence is read from
datasets/amputee_review_template.csv, which common/amputee_labels.py writes and which holds one
this_limb_evidence per limb.

This is a check, not a labelling step. It changes nothing and writes one file.

Run:  /usr/bin/python3 -m study1.cycle.check_limb_agreement
      -> results/cycle_limb_agreement.csv
"""
from __future__ import annotations

import collections
import csv
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT))

from labels import evidence, excursion_ratio  # noqa: E402

DATASETS = ROOT / "datasets"
RESULTS = ROOT / "results"
UNCLEAR = ("", "unclear")


def tally(per_walk: dict[tuple, dict[str, str]]) -> dict:
    """Walk counts at each stage of the filter, and how many of the clear pairs agree."""
    both = {k: v for k, v in per_walk.items() if len(v) == 2}
    clear = {k: v for k, v in both.items() if all(e not in UNCLEAR for e in v.values())}
    agree = sum(1 for v in clear.values() if len(set(v.values())) == 1)
    return {"walks": len(per_walk), "walks_with_both_limbs": len(both),
            "walks_both_limbs_clear": len(clear), "walks_limbs_agree": agree,
            "percent_agree": round(100.0 * agree / len(clear), 1) if clear else ""}


def healthy() -> dict:
    with (DATASETS / "healthy_graphs.pkl").open("rb") as fh:
        blob = pickle.load(fh)
    graphs = blob["graphs"] if isinstance(blob, dict) and "graphs" in blob else blob
    per_walk: dict[tuple, dict[str, str]] = collections.defaultdict(dict)
    for g in graphs:
        per_walk[(g["subject"], g["record"], g["trial"])][g["side"]] = evidence(excursion_ratio(g))
    return {"population": "healthy", "source": "healthy_graphs.pkl", **tally(per_walk)}


def amputee() -> dict:
    path = DATASETS / "amputee_review_template.csv"
    per_walk: dict[tuple, dict[str, str]] = collections.defaultdict(dict)
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            per_walk[(row["subject"], row["record"], row["trial"])][row["side"]] = \
                row["this_limb_evidence"]
    return {"population": "amputee", "source": "amputee_review_template.csv", **tally(per_walk)}


if __name__ == "__main__":
    rows = [healthy(), amputee()]
    for row in rows:
        print(f"{row['population']:9s} {row['walks_limbs_agree']:4d} of "
              f"{row['walks_both_limbs_clear']:4d} walks where both limbs are clear "
              f"({row['percent_agree']}%); {row['walks_with_both_limbs']} have both limbs, "
              f"{row['walks']} walks in all")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "cycle_limb_agreement.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")
