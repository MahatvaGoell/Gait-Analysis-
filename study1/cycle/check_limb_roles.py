"""Study 1: which amputee limb is the prosthetic one, inferred from the CoP evidence rate.

The affected side for A1 and A2 is not recorded anywhere in this repository. `limb_role` exists as a
column in datasets/amputee_review_template.csv and is empty in all 84 rows, and the supervisor has
not filled it in. That blocks more than Table I: run_cross_population.py finds that re-centring on a
participant's own calibration walks helps one recording side and hurts the other by up to 20 points
of balanced accuracy, and without the roles that result cannot be interpreted.

This script asks whether the data can answer it on its own, using a rule the letter already states:

    the CoP path under a prosthetic foot follows the roll-over geometry rather than the step length

If that is true, then the CoP-excursion rule that labels a walk's direction should work on an intact
limb and fail on a prosthetic one. The rate at which each limb gives *clear* evidence is therefore a
measurement of how intact it is, and the healthy cohort supplies the reference rate for a limb that
certainly is.

"Clear" is common/labels.py's own rule, reached through labels.excursion_ratio and labels.evidence,
so this uses the same two functions the labelling itself uses rather than a reimplementation. The
healthy side is recomputed from datasets/healthy_graphs.pkl; the amputee side is read from the
review template's this_limb_evidence, because the amputee pickle carries no cop_excursion.

This is an inference, not a record, and the output says so in its own column. It should be put to
the supervisor as "we believe R is the affected side for both, for this reason" rather than treated
as confirmed.

Run:  python -m study1.cycle.check_limb_roles
Writes: results/cycle_limb_roles.csv
"""
from __future__ import annotations

import collections
import csv
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "common"))

from labels import evidence, excursion_ratio  # noqa: E402

UNCLEAR = {"unclear", "", None, "none", "no evidence"}


def rate(clear: int, total: int) -> str:
    return f"{100.0 * clear / total:.1f}" if total else ""


def healthy_rows() -> list[dict]:
    with (DATASETS / "healthy_graphs.pkl").open("rb") as fh:
        blob = pickle.load(fh)
    graphs = blob["graphs"] if isinstance(blob, dict) and "graphs" in blob else blob
    tally: dict[tuple, list[int]] = collections.defaultdict(list)
    for g in graphs:
        tally[(g["subject"], g["side"])].append(evidence(excursion_ratio(g)) not in UNCLEAR)
    out = []
    for side in ("L", "R"):
        v = [x for (subj, sd), xs in tally.items() if sd == side for x in xs]
        out.append({"population": "healthy", "subject": "all 8", "side": side,
                    "limb_recordings": len(v), "clear_cop_evidence": sum(v),
                    "percent_clear": rate(sum(v), len(v)), "inferred_role": "intact (known)"})
    return out


def amputee_rows() -> list[dict]:
    rows = list(csv.DictReader((DATASETS / "amputee_review_template.csv").open(encoding="utf-8")))
    out = []
    for subject in sorted({r["subject"] for r in rows}):
        for side in ("L", "R"):
            v = [r for r in rows if r["subject"] == subject and r["side"] == side]
            clear = [r for r in v if r["this_limb_evidence"] not in UNCLEAR]
            out.append({"population": "amputee", "subject": subject, "side": side,
                        "limb_recordings": len(v), "clear_cop_evidence": len(clear),
                        "percent_clear": rate(len(clear), len(v)), "inferred_role": ""})
    # The side with the lower rate within a participant is the candidate prosthetic limb. Only call
    # it when the two sides actually differ; a near-tie means the rule has not decided anything.
    for subject in sorted({r["subject"] for r in out}):
        pair = [r for r in out if r["subject"] == subject]
        lo, hi = sorted(pair, key=lambda r: float(r["percent_clear"]))
        gap = float(hi["percent_clear"]) - float(lo["percent_clear"])
        if gap >= 20.0:
            lo["inferred_role"] = f"prosthetic (inferred, {gap:.1f} pp below the other limb)"
            hi["inferred_role"] = "intact (inferred)"
        else:
            lo["inferred_role"] = hi["inferred_role"] = f"undecided (sides differ by {gap:.1f} pp)"
    return out


if __name__ == "__main__":
    rows = healthy_rows() + amputee_rows()
    for r in rows:
        print(f"{r['population']:8} {r['subject']:8} side {r['side']}  "
              f"{r['clear_cop_evidence']:3} of {r['limb_recordings']:3} clear "
              f"({r['percent_clear']:>5}%)  {r['inferred_role']}")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "cycle_limb_roles.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out.relative_to(ROOT)}")
