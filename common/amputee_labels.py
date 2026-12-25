"""Task O5: the reviewed label table for the amputee subjects Sub01_A and Sub02_A.

This fills in everything the recordings themselves can answer, and marks clearly the two things they
cannot answer, so that neither is filled in by guesswork.

The headline finding: the automatic walking-direction rule does not survive amputation
-------------------------------------------------------------------------------------
common/labels.py reads a walk's direction from the CoP excursion of its steps: the last five steps are
compared with the first five, and the longer ones mark the long-step half of the walk. The protocol
puts both limbs of one walk in the same direction, so the two limbs are a free check on the rule.

    healthy   the two limbs of a walk agree in 266 of 271 walks (98.2%)
    amputee   the two limbs of a walk agree in   1 of  12 walks ( 8.3%)

On the amputee recordings the two limbs almost always say the opposite thing, and most walks give no
clear evidence at all (12 of 39 walks have clear evidence from both limbs). This is what one would
expect physically: the CoP path under a prosthetic foot is set by the roll-over shape of the
prosthesis, not by how far the person stepped, so the excursion no longer tracks step length.

Because of this, walking_direction is written only where both limbs give clear evidence and agree.
Everywhere else it is left empty with the reason in direction_confidence, rather than filled with a
pooled median of two contradictory numbers. The direction of these walks has to come from the
protocol sheet, which is already open question 1 for the supervisor in TRAINING_PLAN.md.

The cheap way to fix this: the protocol alternates the direction from one walk to the next, and the
amputee recordings sit in four records (jitu_1, jitu_21, vipin_1, vipin_21). So the direction of the
first walk of each record is enough to fill in every other walk by alternation: four answers, not
eighty-four. That alternation itself held in every healthy case: 306 of 306 adjacent pairs with clear
evidence on both sides, which `common/labels.py` reports as 612 of 612 comparisons because it checks
each walk against both of its neighbours. Quote the pair count, not the comparison count. This is the
part of the protocol we have the most confidence in.

limb_role is not derivable either
---------------------------------
Nothing in this repository records which limb is amputated, nor the amputation level or side: not the
recordings, the cut tables, the review JSON files, or either manuscript. The column is written empty
and must be filled by somebody who knows the participants.

Inferring it from stance timing was tried and does not work. Amputees usually spend less time in
stance on the prosthetic side, so the shorter side looks like a candidate. Against the eight healthy
subjects as a control, the rule collapses:

    healthy   median stance ratio (shorter side / longer side) 0.778 to 0.983, median 0.956;
              the right side is the shorter one in seven of the eight subjects
    amputee   Sub01_A 0.787 (R shorter), Sub02_A 0.778 (R shorter)

Both amputee values sit inside the healthy range, and one healthy subject (Sub04_H, 0.778) is as
asymmetric as either amputee, so the measure separates nothing. The absolute stance duration does
differ, 0.74-0.99 s for the amputees against 0.42-0.58 s for the healthy subjects, but that is a
whole-person effect on both limbs and says nothing about which limb is which. No hint column is
written, because a hint this weak would be read as an answer.

What is decided here
--------------------
decision      'exclude' where there is no usable cut: the status is not cop_valley_cut, the eleven
              stances are missing or duplicated, or the signal export is absent. Otherwise 'approve'.
review_note   why a row was excluded, or what is imperfect about an approved row.

Run:  python -m common.amputee_labels   ->  datasets/amputee_review_template.csv
"""
from __future__ import annotations

import collections
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from refine_sub08_h_valleys import SUBJECTS  # noqa: E402

OUT = ROOT / "datasets"
AMPUTEE = [name for name in sorted(SUBJECTS) if name.endswith("_A")]
STEPS = ["S1", "S2", "S3", "S4", "S5", "T", "L1", "L2", "L3", "L4", "L5"]
FLIP = {"short_to_long": "long_to_short", "long_to_short": "short_to_long"}


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def excursion_ratio(steps: dict) -> float | None:
    """Median CoP excursion of the last five steps over the first five, as in common/labels.py."""
    try:
        ex = [abs(float(steps[name]["cop_at_peak"]) - float(steps[name]["cop_at_valley"])) for name in STEPS]
    except (KeyError, ValueError):
        return None
    return float(np.median(ex[6:11]) / max(np.median(ex[1:5]), 1e-9))


def evidence(ratio: float | None) -> str:
    if ratio is None:
        return "unclear"
    return "short_to_long" if ratio > 1.05 else "long_to_short" if ratio < 0.95 else "unclear"


def collect(subject: str) -> list[dict]:
    """One record per limb recording."""
    source_root, graphs_root = SUBJECTS[subject]
    stances: dict[tuple, dict] = {}
    for row in read_rows(graphs_root / "stance_segments.csv"):
        stances.setdefault((row["record"], int(row["trial"]), row["side"]), {})[row["step"]] = row

    records = []
    for cut in read_rows(graphs_root / "phase_cuts.csv"):
        key = (cut["record"], int(cut["trial"]), cut["side"])
        steps = stances.get(key, {})
        source = source_root / key[0] / f"trial_{key[1]:02d}_{key[2].lower()}_segmented.csv"

        problems, notes = [], []
        if cut["status"] != "cop_valley_cut":
            problems.append(f"cut unresolved ({cut.get('unresolved_reason', '').strip() or cut['status']})")
        if sorted(steps) != sorted(STEPS):
            problems.append(f"stances missing or duplicated ({len(steps)} of {len(STEPS)})")
        if not source.is_file():
            problems.append("signal export missing")

        if cut["status"] == "cop_valley_cut":
            try:
                gap = float(cut["rest_s"]) - float(cut["GT_start_s"])
                if gap <= 0:
                    notes.append(f"rest {abs(gap):.2f}s at or before GT start, so the GT window end is "
                                 f"synthesised (GT start kind: {cut.get('GT_start_kind', '')})")
            except ValueError:
                pass
        if any(int(s.get("fmg_estimated_samples") or 0) > 0 for s in steps.values()):
            notes.append("some stances contain estimated FMG (those windows are dropped at training time)")
        if cut.get("review_required") == "1" and cut.get("review_notes", "").strip():
            notes.append(f"cut table review note: {cut['review_notes'].strip()}")

        ratio = excursion_ratio(steps) if sorted(steps) == sorted(STEPS) else None
        records.append({
            "subject": subject, "record": key[0], "trial": key[1], "side": key[2],
            "ratio": ratio, "own_evidence": evidence(ratio),
            "problems": problems, "notes": notes,
        })
    return records


def directions(records: list[dict]) -> dict[tuple, tuple[str, str]]:
    """(direction, confidence) per walk. A direction is given only when both limbs agree."""
    by_walk: dict[tuple, dict] = collections.defaultdict(dict)
    for r in records:
        by_walk[(r["subject"], r["record"], r["trial"])][r["side"]] = r["own_evidence"]

    out = {}
    for walk, sides in by_walk.items():
        clear = {side: e for side, e in sides.items() if e != "unclear"}
        if len(sides) >= 2 and len(clear) >= 2:
            if len(set(clear.values())) == 1:
                out[walk] = (next(iter(clear.values())), "both limbs agree")
            else:
                out[walk] = ("", "limbs disagree - direction must come from the protocol sheet")
        elif len(clear) == 1:
            out[walk] = ("", f"only the {next(iter(clear))} limb gives evidence ({next(iter(clear.values()))}), "
                             "the other limb is unclear - not enough to decide")
        else:
            out[walk] = ("", "no clear CoP evidence from either limb")
    return out


def agreement_rate(subjects: list[str]) -> tuple[int, int]:
    """Walks where both limbs give clear evidence, and how many of those agree."""
    clear = agree = 0
    for subject in subjects:
        by_walk: dict[tuple, dict] = collections.defaultdict(dict)
        for r in collect(subject):
            if not r["problems"]:
                by_walk[(r["record"], r["trial"])][r["side"]] = r["own_evidence"]
        for sides in by_walk.values():
            got = [e for e in sides.values() if e != "unclear"]
            if len(sides) >= 2 and len(got) >= 2:
                clear += 1
                agree += len(set(got)) == 1
    return clear, agree


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    records = [r for subject in AMPUTEE for r in collect(subject)]
    resolved = directions(records)

    clear, agree = agreement_rate(AMPUTEE)
    print(f"walking-direction check: the two limbs of a walk agree in {agree} of {clear} walks "
          f"with clear evidence from both limbs ({agree / clear * 100:.1f}%)" if clear else "no comparable walks")
    print("  for the eight healthy subjects the same check gives 266 of 271 (98.2%)")

    rows, approved, excluded, dated = [], 0, 0, 0
    for r in sorted(records, key=lambda r: (r["subject"], r["record"], r["trial"], r["side"])):
        walk = (r["subject"], r["record"], r["trial"])
        ok = not r["problems"]
        approved += ok
        excluded += not ok
        direction, confidence = resolved[walk] if ok else ("", "")
        dated += bool(direction)
        rows.append({
            "subject": r["subject"], "record": r["record"], "trial": r["trial"], "side": r["side"],
            "decision": "approve" if ok else "exclude",
            "walking_direction": direction,
            "limb_role": "",                   # to be filled by a person; see the module docstring
            "direction_confidence": confidence,
            "cop_excursion_ratio": "" if r["ratio"] is None else round(r["ratio"], 3),
            "this_limb_evidence": r["own_evidence"],
            "review_note": "; ".join(r["problems"] + r["notes"]),
        })

    path = OUT / "amputee_review_template.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    print(f"\n{len(rows)} limb recordings: {approved} approve, {excluded} exclude")
    print(f"walking_direction filled on {dated} rows; empty on {len(rows) - dated} "
          f"(limbs disagree or no clear evidence)")
    print(f"limb_role is empty on all {len(rows)} rows and must be filled by a person")
    print(f"rows carrying a note: {sum(1 for r in rows if r['review_note'])}")
    print(f"wrote {path}")
    first = sorted({(r["subject"], r["record"]) for r in rows})
    print("\nTo fill the empty directions, the supervisor only needs the direction of the FIRST walk of")
    print("each record; the rest follow by alternation (306/306 healthy pairs):")
    for subject, record in first:
        print(f"  {subject}  {record}  trial 1: short_to_long or long_to_short?")
