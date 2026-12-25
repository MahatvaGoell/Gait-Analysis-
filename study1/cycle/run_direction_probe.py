"""Study 1: can a walk's direction be recovered without the CoP excursion rule?

Why this exists
---------------
`common/labels.py` reads a walk's direction from the CoP excursion of its last five steps against its
first five. On the healthy subjects that rule is sound: the protocol puts both limbs of a walk in the
same direction, so the second limb is a free check, and the two limbs agree in 266 of 271 walks
(98.2%). On the two amputee subjects the same check collapses: the limbs agree in 1 of 12 walks
(8.3%), because CoP under a prosthetic foot follows the roll-over geometry of the prosthesis rather
than the length of the step. So the amputee labels cannot be made the way the healthy ones were, and
both amputee models are blocked on four answers from the supervisor: the direction of the first walk
of `jitu_1`, `jitu_21`, `vipin_1` and `vipin_21`.

This script asks whether the recordings themselves can propose those four answers, so that the
supervisor is confirming a measurement rather than recalling a protocol sheet.

The instrument
--------------
A walk is five steps of one length, a transition, then five of the other. Train a binary short/long
classifier on the steady steps of the healthy subjects, then within one walk compare the mean
P(long) of steps 2-5 against that of steps 7-11. The second block reading higher means
short-to-long. The comparison is made inside a single walk, so whatever offset a band or a subject
carries cancels, which is what makes the instrument worth trying across populations at all.

What the input actually is, and why that is the whole question
--------------------------------------------------------------
The per-cycle feature vector of this track is 128 FMG features plus the window's duration. The
duration is the interval between two CoP valleys, so it is not an FMG measurement: it is a second,
independent CoP quantity. A probe that leans on it is a step-timing probe wearing an FMG label, and
it would say nothing about whether the thigh band can carry the answer.

The run therefore repeats the whole validation three times, on the FMG features alone, on the
duration alone, and on both, and reports all three. Only the FMG-alone row supports a claim about
the band. The duration-alone row is reported because it is the control that makes the FMG row
meaningful, and because step timing may be the more trustworthy CoP quantity on a prosthetic side
even where the excursion is not.

How the probe is checked before it is believed
----------------------------------------------
* Healthy walks are held out by subject (LOSO), so a walk is never voted on by a model that saw its
  subject. Its CoP direction is the reference.
* Accuracy is reported separately for short-to-long and for long-to-short walks. A voter that had
  learned "later in the walk looks different" rather than step length would answer the same way for
  every walk and so score near chance on one of the two halves.
* The amputee answer is needed once per block of walks, not per walk, so each walk's vote is also
  carried back to the first walk of its block by flipping on even walk numbers, and the block takes
  the majority.

Then the same instrument, trained on all eight healthy subjects, votes on the four amputee blocks.

The result: it must not be used
-------------------------------
On the healthy recordings the probe reads the direction of all 312 walks correctly, in both
directions, with a median margin of 0.52 and never below 0.29. On the amputee recordings the median
margin is 0.007 and the largest is 0.058: every one of the 42 amputee walks separates less than the
weakest 5% of healthy walks. The healthy short/long boundary therefore carries no information at all
on amputee thigh FMG, and the majority directions this script prints for the four records are the
sign of a near-zero quantity, not a reading. They are written to
`cycle_direction_probe_amputee_votes.csv` so the measurement is on record, and they must not be
turned into labels.

So the four directions still have to come from the supervisor. What this run adds is that the gap is
not a missing analysis: the CoP excursion rule fails on a prosthetic foot, and the thigh FMG does not
stand in for it either, so no amount of work on the existing recordings will recover the answer. It
also sets an expectation for the cross-population section, where a healthy-trained model is applied
to these participants: the step-length classes are where it should be weakest.

Nothing downstream reads this file, and `common/labels.py` is unchanged by it.

Run:  python -m study1.cycle.run_direction_probe   ->  results/cycle_direction_probe_*.csv
"""
from __future__ import annotations

import collections
import csv
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.evaluate import loso_splits  # noqa: E402
from common.labels import cycle_windows, directions, walk_order  # noqa: E402
from study1.cycle.run_cycle_combined import eligible, feature_vector  # noqa: E402

RESULTS = ROOT / "results"
SEED = 0
FLIP = {"short_to_long": "long_to_short", "long_to_short": "short_to_long"}
BLOCK_A = {f"step{k}" for k in range(2, 6)}     # the first five steps, minus GI
BLOCK_B = {f"step{k}" for k in range(7, 12)}    # the five after the transition

# The settings task O3 chose and task O1c confirmed by nested LOSO.
SETTINGS = dict(class_weight="balanced", max_iter=300, learning_rate=0.03, max_depth=3, random_state=SEED)

# feature_vector returns the 128 FMG features followed by the window duration in seconds.
VARIANTS = {"fmg_only": slice(0, 128), "duration_only": slice(128, 129), "fmg+duration": slice(0, 129)}


def steady_windows(graphs: list[dict], dirs: dict) -> list[dict]:
    """One row per steady step. `label` is meaningful only where the direction is known."""
    rows = []
    for g in graphs:
        key = (g["subject"], g["record"], g["trial"])
        last_cycle_unreliable = bool(g.get("exclude_last_cycle", False))
        for label, a, b, position in cycle_windows(g, dirs[key]):
            if position not in BLOCK_A and position not in BLOCK_B:
                continue
            if last_cycle_unreliable and position == "step11":
                continue
            if g["estimated"][a:b + 1].any():
                continue
            rows.append({"subject": g["subject"], "record": g["record"], "trial": g["trial"],
                         "side": g["side"], "walk": key, "block": "A" if position in BLOCK_A else "B",
                         "position": position, "label": label, "f": feature_vector(g, a, b)})
    return rows


def vote(rows: list[dict], p_long: np.ndarray) -> dict[tuple, tuple[str, float, int, int]]:
    """Per walk: the direction the signal prefers, the margin, and how many windows each block had."""
    blocks: dict[tuple, dict[str, list]] = collections.defaultdict(lambda: {"A": [], "B": []})
    for row, p in zip(rows, p_long):
        blocks[row["walk"]][row["block"]].append(float(p))
    out = {}
    for walk, b in blocks.items():
        if not b["A"] or not b["B"]:
            continue
        margin = float(np.mean(b["B"]) - np.mean(b["A"]))
        out[walk] = ("short_to_long" if margin > 0 else "long_to_short", margin, len(b["A"]), len(b["B"]))
    return out


def as_first_walk(order: dict, walk: tuple, direction: str) -> str:
    """What this walk implies for the first walk of its block, assuming the protocol alternates.

    The walk index comes from common.labels.walk_order, not from the trial number: a set with one
    trial per record is ordered by the record suffix instead, and only walk_order knows which.
    """
    return direction if order[walk][1] % 2 else FLIP[direction]


def aggregate(order: dict, votes: dict) -> dict[tuple, tuple[str, int, int]]:
    """Each walk votes for the direction of the first walk of its block; the block takes the majority."""
    implied = collections.defaultdict(list)
    for walk, (guess, _, _, _) in votes.items():
        implied[order[walk][0]].append(as_first_walk(order, walk, guess))
    return {block: (collections.Counter(v).most_common(1)[0][0],
                    collections.Counter(v).get("short_to_long", 0),
                    collections.Counter(v).get("long_to_short", 0))
            for block, v in implied.items()}


def write(name: str, data: list[dict]) -> None:
    if not data:
        return
    with (RESULTS / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    print(f"wrote {RESULTS / name}")


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()

    with (ROOT / "datasets" / "healthy_graphs.pkl").open("rb") as fh:
        healthy = pickle.load(fh)
    cop_dirs, report = directions(healthy)
    order = walk_order(healthy)                      # before the screen: dropping a limb graph must
    healthy, dropped = eligible(healthy, cop_dirs)   # not renumber the walks
    rows = steady_windows(healthy, cop_dirs)
    source = {(r["subject"], r["record"], r["trial"]): r["source"] for r in report}
    subjects = np.array([r["subject"] for r in rows])
    X_all = np.array([r["f"] for r in rows])
    y = np.array([r["label"] for r in rows], dtype=object)
    print(f"healthy: {len(healthy)} limb graphs kept ({dict(dropped)}), {len(rows)} steady windows "
          f"over {len({r['walk'] for r in rows})} walks", flush=True)

    amputee_path = ROOT / "datasets" / "amputee_graphs_PLACEHOLDER_DIRECTION.pkl"
    a_rows, a_order = [], {}
    if amputee_path.exists():
        with amputee_path.open("rb") as fh:
            amputee = pickle.load(fh)
        # The direction stored in that file is a placeholder, so only the step boundaries and the FMG
        # are taken from it; every label it carries is discarded.
        placeholder = {(g["subject"], g["record"], g["trial"]): "short_to_long" for g in amputee}
        a_order = walk_order(amputee)
        amputee, a_dropped = eligible(amputee, placeholder)
        a_rows = steady_windows(amputee, placeholder)
        print(f"amputee: {len(amputee)} limb graphs kept ({dict(a_dropped)}), {len(a_rows)} steady "
              f"windows over {len({r['walk'] for r in a_rows})} walks", flush=True)
    else:
        print(f"{amputee_path.name} not found; the amputee part is skipped", flush=True)

    walk_rows, control_rows, subject_rows, block_rows, proposal_rows = [], [], [], [], []
    transfer_rows = []

    for variant, columns in VARIANTS.items():
        X = X_all[:, columns]
        print(f"\n=== {variant} ({X.shape[1]} feature{'s' if X.shape[1] > 1 else ''}) "
              f"{'=' * 40}", flush=True)

        # --- 1. Validate where the answer is known -------------------------------------------
        p_long = np.zeros(len(rows))
        for _, train, test in loso_splits(subjects):
            model = HistGradientBoostingClassifier(**SETTINGS)
            model.fit(X[train], y[train])
            p_long[test] = model.predict_proba(X[test])[:, list(model.classes_).index("long")]
        votes = vote(rows, p_long)

        agree, margins, truths = [], [], []
        for walk, (guess, margin, na, nb) in sorted(votes.items()):
            truth = cop_dirs[walk]
            agree.append(guess == truth)
            margins.append(margin)
            truths.append(truth)
            walk_rows.append({"input": variant, "subject": walk[0], "record": walk[1], "trial": walk[2],
                              "cop_direction": truth, "cop_source": source[walk],
                              "probe_direction": guess, "margin": round(margin, 4),
                              "windows_block_A": na, "windows_block_B": nb, "agrees": guess == truth})
        agree = np.array(agree)
        truths = np.array(truths)
        print(f"walk level, held out by subject: {agree.sum()}/{len(agree)} "
              f"({100 * agree.mean():.1f}%) agree with the CoP direction", flush=True)

        for subset, m in [(f"true direction {d}", truths == d) for d in FLIP] + [
                ("CoP evidence was clear",
                 np.array([source[w] == "own CoP evidence" for w in sorted(votes)]))]:
            control_rows.append({"input": variant, "subset": subset, "walks": int(m.sum()),
                                 "agree": int(agree[m].sum()),
                                 "percent": round(100 * agree[m].mean(), 1)})
            print(f"  {subset:28s} {agree[m].sum():3d}/{m.sum():3d} "
                  f"({100 * agree[m].mean():5.1f}%)", flush=True)

        walks_sorted = sorted(votes)
        for s in sorted(set(subjects)):
            m = np.array([w[0] == s for w in walks_sorted])
            subject_rows.append({"input": variant, "subject": s, "walks": int(m.sum()),
                                 "agree": int(agree[m].sum()),
                                 "percent": round(100 * agree[m].mean(), 1),
                                 "median_abs_margin": round(float(np.median(np.abs(np.array(margins)[m]))), 4)})

        # --- 2. The form the amputee answer is needed in -------------------------------------
        healthy_blocks = aggregate(order, votes)
        truth_by_block: dict = collections.defaultdict(set)
        for walk in votes:
            truth_by_block[order[walk][0]].add(as_first_walk(order, walk, cop_dirs[walk]))
        right = 0
        for block, (winner, n_stl, n_lts) in sorted(healthy_blocks.items()):
            candidates = truth_by_block[block]
            # A block whose CoP directions do not alternate perfectly has no single first-walk
            # direction, so the majority cannot be scored against one.
            truth = candidates.pop() if len(candidates) == 1 else "does_not_alternate"
            right += winner == truth
            block_rows.append({"input": variant, "block": "/".join(block), "walks": n_stl + n_lts,
                               "votes_short_to_long": n_stl, "votes_long_to_short": n_lts,
                               "probe_first_walk_direction": winner,
                               "agreement": round(max(n_stl, n_lts) / (n_stl + n_lts), 3),
                               "cop_first_walk_direction": truth, "agrees": winner == truth})
        scorable = [r for r in block_rows if r["input"] == variant
                    and r["cop_first_walk_direction"] != "does_not_alternate"]
        print(f"  block level: {right}/{len(scorable)} of the {len(scorable)} blocks whose CoP "
              f"directions alternate throughout "
              f"({len(healthy_blocks) - len(scorable)} of {len(healthy_blocks)} do not)", flush=True)

        # --- 3. Does the instrument survive the crossing to the amputee recordings? ----------
        # A direction is only worth proposing if the short/long boundary still separates anything
        # there. The margin is that separation, so the healthy margins are the yardstick: an amputee
        # margin far below the weakest healthy one means the vote is a coin flip with a bias, not a
        # reading. This check is what decides whether section 4 may be used at all.
        if a_rows:
            model = HistGradientBoostingClassifier(**SETTINGS)   # all eight healthy subjects
            model.fit(X, y)
            col = list(model.classes_).index("long")
            a_p = model.predict_proba(np.array([r["f"] for r in a_rows])[:, columns])[:, col]
            a_votes = vote(a_rows, a_p)

            h_margins = np.abs([m for _, m, _, _ in votes.values()])
            a_margins = np.abs([m for _, m, _, _ in a_votes.values()])
            floor = float(np.percentile(h_margins, 5))
            below = float(np.mean(a_margins < floor))
            transfer_rows.append({
                "input": variant,
                "healthy_walks": len(h_margins), "amputee_walks": len(a_margins),
                "healthy_median_abs_margin": round(float(np.median(h_margins)), 4),
                "healthy_p5_abs_margin": round(floor, 4),
                "amputee_median_abs_margin": round(float(np.median(a_margins)), 4),
                "amputee_max_abs_margin": round(float(a_margins.max()), 4),
                "amputee_walks_below_healthy_p5": round(100 * below, 1),
                "healthy_over_amputee_median": round(float(np.median(h_margins) / max(np.median(a_margins), 1e-12)), 1),
                "probe_transfers": bool(below < 0.5)})
            print(f"  separation: healthy |margin| median {np.median(h_margins):.3f} "
                  f"(5th pct {floor:.3f}) against amputee median {np.median(a_margins):.4f} "
                  f"(max {a_margins.max():.4f})", flush=True)
            print(f"  {100 * below:.0f}% of amputee walks fall below the weakest 5% of healthy walks: "
                  f"{'the probe does NOT transfer' if below >= 0.5 else 'the probe transfers'}",
                  flush=True)
            for block, (winner, n_stl, n_lts) in sorted(aggregate(a_order, a_votes).items()):
                margins_here = [abs(m) for w, (_, m, _, _) in a_votes.items() if a_order[w][0] == block]
                proposal_rows.append({"input": variant, "subject": block[0], "record": block[1],
                                      "walks": n_stl + n_lts, "votes_short_to_long": n_stl,
                                      "votes_long_to_short": n_lts,
                                      "majority_first_walk_direction": winner,
                                      "agreement": round(max(n_stl, n_lts) / (n_stl + n_lts), 3),
                                      "median_abs_margin": round(float(np.median(margins_here)), 4)})
                print(f"  {block[0]} {block[1]:9s} {n_stl:2d} short_to_long / {n_lts:2d} "
                      f"long_to_short -> {winner}", flush=True)

    print()
    write("cycle_direction_probe_per_walk.csv", walk_rows)
    write("cycle_direction_probe_controls.csv", control_rows)
    write("cycle_direction_probe_per_subject.csv", subject_rows)
    write("cycle_direction_probe_per_block.csv", block_rows)
    write("cycle_direction_probe_amputee_votes.csv", proposal_rows)
    write("cycle_direction_probe_transfer.csv", transfer_rows)
    print(f"({time.time() - t0:.0f}s)")
