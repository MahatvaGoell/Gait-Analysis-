"""Study 1, models A-I and A-II: subject-dependent gait activity classification for two amputees.

One model per participant, because one participant represents each amputation class and LOSO is
therefore not defined. Whole walks are held out in the 5-fold cross-validation of
`common.evaluate.within_subject_splits`, so no cycle of a test walk appears in training. This is the
use case of a prosthesis calibrated to its own wearer.

The walking direction is still unconfirmed, and this script does not pretend otherwise
-------------------------------------------------------------------------------------
`common/labels.py` reads the direction from the CoP excursion of the last five steps against the
first five. That rule does not survive amputation: the two limbs of a walk agree in 266 of 271
healthy walks but in only 1 of 12 amputee walks, because CoP under a prosthetic foot follows the
roll-over geometry of the prosthesis rather than the length of the step (see
`study1/cycle/run_direction_probe.py`). Four answers are outstanding: the direction of the first walk
of each of `jitu_1`, `jitu_21`, `vipin_1` and `vipin_21`.

Most of this table does not depend on those answers. Flipping the assumed direction of a record's
first walk flips the direction of every walk in it, which renames short to long, long to short and
each transition to the other, uniformly across every example. A classifier is invariant to a
consistent renaming of its classes, so balanced accuracy and macro-F1 are unchanged and only the
per-class rows exchange places. The run checks that rather than assuming it: `aligned_flipped` is the
global flip of `aligned`, and its balanced accuracy is compared against it.

That check does not come out exactly equal for the SVM, and the reason is worth recording. The
invariance is a property of the classification problem, not of every implementation of it:
`SVC` is multi-class by one-vs-one, and `classes_` is sorted alphabetically, so renaming the classes
reorders the pairwise sub-problems and changes how votes are aggregated and how ties are broken.
Measured here that is worth up to about a point. `HistGradientBoostingClassifier` fits one estimator
per class and comes out identical to the digit. The run therefore requires exact equality of the HGB
rows and allows the SVM rows a small tolerance, printing the largest deviation it saw, and stops if
either is exceeded. A deviation beyond that would mean the labels are not a global flip after all.

What does depend on the answers is whether the two records of one participant start the same way or
oppositely, which is not a global flip. Both are therefore reported: `aligned` (both records start
short-to-long) and `opposed` (the second record starts the other way).

That one the data does answer. Each record is also modelled on its own, and a single record's labels
are a global flip of themselves between the two hypotheses, so its score must come out the same under
both -- it does, to 0.0 points for every HGB row. Pooling a participant's two records, `aligned` wins
every row, by 1.1 to 17.5 points. The penalty is therefore not a property of either labelling in
isolation; it is the cost of making the two records disagree with each other, which is what `opposed`
does if the truth is `aligned`. **The two records of each participant start in the same direction.**

That leaves one bit per participant rather than four answers in total, and that bit is only the name:
it decides which block is called short, and by the invariance above it moves no number in this table.

Note that `run_direction_probe.py` cannot settle even that much. It reads the direction of all 312
healthy walks correctly but its separation collapses on the amputee recordings, so it is not what the
conclusion above rests on; the conclusion rests on label self-consistency within a participant, which
needs no cross-population transfer at all.

Windows the builder flags as partly synthesised -- a terminal window whose rest point is at or
before the last stance, or a GT start inferred from the other limb's rhythm, and in that case the last
cycle too -- are removed from training and scoring the same way a gap-filled window is. Ignoring those
flags would have scored boundaries the data set itself marks as unreliable.

Limb roles are not assigned here either. Which band sits on the residual limb is also unconfirmed, so
sides are reported as L and R and as both pooled, and the amputated/intact naming is left to be
applied once the supervisor confirms it. Nothing downstream reads this file.

Run:  python -m study1.cycle.run_amputee_models   ->  results/cycle_amputee_*.csv
"""
from __future__ import annotations

import collections
import csv
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.evaluate import confusion, scores, within_subject_splits  # noqa: E402
from common.labels import CLASSES, walk_order  # noqa: E402
from study1.cycle.run_cycle_combined import MODELS, build, eligible  # noqa: E402
from study1.cycle.run_cycle_context import calibrate  # noqa: E402

RESULTS = ROOT / "results"
FLIP = {"short_to_long": "long_to_short", "long_to_short": "short_to_long"}
DATASET = ROOT / "datasets" / "amputee_graphs_PLACEHOLDER_DIRECTION.pkl"
SVM_TOLERANCE = 2.0     # points of BA; one-vs-one tie-breaking only, see the docstring

# Hypotheses about the first walk of each record. `aligned_flipped` exists only as the self-check
# described above; it is the global flip of `aligned`.
HYPOTHESES = {
    "aligned":         {"jitu_1": "short_to_long", "jitu_21": "short_to_long",
                        "vipin_1": "short_to_long", "vipin_21": "short_to_long"},
    "opposed":         {"jitu_1": "short_to_long", "jitu_21": "long_to_short",
                        "vipin_1": "short_to_long", "vipin_21": "long_to_short"},
    "aligned_flipped": {"jitu_1": "long_to_short", "jitu_21": "long_to_short",
                        "vipin_1": "long_to_short", "vipin_21": "long_to_short"},
}


def directions_from(order: dict, first_walk: dict[str, str]) -> dict[tuple, str]:
    """Direction of every walk under one hypothesis, by alternating from the first walk of its record."""
    out = {}
    for key, (_, walk) in order.items():
        first = first_walk[key[1]]
        out[key] = first if walk % 2 else FLIP[first]
    return out


def drop_flagged_windows(rows: list[dict], graphs: list[dict]) -> int:
    """Honour the per-window reliability flags the amputee builder sets.

    `common/build_dataset.py` marks a limb recording's terminal window when the rest point is at or
    before the end of the last stance, or when the GT start was inferred from the other limb's rhythm
    rather than read from this limb's CoP, and marks the last cycle as well in the inferred case. The
    window boundary is then partly synthesised, so those windows are no more trustworthy than one
    containing gap-filled samples and are removed the same way, by clearing `measured`, which takes
    them out of both training and scoring.

    cycle_windows yields twelve windows per recording: position 0 is GI, 1..10 are steps 2..11, and
    position 11 is GT.
    """
    dropped = 0
    for row in rows:
        graph = graphs[row["graph"]]
        last_cycle = bool(graph.get("exclude_last_cycle", False))
        if not row["measured"]:
            continue
        if (row["position"] == 11 and (graph.get("exclude_gt", False) or last_cycle)) or \
           (row["position"] == 10 and last_cycle):
            row["measured"] = False
            dropped += 1
    return dropped


def design(rows: list[dict]) -> dict[str, np.ndarray]:
    """The three configurations of Model H, built on these rows."""
    bands = np.array([r["band"] for r in rows])
    is_cal = np.array([r["calibration"] for r in rows])
    measured = np.array([r["measured"] for r in rows])
    ok1 = np.array([r["prev1_ok"] for r in rows])
    ok2 = np.array([r["prev2_ok"] for r in rows])
    F = np.array([r["f"] for r in rows])
    P1 = np.array([r["prev1"] for r in rows])
    P2 = np.array([r["prev2"] for r in rows])
    Fc = calibrate(F, bands, is_cal, measured)
    P1c = calibrate(P1, bands, is_cal, measured, ref_from=F)
    P2c = calibrate(P2, bands, is_cal, measured, ref_from=F)
    use1, use2 = (ok1 & measured)[:, None], (ok2 & measured)[:, None]
    flags = np.column_stack([ok1.astype(float), ok2.astype(float)])
    return {
        "one cycle": F,
        "+history": np.column_stack([F, np.where(use1, F - P1, 0.0), np.where(use2, F - P2, 0.0), flags]),
        "+calibration+history": np.column_stack(
            [Fc, np.where(use1, Fc - P1c, 0.0), np.where(use2, Fc - P2c, 0.0), flags]),
    }


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    if not DATASET.exists():
        raise SystemExit(f"{DATASET} not found. Build it with:\n"
                         "  python -m common.build_dataset --amputee-labels "
                         "datasets/amputee_review_template.csv --confirmed-protocol <protocol.json>")
    with DATASET.open("rb") as fh:
        all_graphs = pickle.load(fh)
    order = walk_order(all_graphs)
    print(f"{len(all_graphs)} approved amputee limb graphs; records: "
          f"{sorted({g['record'] for g in all_graphs})}", flush=True)

    summary, per_fold_rows = [], []
    for hypothesis, first_walk in HYPOTHESES.items():
        dirs = directions_from(order, first_walk)
        graphs, dropped = eligible(all_graphs, dirs)
        rows = build(graphs, dirs)
        flagged = drop_flagged_windows(rows, graphs)
        configs = design(rows)

        subject_of = np.array([r["subject"] for r in rows])
        record_of = np.array([r["trial"].split("/", 1)[1].rsplit("#", 1)[0] for r in rows])
        side_of = np.array([r["band"].rsplit("/", 1)[1] for r in rows])
        trials = np.array([r["trial"] for r in rows])
        y = np.array([r["label"] for r in rows], dtype=object)
        is_cal = np.array([r["calibration"] for r in rows])
        measured = np.array([r["measured"] for r in rows])
        scored = measured & ~is_cal
        # Spell the whole accounting out. The old version of this line named only the flagged windows,
        # which made it read as though 972 - 14 = 781; the calibration walks and the unmeasured
        # windows account for the rest, and the letter repeated the wrong arithmetic from it.
        print(f"\n### {hypothesis}: {len(graphs)} limb graphs ({dict(dropped)}), "
              f"{len(y)} windows built, {flagged} dropped for a synthesised terminal window or last "
              f"cycle, {(~measured).sum()} unmeasured, {(measured & is_cal).sum()} in calibration "
              f"walks, leaving {scored.sum()} scored", flush=True)

        for subject in sorted(set(subject_of)):
            # "all" pools the participant's records; a single record is the control described above,
            # where both hypotheses label the same way and so must score the same.
            scopes = [("all", side) for side in ("L", "R", "both")]
            scopes += [(rec, "both") for rec in sorted(set(record_of[subject_of == subject]))]
            for record, side in scopes:
                pick = subject_of == subject
                if record != "all":
                    pick = pick & (record_of == record)
                if side != "both":
                    pick = pick & (side_of == side)
                if not pick.any():
                    continue
                idx = np.flatnonzero(pick)
                counts = collections.Counter(y[idx][scored[idx]])
                for config, X_all in configs.items():
                    X = X_all[idx]
                    for model_name in ("SVM", "HGB_tuned"):
                        pred = np.empty(len(idx), dtype=object)
                        done = np.zeros(len(idx), bool)
                        for fold, train, test in within_subject_splits(
                                subject_of[idx], trials[idx]):
                            train = train[measured[idx][train]]
                            model = MODELS[model_name]()
                            model.fit(X[train], y[idx][train])
                            pred[test] = model.predict(X[test])
                            done[test] = True
                            fold_scored = test[scored[idx][test]]
                            if len(fold_scored):
                                s = scores(y[idx][fold_scored], pred[fold_scored], CLASSES)
                                per_fold_rows.append({
                                    "hypothesis": hypothesis, "subject": subject,
                                    "record": record, "side": side,
                                    "config": config, "model": model_name, "fold": fold,
                                    "windows": len(fold_scored),
                                    "classes_present": len(set(y[idx][fold_scored])),
                                    "balanced_accuracy": round(s["balanced_accuracy"] * 100, 1),
                                    "macro_f1": round(s["macro_f1"] * 100, 1)})
                        assert done.all(), "a window was never in a test fold"

                        m = scored[idx]
                        folds = [r for r in per_fold_rows
                                 if (r["hypothesis"], r["subject"], r["record"], r["side"],
                                     r["config"], r["model"])
                                 == (hypothesis, subject, record, side, config, model_name)]
                        ba = np.array([r["balanced_accuracy"] for r in folds])
                        f1 = np.array([r["macro_f1"] for r in folds])
                        pooled = scores(y[idx][m], pred[m], CLASSES)
                        summary.append({
                            "hypothesis": hypothesis, "subject": subject, "record": record,
                            "side": side, "config": config, "model": model_name,
                            "scored_windows": int(m.sum()),
                            "folds_with_all_six_classes":
                                sum(r["classes_present"] == len(CLASSES) for r in folds),
                            "folds": len(folds),
                            "balanced_accuracy_mean": round(ba.mean(), 1),
                            "balanced_accuracy_sd": round(ba.std(), 1),
                            "macro_f1_mean": round(f1.mean(), 1), "macro_f1_sd": round(f1.std(), 1),
                            "pooled_balanced_accuracy": round(pooled["balanced_accuracy"] * 100, 1),
                            **{k: round(v * 100, 1) for k, v in pooled.items() if k.startswith("recall_")},
                            **{f"n_{c}": counts.get(c, 0) for c in CLASSES}})
                        if record == "all" and side == "both" and config == "+calibration+history":
                            tag = f"{hypothesis}_{subject}_{model_name}"
                            np.savetxt(RESULTS / f"cycle_amputee_{tag}_confusion.csv",
                                       confusion(y[idx][m], pred[m], CLASSES), fmt="%d",
                                       delimiter=",", header=",".join(CLASSES))
                        print(f"  {subject} {record:8s} {side:4s} {config:22s} {model_name:9s} "
                              f"BA {ba.mean():5.1f} +- {ba.std():4.1f}  "
                              f"F1 {f1.mean():5.1f} +- {f1.std():4.1f}  "
                              f"({int(m.sum())} windows)", flush=True)

    # The self-check: a global flip renames the classes and must not move balanced accuracy, exactly
    # for HGB and to within SVM_TOLERANCE for the SVM (see the one-vs-one note in the docstring).
    key = lambda r: (r["subject"], r["record"], r["side"], r["config"], r["model"])
    base = {key(r): r for r in summary if r["hypothesis"] == "aligned"}
    deviation = {"SVM": 0.0, "HGB_tuned": 0.0}
    for r in summary:
        if r["hypothesis"] != "aligned_flipped":
            continue
        d = abs(r["balanced_accuracy_mean"] - base[key(r)]["balanced_accuracy_mean"])
        deviation[r["model"]] = max(deviation[r["model"]], d)
    print(f"\nself-check: the largest change a global flip made to balanced accuracy is "
          f"{deviation['HGB_tuned']:.1f} points for HGB and {deviation['SVM']:.1f} for the SVM "
          f"(over {len(base)} rows)", flush=True)
    if deviation["HGB_tuned"] > 0.0 or deviation["SVM"] > SVM_TOLERANCE:
        raise SystemExit("a global direction flip moved balanced accuracy further than class renaming "
                         f"can explain, so the two label sets are not a global flip: {deviation}")
    print("so the assumed direction cancels, and only `aligned` against `opposed` is a real choice",
          flush=True)

    for name, data in (("cycle_amputee_summary.csv", summary),
                       ("cycle_amputee_per_fold.csv", per_fold_rows)):
        with (RESULTS / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)
        print(f"wrote {RESULTS / name}")
    print(f"({time.time() - t0:.0f}s)")
