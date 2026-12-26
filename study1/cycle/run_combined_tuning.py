"""Study 1, per-gait-cycle track: nested-LOSO tuning of the combined calibration + history model.

run_cycle_combined.py reports its best result with HGB at learning rate 0.03 and depth 3. Those
settings come from task O3, which chose them by nested LOSO and then observed that seven of the eight
folds picked the same pair. Reusing them as a fixed default means the setting was informed by every
subject, including the one being held out, so the number carries a caveat and cannot go in a paper as
it stands.

This script removes the caveat. For every held-out subject the HGB settings are chosen by an inner
leave-one-subject-out over the seven training subjects only, refitted on those seven and tested once
on the held-out subject. The held-out subject takes no part in choosing. Three settings are scored on
exactly the same folds so the comparison is like for like:

    sklearn default   learning rate 0.1, depth None
    O3 default        learning rate 0.03, depth 3   (what run_cycle_combined.py reports)
    nested tuned      chosen per fold, inner LOSO on the training subjects

If the nested result matches the O3 default, the 75.5 of run_cycle_combined.py stands on its own and
the caveat in TRAINING_PLAN.md can be dropped. If it is lower, the nested number is the honest one.

Features, eligibility and scoring are taken unchanged from run_cycle_combined.py, so this runs on the
same 6,176 windows as the deep track.

Calibration is unlabelled and per band, and the device would have it before any classification, so it
is applied once over the whole set as in run_cycle_combined.py; it uses no labels and leaks none. The
calibration statistics use that band's *measured* calibration windows only; feeding gap-filled ones in
was a bug Mahatva found, and it moved features on three participants.

Which windows may be trained on
-------------------------------
The two tracks differed here and it is a real choice, not a bug. The deep track subsets its design
matrix to the scored windows before it builds the folds, so the 708 calibration windows never serve as
labelled training data. This track kept every measured window in the training fold and so trained on
about 11% more of them. Neither is leakage: in a LOSO fold the calibration walks belong to the seven
*training* participants, whose labels are known.

    --train-on scored_only   calibration walks are held out of training as well (the deep track, and
                             the default here, because it makes the paper's claim that the calibration
                             walks are unlabelled literally true)
    --train-on measured      every measured window, calibration walks included

Scoring is identical either way: measured windows outside the calibration walks. The convention is
written into the summary and into the output file names, so the two cannot overwrite each other.

Which rung of the ladder is tuned
---------------------------------
    --features combined    `+calibration+history`, the paper's reported design (the default, and the
                           only behaviour this script had before)
    --features one_cycle   the ladder's bottom rung: this cycle's 129 features, no calibration and no
                           history. The abstract compares the two, and until this existed the two
                           halves of that comparison were tuned differently -- one nested, one frozen.

Run:  python -m study1.cycle.run_combined_tuning [--train-on scored_only|measured]
                                                 [--features combined|one_cycle]
      ->  results/cycle_combined_tuning_<train_on>[_<features>]_*.csv
"""
from __future__ import annotations

import argparse
import csv
import itertools
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.evaluate import confusion, loso_splits, scores  # noqa: E402
from common.labels import CLASSES, directions  # noqa: E402
from study1.cycle.run_cycle_combined import build, eligible  # noqa: E402
from study1.cycle.run_cycle_context import calibrate  # noqa: E402

RESULTS = ROOT / "results"
GRID = {"learning_rate": [0.03, 0.1, 0.3], "max_depth": [None, 3, 6]}
SETTINGS = {
    "sklearn default": {"learning_rate": 0.1, "max_depth": None},
    "O3 default": {"learning_rate": 0.03, "max_depth": 3},
}


def hgb(learning_rate, max_depth):
    """Same estimator as MODELS["HGB_tuned"] in run_cycle_combined.py, scaler included.

    This used to drop the RobustScaler on the reasoning that a tree split is invariant to a monotone
    rescaling, citing a 0.02-point head-to-head. That figure no longer holds: measured across both
    training rules and both environments the wrapper is worth between -0.28 and +0.60 points, because
    HGB bins each feature and an affine map per feature shifts the bin edges. More to the point, the
    letter reports this script's result as the nested version of the table's `+calibration+history`
    HGB_tuned row, and with a bare model it was not the same estimator: 74.0 here against 74.6 there
    under the same rule. Matching the table is what makes that sentence true.
    """
    return make_pipeline(RobustScaler(),
                         HistGradientBoostingClassifier(class_weight="balanced", max_iter=300,
                                                        learning_rate=learning_rate, max_depth=max_depth,
                                                        random_state=0))


def inner_score(params, X, y, subjects, usable, scorable) -> float:
    """Mean balanced accuracy of an inner LOSO over the training subjects.

    Trains on measured windows and scores on measured windows outside the calibration walks, which is
    how the outer fold is scored, so the inner choice optimises the quantity that is finally reported.
    """
    ba = []
    for _, train, test in loso_splits(subjects):
        train = train[usable[train]]
        test = test[scorable[test]]
        if not len(test) or set(y[train]) != set(CLASSES):
            continue
        model = hgb(**params).fit(X[train], y[train])
        ba.append(balanced_accuracy_score(y[test], model.predict(X[test])))
    return float(np.mean(ba)) if ba else 0.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nested-LOSO tuning of the combined model.")
    parser.add_argument("--train-on", choices=("scored_only", "measured"), default="scored_only",
                        help="Whether the calibration walks may also serve as labelled training data.")
    parser.add_argument("--features", choices=("combined", "one_cycle"), default="combined",
                        help="Which rung of the design ladder to tune. `combined` is "
                             "`+calibration+history`, the paper's reported design. `one_cycle` is the "
                             "bottom rung: this cycle's 129 features, no calibration and no history.")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    with (ROOT / "datasets" / "healthy_graphs.pkl").open("rb") as fh:
        graphs = pickle.load(fh)
    dirs, _ = directions(graphs)
    graphs, dropped = eligible(graphs, dirs)
    rows = build(graphs, dirs)

    subjects = np.array([r["subject"] for r in rows])
    bands = np.array([r["band"] for r in rows])
    y = np.array([r["label"] for r in rows], dtype=object)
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
    if args.features == "combined":
        X = np.column_stack([Fc, np.where(use1, Fc - P1c, 0.0), np.where(use2, Fc - P2c, 0.0),
                             ok1.astype(float), ok2.astype(float)])
    else:
        # The abstract compares the combined design against the single-cycle one. Until this flag
        # existed the two sides of that comparison came from different protocols: the combined figure
        # was nested, the single-cycle figure was the ladder's, which shares one frozen setting over
        # all eight participants. The gap was the honest direction -- a frozen baseline flatters
        # itself -- but a comparison whose two halves are tuned differently is not a comparison.
        # This rung is the ladder's `one cycle`: raw features, no calibration, no history.
        X = F

    suffix = "" if args.features == "combined" else f"_{args.features}"
    scored = measured & ~is_cal
    trainable = scored if args.train_on == "scored_only" else measured
    print(f"limb graphs kept {len(graphs)} (dropped {dict(dropped)}); {X.shape[1]} features; "
          f"{scored.sum()} scored windows; training on {trainable.sum()} "
          f"({args.train_on})", flush=True)

    candidates = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
    pred = {name: np.empty(len(y), dtype=object) for name in list(SETTINGS) + ["nested tuned"]}
    chosen = []
    t0 = time.time()
    for held_out, train, test in loso_splits(subjects):
        train = train[trainable[train]]
        inner = Parallel(n_jobs=6)(
            delayed(inner_score)(p, X[train], y[train], subjects[train], trainable[train], scored[train])
            for p in candidates)
        best = candidates[int(np.argmax(inner))]
        chosen.append({"held_out": held_out, "train_on": args.train_on, **best, "inner_balanced_accuracy": round(max(inner) * 100, 1)})
        for name, params in list(SETTINGS.items()) + [("nested tuned", best)]:
            pred[name][test] = hgb(**params).fit(X[train], y[train]).predict(X[test])
        print(f"{held_out}: chose {best} (inner BA {max(inner) * 100:.1f})  ({time.time() - t0:.0f}s)", flush=True)

    summary = []
    for name, p in pred.items():
        per = {s: scores(y[scored & (subjects == s)], p[scored & (subjects == s)], CLASSES)
               for s in sorted(set(subjects))}
        ba = np.array([v["balanced_accuracy"] for v in per.values()])
        f1 = np.array([v["macro_f1"] for v in per.values()])
        row = {"settings": name, "train_on": args.train_on,
               "training_windows": int(trainable.sum()), "scored_windows": int(scored.sum()),
               "balanced_accuracy_mean": round(ba.mean() * 100, 1), "balanced_accuracy_sd": round(ba.std() * 100, 1),
               "macro_f1_mean": round(f1.mean() * 100, 1), "macro_f1_sd": round(f1.std() * 100, 1),
               **{k: round(v * 100, 1) for k, v in scores(y[scored], p[scored], CLASSES).items()
                  if k.startswith("recall_")}}
        summary.append(row)
        print(f"{name:16s} BA {row['balanced_accuracy_mean']:5.1f} +- {row['balanced_accuracy_sd']:4.1f}  "
              f"F1 {row['macro_f1_mean']:5.1f} +- {row['macro_f1_sd']:4.1f}  "
              f"S->L {row['recall_short_to_long']:5.1f}  L->S {row['recall_long_to_short']:5.1f}", flush=True)
        tag = f"{args.train_on}{suffix}_{name.replace(' ', '_')}"
        np.savetxt(RESULTS / f"cycle_combined_tuning_{tag}_confusion.csv", confusion(y[scored], p[scored], CLASSES),
                   fmt="%d", delimiter=",", header=",".join(CLASSES))
        with (RESULTS / f"cycle_combined_tuning_{tag}_per_subject.csv").open("w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["subject", "balanced_accuracy", "macro_f1"] + [f"recall_{c}" for c in CLASSES])
            for s, v in per.items():
                w.writerow([s, round(v["balanced_accuracy"] * 100, 1), round(v["macro_f1"] * 100, 1)] +
                           [round(v[f"recall_{c}"] * 100, 1) for c in CLASSES])

    with (RESULTS / f"cycle_combined_tuning_{args.train_on}{suffix}_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader(); w.writerows(summary)
    with (RESULTS / f"cycle_combined_tuning_{args.train_on}{suffix}_chosen.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(chosen[0]), lineterminator="\n")
        w.writeheader(); w.writerows(chosen)
    print(f"\nwrote {RESULTS / f'cycle_combined_tuning_{args.train_on}{suffix}_summary.csv'}")
