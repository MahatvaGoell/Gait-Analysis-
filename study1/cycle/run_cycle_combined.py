"""Study 1, per-gait-cycle track: subject calibration combined with two-window history.

This is the "Next (Ojaswi)" task of TRAINING_PLAN.md. Two gains were found separately and are
combined here for the first time:

* Calibration (run_cycle_context.py): the first two walks of each direction of every subject serve as
  an unlabelled calibration recording. Every feature is standardised with the mean and SD of that
  band's calibration windows. Calibration walks are never scored. Best so far: HGB 69.0 LOSO.
* History (run_transitions.py): the change of a window's features from the previous 1 and 2 windows of
  the same limb graph. run_cycle_context.py used the previous 1 window only; run_transitions.py used
  1 and 2 but had no calibration. Best so far: HGB 67.2 LOSO on the full window set.

Every configuration below is scored on the same windows: measured windows with the calibration walks
removed, so the numbers compare directly with results/cycle_context_summary.csv.

Base feature vector: the 128 FMG features of run_cycle.py plus the window duration (129), which is the
feature set of the paper baseline and of run_transitions.py.

Only past data enter a window's input. Before the first step the 1 s of quiet standing before the rise
is the predecessor. A predecessor containing estimated FMG contributes no change (zeros) and sets a
flag, so estimated samples never reach the model.

Which windows are eligible
--------------------------
Two screens run before the window-level one, both taken from Mahatva's study1/deep/run_healthy_hgb.py
so that the two tracks score the same set and their numbers can be compared directly:

* A limb graph is dropped whole when its quiet-standing baseline is not measured, that is when the
  rise is at sample 0, when the 0.5 s before the rise contains estimated or non-finite FMG, or when
  the baseline itself is not finite. This matters because the baseline is subtracted from every window
  of that limb graph, so one imputed baseline contaminates all twelve of its windows even where the
  windows themselves are fully measured. 37 of 627 healthy limb graphs fail this screen and they carry
  305 windows that the window-level check alone would have accepted.
* Non-finite FMG counts as estimated. run_cycle.py's resample() interpolates over non-finite samples
  silently, which would let imputed values in through the back door; folding them into the estimated
  mask stops that.

Both screens were missing from the first version of this script, which scored 6,489 windows and
reported 75.4 LOSO for the best model. With them it scores the same set as the deep track.

The order filter uses knowledge of the walking protocol, so it is reported separately.

Run:  python -m study1.cycle.run_cycle_combined   ->  results/cycle_combined_*.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.evaluate import confusion, loso_splits, scores, within_subject_splits  # noqa: E402
from common.labels import CLASSES, cycle_windows, directions, walk_order  # noqa: E402
from study1.cycle.run_cycle import features, resample  # noqa: E402
from study1.cycle.run_cycle_context import CALIBRATION_WALKS, calibrate  # noqa: E402
from study1.cycle.run_transitions import order_filter  # noqa: E402

RESULTS = ROOT / "results"
SEED = 0

# HGB settings: "fixed" is the setting used by every earlier script; "tuned" is what the nested-LOSO
# of run_tuning.py (task O3) chose on 7 of 8 held-out subjects (results/cycle_tuning_chosen.csv).
# LDA and the random forest are here because the letter's Methods says four classifiers were
# compared. They had only ever run on an older, larger cohort (results/cycle_summary.csv), so the
# sentence was not true of the cohort the tables report. Settings match what Methods describes:
# Ledoit-Wolf shrinkage for LDA, 300 trees with sqrt(d) candidates for the forest. LDA has no
# class_weight, so it is the one model in this dict that cannot be balanced; that is a property of
# the method and is worth reporting rather than hiding.
MODELS = {
    "LDA": lambda: make_pipeline(RobustScaler(),
                                 LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    "RF": lambda: make_pipeline(RobustScaler(),
                                RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                                       class_weight="balanced", random_state=SEED,
                                                       n_jobs=-1)),
    "SVM": lambda: make_pipeline(RobustScaler(), StandardScaler(),
                                 SVC(C=10, gamma="scale", class_weight="balanced",
                                     probability=True, random_state=SEED)),
    "HGB": lambda: make_pipeline(RobustScaler(),
                                 HistGradientBoostingClassifier(class_weight="balanced", max_iter=300,
                                                                random_state=SEED)),
    "HGB_tuned": lambda: make_pipeline(RobustScaler(),
                                       HistGradientBoostingClassifier(class_weight="balanced", max_iter=300,
                                                                      learning_rate=0.03, max_depth=3,
                                                                      random_state=SEED)),
}


def feature_vector(graph: dict, a: int, b: int) -> np.ndarray:
    """The 128 FMG features of the window plus its duration in seconds."""
    seg = graph["fmg"][a:b + 1] - graph["baseline"]
    return np.append(features(resample(seg), True), (b - a) / 100.0)


BASELINE_SAMPLES = 50          # the 0.5 s of quiet standing the baseline is taken from
WALK_DIRECTIONS = {"short_to_long", "long_to_short"}


def eligible(graphs: list[dict], dirs: dict) -> tuple[list[dict], dict]:
    """Drop limb graphs whose direction is ambiguous or whose standing baseline is not measured.

    Same screen as study1/deep/run_healthy_hgb.py. Non-finite FMG is folded into the estimated mask,
    because resample() would otherwise interpolate over it without leaving a trace.
    """
    kept, dropped = [], collections.Counter()
    for g in graphs:
        if dirs[(g["subject"], g["record"], g["trial"])] not in WALK_DIRECTIONS:
            dropped["ambiguous_direction"] += 1
            continue
        rise = g["rise"]
        estimated = g["estimated"] | ~np.isfinite(g["fmg"])
        if (rise < 1 or estimated[max(0, rise - BASELINE_SAMPLES):rise].any()
                or not np.isfinite(g["baseline"]).all()):
            dropped["unmeasured_baseline"] += 1
            continue
        kept.append({**g, "estimated": estimated})
    return kept, dropped


def build(graphs: list[dict], dirs: dict) -> list[dict]:
    """One row per labelled window, in walk order, carrying the two windows before it."""
    order = walk_order(graphs)
    walks = collections.defaultdict(list)
    for key, (block, walk) in order.items():
        walks[(key[0], dirs[key])].append(((block[1], walk), key))
    calibration = {key for lst in walks.values() for _, key in sorted(lst)[:CALIBRATION_WALKS]}

    rows = []
    for gi, g in enumerate(graphs):
        key = (g["subject"], g["record"], g["trial"])
        windows = cycle_windows(g, dirs[key])
        stand_a, stand_b = max(0, g["rise"] - 100), g["rise"]
        f_stand = feature_vector(g, stand_a, stand_b)
        stand_ok = not g["estimated"][stand_a:stand_b + 1].any()
        past = [(f_stand, stand_ok), (f_stand, stand_ok)]     # predecessors of the first window
        for position, (label, a, b, _) in enumerate(windows):
            measured = not g["estimated"][a:b + 1].any()
            f = feature_vector(g, a, b)
            rows.append({
                "graph": gi, "position": position, "subject": g["subject"],
                "band": f"{g['subject']}/{g['side']}", "trial": f"{key[0]}/{key[1]}#{key[2]}",
                "label": label, "calibration": key in calibration, "measured": measured,
                "f": f, "prev1": past[-1][0], "prev1_ok": past[-1][1],
                "prev2": past[-2][0], "prev2_ok": past[-2][1],
            })
            past.append((f, measured))
    return rows


# Set from --train-on in __main__. "measured" trains on every measured window of the training
# fold, calibration walks included; "scored_only" withholds the calibration walks from training
# as well as from scoring, which is the deep track's rule and makes the letter's claim that the
# calibration walks are unlabelled literally true. Both are reported so the choice is visible.
TRAIN_ON = "measured"
PREFIX = "cycle_combined"


def summarise(config, model_name, protocol, y, pred, subjects, scored):
    """Mean +- SD over subjects, pooled per-class recall, and the confusion matrix (AGENTS.md)."""
    per = {s: scores(y[scored & (subjects == s)], pred[scored & (subjects == s)], CLASSES)
           for s in sorted(set(subjects))}
    ba = np.array([v["balanced_accuracy"] for v in per.values()])
    f1 = np.array([v["macro_f1"] for v in per.values()])
    pooled = scores(y[scored], pred[scored], CLASSES)
    row = {"config": config, "model": model_name, "protocol": protocol, "train_on": TRAIN_ON,
           "balanced_accuracy_mean": round(ba.mean() * 100, 1), "balanced_accuracy_sd": round(ba.std() * 100, 1),
           "macro_f1_mean": round(f1.mean() * 100, 1), "macro_f1_sd": round(f1.std() * 100, 1),
           **{k: round(v * 100, 1) for k, v in pooled.items() if k.startswith("recall_")}}

    tag = f"{config}_{model_name}_{protocol}".replace("+", "plus_").replace(" ", "_")
    with (RESULTS / f"{PREFIX}_{tag}_per_subject.csv").open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["subject", "balanced_accuracy", "macro_f1"] + [f"recall_{c}" for c in CLASSES])
        for s, v in per.items():
            w.writerow([s, round(v["balanced_accuracy"] * 100, 1), round(v["macro_f1"] * 100, 1)] +
                       [round(v[f"recall_{c}"] * 100, 1) for c in CLASSES])
    np.savetxt(RESULTS / f"{PREFIX}_{tag}_confusion.csv", confusion(y[scored], pred[scored], CLASSES),
               fmt="%d", delimiter=",", header=",".join(CLASSES))

    print(f"{config:26s} {model_name:9s} {protocol:15s} "
          f"BA {row['balanced_accuracy_mean']:5.1f} +- {row['balanced_accuracy_sd']:4.1f}  "
          f"F1 {row['macro_f1_mean']:5.1f} +- {row['macro_f1_sd']:4.1f}  "
          f"S->L {row['recall_short_to_long']:5.1f}  L->S {row['recall_long_to_short']:5.1f}", flush=True)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-on", choices=("measured", "scored_only"), default="measured",
                    help="which windows of a training fold are labelled training data")
    args = ap.parse_args()
    TRAIN_ON = args.train_on
    PREFIX = "cycle_combined" if TRAIN_ON == "measured" else f"cycle_combined_{TRAIN_ON}"
    RESULTS.mkdir(exist_ok=True)
    with (ROOT / "datasets" / "healthy_graphs.pkl").open("rb") as fh:
        graphs = pickle.load(fh)
    dirs, _ = directions(graphs)
    graphs, dropped = eligible(graphs, dirs)
    print(f"limb graphs kept: {len(graphs)}; dropped: {dict(dropped)}", flush=True)
    rows = build(graphs, dirs)

    subjects = np.array([r["subject"] for r in rows])
    bands = np.array([r["band"] for r in rows])
    trials = np.array([r["trial"] for r in rows])
    graph_id = np.array([r["graph"] for r in rows])
    y = np.array([r["label"] for r in rows], dtype=object)
    is_cal = np.array([r["calibration"] for r in rows])
    measured = np.array([r["measured"] for r in rows])
    ok1 = np.array([r["prev1_ok"] for r in rows])
    ok2 = np.array([r["prev2_ok"] for r in rows])

    F = np.array([r["f"] for r in rows])
    P1 = np.array([r["prev1"] for r in rows])
    P2 = np.array([r["prev2"] for r in rows])

    # Calibration standardises per band using that band's calibration windows. The predecessors are
    # standardised with the statistics of the measured windows (ref_from=F) so a difference is taken
    # between two quantities on the same scale, exactly as in run_cycle_context.py.
    Fc = calibrate(F, bands, is_cal, measured)
    P1c = calibrate(P1, bands, is_cal, measured, ref_from=F)
    P2c = calibrate(P2, bands, is_cal, measured, ref_from=F)

    use1 = (ok1 & measured)[:, None]
    use2 = (ok2 & measured)[:, None]
    D1, D2 = np.where(use1, F - P1, 0.0), np.where(use2, F - P2, 0.0)
    D1c, D2c = np.where(use1, Fc - P1c, 0.0), np.where(use2, Fc - P2c, 0.0)
    flags = np.column_stack([ok1.astype(float), ok2.astype(float)])

    # Scored set: measured windows that are not part of a calibration walk.
    scored = measured & ~is_cal
    trainable = measured if TRAIN_ON == "measured" else scored
    print(f"training on {trainable.sum()} windows ({TRAIN_ON}). "
          f"{measured.sum()} measured windows of {len(y)}; {(measured & is_cal).sum()} in calibration walks "
          f"(never scored); {scored.sum()} scored. Scored windows per class:",
          {c: int(((y == c) & scored).sum()) for c in CLASSES}, flush=True)

    configs = {
        # The single-cycle baseline belongs in this script rather than in run_cycle_context.py so that
        # every row of the letter's table is measured on the same 6176 windows, which is what its
        # caption claims. run_cycle_context.py keeps an older, larger cohort.
        "one cycle":               F,                                             # neither
        "history":                 np.column_stack([F, D1, D2, flags]),           # no calibration
        "+calibration":            Fc,                                            # no history
        "+calibration+context":    np.column_stack([Fc, D1c, flags[:, :1]]),      # previous 1 only
        "+calibration+history":    np.column_stack([Fc, D1c, D2c, flags]),        # the new combination
    }

    summary = []
    # Probabilities of the combined model are kept so the order filter can run on top of it.
    proba_combined = {}
    for config, X in configs.items():
        # Iterate MODELS rather than a list of names. This line used to hardcode the three, so
        # adding LDA and the random forest to the dict silently changed nothing: the run finished,
        # wrote a summary, and the two new rows were simply absent.
        for model_name in MODELS:
            for protocol in ("LOSO", "within-subject"):
                if protocol == "within-subject" and config not in ("one cycle", "+calibration+history"):
                    continue
                t0 = time.time()
                splits = loso_splits(subjects) if protocol == "LOSO" else within_subject_splits(subjects, trials)
                pred = np.empty(len(y), dtype=object)
                proba = np.zeros((len(y), len(CLASSES)))
                for _, train, test in splits:
                    train = train[trainable[train]]           # see TRAIN_ON
                    model = MODELS[model_name]()
                    model.fit(X[train], y[train])
                    pred[test] = model.predict(X[test])
                    if hasattr(model, "predict_proba"):
                        p = model.predict_proba(X[test])
                        classes = list(model.classes_)
                        proba[test] = p[:, [classes.index(c) for c in CLASSES]]
                summary.append(summarise(config, model_name, protocol, y, pred, subjects, scored))
                print(f"    ({time.time() - t0:.0f}s)", flush=True)
                if config == "+calibration+history" and protocol == "LOSO":
                    proba_combined[model_name] = proba

    # Order filter on top of the combined model. It uses the protocol order, so it is reported apart.
    for model_name, proba in proba_combined.items():
        pred = np.empty(len(y), dtype=object)
        for gid in np.unique(graph_id):
            m = np.flatnonzero(graph_id == gid)
            pred[m] = order_filter(proba[m], measured[m])
        summary.append(summarise("+calibration+history+order", model_name, "LOSO", y, pred, subjects, scored))

    with (RESULTS / f"{PREFIX}_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    print(f"\nwrote {RESULTS / (PREFIX + '_summary.csv')}")
