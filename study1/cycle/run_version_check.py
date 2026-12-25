"""Study 1, per-gait-cycle track: is the cycle/deep gap only the scikit-learn version?

After the eligibility screens were reconciled (see run_cycle_combined.py) the two tracks score the
same 6,176 windows with the same features and the same HGB settings, yet the cycle track reads 0.3 to
1.0 points higher every time. Two causes were proposed. The RobustScaler was ruled out by a head to
head (75.46 against 75.44). The remaining difference between the two machines is the library version:
scikit-learn 1.6.1 here against 1.9.1 on the deep track.

This script runs the primary configuration only and names the versions it ran under, so the same
code can be run on both and the two numbers compared with nothing else changed. scikit-learn 1.6.1 is
the last release that supports Python 3.9, so the newer version has to run on a separate interpreter;
the data set, the features and the splits are identical either way.

Measured, the version is not the cause: 1.9.1 reads 0.3 to 0.6 points *higher* than 1.6.1, in the
wrong direction to explain a deep track that reads lower. Reading the two scripts side by side turned
up what is: the deep track subsets its design matrix to the scored windows before it makes the folds,
so the 708 calibration windows never serve as labelled training data, while this track keeps every
measured window in the training fold and so trains on about 11% more of them. Neither is wrong --
the calibration walks are unlabelled by assumption for a new user, but for the seven training
participants of a LOSO fold their labels are known and discarding them throws data away -- so the
convention has to be chosen deliberately and named in the letter. Both are therefore run here:

  train_on = measured     every measured window, calibration walks included (this track)
  train_on = scored_only  calibration walks held out of training as well (the deep track)

Scoring is identical in both: measured windows that are not part of a calibration walk.

Run:  python -m study1.cycle.run_version_check
      -> results/cycle_version_check_sklearn_<version>.csv
"""
from __future__ import annotations

import csv
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.evaluate import loso_splits, scores, within_subject_splits  # noqa: E402
from common.labels import CLASSES, directions  # noqa: E402
from study1.cycle.run_cycle_combined import build, eligible  # noqa: E402
from study1.cycle.run_cycle_context import calibrate  # noqa: E402

RESULTS = ROOT / "results"
SEED = 0

# The settings the deep track uses, which are this track's HGB_tuned.
SETTINGS = dict(class_weight="balanced", max_iter=300, learning_rate=0.03, max_depth=3, random_state=SEED)


def models() -> dict:
    """With the scaler (the cycle track) and without it (the deep track), to keep both on record."""
    return {
        "HGB_tuned_scaled": make_pipeline(RobustScaler(), HistGradientBoostingClassifier(**SETTINGS)),
        "HGB_tuned_bare": HistGradientBoostingClassifier(**SETTINGS),
    }


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    print(f"python {platform.python_version()}  scikit-learn {sklearn.__version__}  numpy {np.__version__}",
          flush=True)

    with (ROOT / "datasets" / "healthy_graphs.pkl").open("rb") as fh:
        graphs = pickle.load(fh)
    dirs, _ = directions(graphs)
    graphs, dropped = eligible(graphs, dirs)
    rows = build(graphs, dirs)

    subjects = np.array([r["subject"] for r in rows])
    bands = np.array([r["band"] for r in rows])
    trials = np.array([r["trial"] for r in rows])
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
    X = np.column_stack([Fc, np.where(use1, Fc - P1c, 0.0), np.where(use2, Fc - P2c, 0.0),
                         ok1.astype(float), ok2.astype(float)])

    scored = measured & ~is_cal
    print(f"limb graphs kept {len(graphs)}; dropped {dict(dropped)}; "
          f"{(measured & is_cal).sum()} calibration windows; {scored.sum()} scored", flush=True)

    summary = []
    for model_name, prototype in models().items():
        for train_on in ("measured", "scored_only"):
            for protocol in ("LOSO", "within-subject"):
                if model_name == "HGB_tuned_scaled" and protocol == "within-subject":
                    continue          # the scaler was already ruled out; keep the run short
                t0 = time.time()
                # The deep track builds its folds over the scored windows only, so reproduce that by
                # restricting the fold membership itself rather than just the training indices.
                keep = np.flatnonzero(measured & ~is_cal if train_on == "scored_only" else np.ones(len(y), bool))
                s_, t_ = subjects[keep], trials[keep]
                splits = loso_splits(s_) if protocol == "LOSO" else within_subject_splits(s_, t_)
                pred = np.empty(len(y), dtype=object)
                for _, train, test in splits:
                    train, test = keep[train], keep[test]
                    train = train[measured[train]]
                    model = clone(prototype)
                    model.fit(X[train], y[train])
                    pred[test] = model.predict(X[test])
                per = {s: scores(y[scored & (subjects == s)], pred[scored & (subjects == s)], CLASSES)
                       for s in sorted(set(subjects))}
                ba = np.array([v["balanced_accuracy"] for v in per.values()])
                f1 = np.array([v["macro_f1"] for v in per.values()])
                pooled = scores(y[scored], pred[scored], CLASSES)
                row = {"python": platform.python_version(), "sklearn": sklearn.__version__,
                       "numpy": np.__version__, "config": "+calibration+history", "model": model_name,
                       "train_on": train_on, "protocol": protocol,
                       "scored_windows": int(scored.sum()),
                       "training_windows_per_fold": int((measured & (
                           ~is_cal if train_on == "scored_only" else True)).sum()),
                       "balanced_accuracy_mean": round(ba.mean() * 100, 2),
                       "balanced_accuracy_sd": round(ba.std() * 100, 2),
                       "macro_f1_mean": round(f1.mean() * 100, 2), "macro_f1_sd": round(f1.std() * 100, 2),
                       **{k: round(v * 100, 1) for k, v in pooled.items() if k.startswith("recall_")},
                       **{f"ba_{s}": round(v["balanced_accuracy"] * 100, 2) for s, v in per.items()}}
                summary.append(row)
                print(f"{model_name:18s} {train_on:11s} {protocol:15s} "
                      f"BA {row['balanced_accuracy_mean']:6.2f} "
                      f"+- {row['balanced_accuracy_sd']:5.2f}  F1 {row['macro_f1_mean']:6.2f}  "
                      f"({time.time() - t0:.0f}s)", flush=True)

    tag = sklearn.__version__.replace(".", "_")
    path = RESULTS / f"cycle_version_check_sklearn_{tag}.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    print(f"\nwrote {path}")
