"""Compare the healthy HGB reference with personalized models on held-out walks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import pickle

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from common.build_dataset import AMPUTEE, OUT, ROOT
from common.evaluate import confusion, scores, within_subject_splits
from common.labels import CLASSES
from study1.cycle.run_transitions import build
from study1.deep.run_healthy_hgb import (
    MODEL_PATH, MODEL_SETTINGS, PRIMARY, UNCALIBRATED_MODEL_PATH,
    evaluate, prepare_graphs, representations, trial_key,
)
from study1.realtime.run_realtime import calibration_trials


def uncertain_terminal_window(row, graph):
    if row["label"] == "GT":
        return graph.get("exclude_gt", False)
    # GI occupies position zero. The final stance runs into the terminal boundary.
    return graph.get("exclude_last_cycle", False) and row["position"] == len(graph["valleys"]) - 2


def cohort(graphs, subject):
    selected = [g for g in graphs if g["subject"] == subject]
    dirs = {trial_key(g): g["walking_direction"] for g in selected}
    eligible, excluded = prepare_graphs(selected, dirs)
    reserved = calibration_trials(eligible, dirs)
    candidates = build(eligible, dirs)
    supported = [r for r in candidates if not uncertain_terminal_window(r, eligible[r["graph"]])]
    rows = [r for r in supported if r["measured"]]
    if not rows:
        raise ValueError(f"{subject}: no reviewed windows have a measured baseline and signal")
    row_graphs = [eligible[row["graph"]] for row in rows]
    bands = np.array([f"{subject}/{g['side']}" for g in row_graphs])
    keys = [trial_key(g) for g in row_graphs]
    trials = np.array(["/".join(map(str, key)) for key in keys])
    cal = np.array([key in reserved for key in keys])
    if set(trials[cal]) & set(trials[~cal]):
        raise ValueError(f"{subject}: a calibration walk is also in the scoring cohort")
    features = representations(rows, bands, cal)
    X = features[PRIMARY][~cal]
    y = np.array([row["label"] for row in rows])[~cal]
    roles = np.array([g["limb_role"] for g in row_graphs])[~cal]
    subjects = np.repeat(subject, len(y))
    trials = trials[~cal]
    trial_count = len(set(trials))
    if trial_count < 2:
        raise ValueError(f"{subject}: at least two whole trials must remain after calibration")
    folds = list(within_subject_splits(subjects, trials, folds=min(5, trial_count)))
    for name, train, test in folds:
        if set(trials[train]) & set(trials[test]) or not len(test):
            raise ValueError(f"{name}: invalid whole-trial split")
        missing = set(CLASSES) - set(y[train])
        if missing:
            raise ValueError(f"{name}: missing training examples for {', '.join(sorted(missing))}")
    counts = {"reviewed_limb_graphs": len(selected), "scored_trials": len(set(trials)),
              "calibration_trials": len(reserved), "calibration_windows": int(cal.sum()),
              "excluded_baseline_graphs": excluded["unmeasured_baseline_limb_graphs"],
              "excluded_terminal_windows": len(candidates) - len(supported),
              "excluded_signal_windows": len(supported) - len(rows)}
    return X, y, roles, subjects, trials, folds, counts, features["history"][~cal]


def report(subject, y, roles, trials, predictions, counts, provenance):
    summaries, matrices = [], []
    for model, pred in predictions.items():
        for role in ["all", *sorted(set(roles))]:
            use = np.ones(len(y), dtype=bool) if role == "all" else roles == role
            base = {"subject": subject, "protocol": "within-subject-whole-trial", "model": model,
                    "limb_role": role, **provenance}
            values = scores(y[use], pred[use], CLASSES)
            summaries.append({**base, **counts, "scored_trials": len(set(trials[use])),
                              "scored_windows": int(use.sum()),
                              **{key: round(value * 100, 4) for key, value in values.items()}})
            matrices.extend({**base, "true_class": label, **dict(zip(CLASSES, class_counts))}
                            for label, class_counts in zip(CLASSES, confusion(y[use], pred[use], CLASSES)))
    return summaries, matrices


def write_csv(suffix, rows):
    path = ROOT / "results" / f"deep_amputee_hgb_{suffix}.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="Check eligibility and folds without fitting.")
    args = parser.parse_args()
    dataset = OUT / "amputee_graphs.pkl"
    if not dataset.exists():
        parser.exit(1, "Missing reviewed dataset. Build with common.build_dataset --amputee-labels first.\n")
    content = dataset.read_bytes()
    graphs = pickle.loads(content)
    prepared = {subject: cohort(graphs, subject) for subject in AMPUTEE}
    for subject, (_, y, _, _, _, folds, counts, _) in prepared.items():
        print(f"{subject}: {len(y)} eligible windows across {counts['scored_trials']} trials "
              f"in {len(folds)} folds; {counts['calibration_trials']} dedicated calibration trials.", flush=True)
    if args.preflight:
        return
    healthy = joblib.load(MODEL_PATH)
    uncalibrated = joblib.load(UNCALIBRATED_MODEL_PATH)
    if healthy["representation"] != PRIMARY:
        raise ValueError("Healthy estimator expects a different input representation")
    if (uncalibrated["representation"] != "history"
            or uncalibrated["dataset_sha256"] != healthy["dataset_sha256"]):
        raise ValueError("Uncalibrated reference must use history-only features and the same healthy dataset")
    summaries, matrices = [], []
    provenance = {"amputee_dataset_sha256": hashlib.sha256(content).hexdigest(),
                  "healthy_dataset_sha256": healthy["dataset_sha256"]}
    with threadpool_limits(limits=4):
        for subject, (X, y, roles, subjects, trials, folds, counts, X_uncalibrated) in prepared.items():
            zero_shot = uncalibrated["estimator"].predict(X_uncalibrated)
            transfer = healthy["estimator"].predict(X)
            personal = evaluate(X, y, subjects, trials, folds, "within-subject")
            predictions = {"healthy_uncalibrated": zero_shot, "healthy_calibrated": transfer,
                           "personalized": personal}
            rows, confusion_rows = report(subject, y, roles, trials, predictions, counts, provenance)
            summaries.extend(rows)
            matrices.extend(confusion_rows)
            final = HistGradientBoostingClassifier(**MODEL_SETTINGS).fit(X, y)
            joblib.dump({"estimator": final, "representation": PRIMARY, "subject": subject,
                         **provenance}, OUT / f"{subject}_hgb.joblib")
            for row in rows:
                if row["limb_role"] == "all":
                    print(f"{subject} {row['model']}: BA {row['balanced_accuracy']:.2f}%, "
                          f"macro-F1 {row['macro_f1']:.2f}%", flush=True)
    write_csv("summary", summaries)
    write_csv("confusion", matrices)


if __name__ == "__main__":
    main()
