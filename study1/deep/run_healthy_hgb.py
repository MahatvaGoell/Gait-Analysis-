"""Train and evaluate the healthy HGB reference for the transfer experiments.

Run from the repository root: python -m study1.deep.run_healthy_hgb
The final estimator is stored locally in datasets/. Results contain only metrics.
Evaluation uses provisional labels and CoP-referenced segmentation, as in the
existing per-cycle experiments. Each model feature comes from FMG or cycle duration.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import pickle
from collections import Counter
from time import perf_counter

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from common.build_dataset import OUT, ROOT
from common.evaluate import confusion, loso_splits, scores, within_subject_splits
from common.labels import CLASSES, directions
from study1.cycle.run_transitions import build, history
from study1.realtime.run_realtime import calibration_trials

CONFIGS = ("current", "calibration", "history", "calibration_and_history")
PRIMARY = CONFIGS[-1]
MODEL_SETTINGS = {
    "learning_rate": 0.03, "max_depth": 3, "max_iter": 300,
    "class_weight": "balanced", "early_stopping": False, "random_state": 0,
}
METRICS = ("balanced_accuracy", "macro_f1")
WALK_DIRECTIONS = {"short_to_long", "long_to_short"}
PREFIX = ROOT / "results" / "deep_healthy_hgb"
MODEL_PATH = OUT / "healthy_hgb.joblib"
UNCALIBRATED_MODEL_PATH = OUT / "healthy_hgb_uncalibrated.joblib"


def trial_key(graph):
    return graph["subject"], graph["record"], graph["trial"]


def prepare_graphs(graphs, dirs=None):
    """Screen label eligibility and measured standing baselines before feature extraction."""
    accepted, excluded = [], Counter()
    for graph in graphs:
        if dirs is not None and dirs[trial_key(graph)] not in WALK_DIRECTIONS:
            excluded["ambiguous_direction_limb_graphs"] += 1
            continue
        rise = graph["rise"]
        estimated = graph["estimated"] | ~np.isfinite(graph["fmg"])
        if (rise < 1 or estimated[max(0, rise - 50):rise].any()
                or not np.isfinite(graph["baseline"]).all()):
            excluded["unmeasured_baseline_limb_graphs"] += 1
            continue
        accepted.append({**graph, "estimated": estimated})
    return accepted, excluded


def representations(rows, bands, calibration):
    """Fit band statistics on designated calibration walks only.

    History encodes the current-minus-previous FMG features and a validity flag.
    For calibrated history, the band mean cancels from the difference.
    """
    current = np.stack([row["f"] for row in rows])
    with_history = history(rows)
    width = current.shape[1]
    calibrated = np.empty_like(current)
    calibrated_history = with_history.copy()
    for band in sorted(set(bands)):
        use = bands == band
        reference = current[use & calibration]
        if len(reference) < 10:
            raise ValueError(f"Fewer than 10 measured calibration windows for {band}")
        scale = reference.std(axis=0) + 1e-6
        calibrated[use] = (current[use] - reference.mean(axis=0)) / scale
        calibrated_history[use, :width] = calibrated[use]
        calibrated_history[use, width:2 * width] /= scale
        calibrated_history[use, 2 * width + 1:3 * width + 1] /= scale
    return dict(zip(CONFIGS, (current, calibrated, with_history, calibrated_history)))


def evaluate(X, y, subjects, trials, folds, protocol):
    predictions = np.full(len(y), "", dtype=y.dtype)
    for fold, train, test in folds:
        if not len(test):
            continue
        if (set(trials[train]) & set(trials[test])) or np.any(predictions[test] != ""):
            raise ValueError(f"Overlapping trial or prediction indices in {protocol} {fold}")
        if protocol == "LOSO" and (set(subjects[train]) & set(subjects[test])):
            raise ValueError(f"Held-out participant in training fold {fold}")
        if set(y[train]) != set(CLASSES):
            raise ValueError(f"A gait class has no training examples in {protocol} {fold}")
        model = HistGradientBoostingClassifier(**MODEL_SETTINGS).fit(X[train], y[train])
        predictions[test] = model.predict(X[test])
    if np.any(predictions == ""):
        raise ValueError(f"Missing held-out predictions for {protocol}")
    return predictions


def summarize(y, pred, subjects, config):
    per_subject = []
    for subject in sorted(set(subjects)):
        use = subjects == subject
        values = scores(y[use], pred[use], CLASSES)
        per_subject.append({**config, "subject": subject, "scored_windows": int(use.sum()),
                            **{key: value * 100 for key, value in values.items()}})
    summary = {**config, "scored_subjects": len(per_subject), "scored_windows": len(y)}
    for metric in METRICS:
        values = [row[metric] for row in per_subject]
        summary.update({f"{metric}_mean": np.mean(values), f"{metric}_sd": np.std(values)})
    pooled = scores(y, pred, CLASSES)
    summary.update({key: value * 100 for key, value in pooled.items() if key.startswith("recall_")})
    cm = [{**config, "true_class": label, **dict(zip(CLASSES, counts))}
          for label, counts in zip(CLASSES, confusion(y, pred, CLASSES))]
    return summary, per_subject, cm


def paired_intervals(summaries, per_subject, reference="current"):
    """Bootstrap paired changes over participants on identical LOSO windows."""
    loso = [row for row in per_subject if row["protocol"] == "LOSO"]
    subjects = sorted({row["subject"] for row in loso})
    draws = np.random.default_rng(0).integers(len(subjects), size=(10_000, len(subjects)))
    index = {(row["config"], row["subject"]): row for row in loso}
    for summary in summaries:
        if summary["protocol"] != "LOSO":
            continue
        for metric in METRICS:
            delta = np.array([index[summary["config"], s][metric] - index[reference, s][metric]
                              for s in subjects])
            low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
            summary.update({f"{metric}_change_pp": delta.mean(), f"{metric}_ci_low_pp": low,
                            f"{metric}_ci_high_pp": high})


def write_csv(suffix, rows, prefix=PREFIX):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    path = prefix.with_name(f"{prefix.name}_{suffix}.csv")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: round(value, 4) if isinstance(value, (float, np.floating))
                             else value for key, value in row.items()})


def export_reference(path, representation, X, y, subjects, dataset_sha256):
    model = HistGradientBoostingClassifier(**MODEL_SETTINGS).fit(X, y)
    joblib.dump({"estimator": model, "representation": representation, "dataset_sha256": dataset_sha256,
                 "classes": list(model.classes_), "training_subjects": sorted(set(subjects)),
                 "training_windows": len(y), "sklearn_version": sklearn.__version__}, path)
    saved = joblib.load(path)["estimator"]
    np.testing.assert_array_equal(model.predict(X[:32]), saved.predict(X[:32]))
    print(f"Saved healthy transfer estimator to {path.relative_to(ROOT)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-uncalibrated-reference", action="store_true",
                        help="Fit the healthy history-only transfer model without rerunning evaluation.")
    args = parser.parse_args()
    content = (OUT / "healthy_graphs.pkl").read_bytes()
    source = pickle.loads(content)
    dirs, _ = directions(source)
    graphs, excluded = prepare_graphs(source, dirs)
    reserved = calibration_trials(graphs, dirs)
    candidates = build(graphs, dirs)
    rows = [row for row in candidates if row["measured"]]
    row_graphs = [graphs[row["graph"]] for row in rows]
    subjects = np.array([g["subject"] for g in row_graphs])
    bands = np.array([f"{g['subject']}/{g['side']}" for g in row_graphs])
    keys = [trial_key(g) for g in row_graphs]
    trials = np.array(["/".join(map(str, key)) for key in keys])
    calibration = np.array([key in reserved for key in keys])
    scored = ~calibration
    full_y = np.array([row["label"] for row in rows])
    y, scored_subjects, scored_trials = full_y[scored], subjects[scored], trials[scored]
    dataset_sha256 = hashlib.sha256(content).hexdigest()
    metadata = {
        "model": "HGB", "dataset_sha256": dataset_sha256, "labels": "provisional",
        "calibration_walks": len(reserved), "calibration_windows": int(calibration.sum()),
        "dropped_imputed_or_nonfinite_windows": len(candidates) - len(rows),
        "ambiguous_direction_limb_graphs": excluded["ambiguous_direction_limb_graphs"],
        "unmeasured_baseline_limb_graphs": excluded["unmeasured_baseline_limb_graphs"],
        "scored_trials": len(set(scored_trials)), "sklearn_version": sklearn.__version__,
    }
    print(f"{len(y)} scored windows on {len(set(scored_trials))} trials; "
          f"{calibration.sum()} measured calibration windows reserved.", flush=True)
    if set(trials[calibration]) & set(scored_trials):
        raise ValueError("Calibration walks overlap with scored walks")
    inputs = representations(rows, bands, calibration)
    if args.export_uncalibrated_reference:
        with threadpool_limits(limits=4):
            export_reference(UNCALIBRATED_MODEL_PATH, "history", inputs["history"][scored], y,
                             scored_subjects, dataset_sha256)
        return
    summaries, participants, matrices = [], [], []
    loso = list(loso_splits(scored_subjects))
    within = list(within_subject_splits(scored_subjects, scored_trials))
    with threadpool_limits(limits=4):
        for protocol, name, folds in [
            ("LOSO", PRIMARY, loso),
            ("LOSO", CONFIGS[0], loso),
            ("LOSO", CONFIGS[1], loso),
            ("LOSO", CONFIGS[2], loso),
            ("within-subject", PRIMARY, within),
        ]:
            start = perf_counter()
            pred = evaluate(inputs[name][scored], y, scored_subjects, scored_trials, folds, protocol)
            config = {"protocol": protocol, "config": name, **metadata}
            summary, per_subject, matrix = summarize(y, pred, scored_subjects, config)
            summaries.append(summary)
            participants.extend(per_subject)
            matrices.extend(matrix)
            print(f"{protocol} {name}: BA {summary['balanced_accuracy_mean']:.2f}%, "
                  f"macro-F1 {summary['macro_f1_mean']:.2f}% ({perf_counter() - start:.1f}s)", flush=True)
        export_reference(MODEL_PATH, PRIMARY, inputs[PRIMARY][scored], y, scored_subjects, dataset_sha256)
    paired_intervals(summaries, participants)
    write_csv("summary", summaries)
    write_csv("per_subject", participants)
    write_csv("confusion", matrices)


if __name__ == "__main__":
    main()
