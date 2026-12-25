"""Evaluate FMG activity and cadence changes on the fixed healthy LOSO cohort."""
from __future__ import annotations

import argparse
import csv
import hashlib
import pickle
from itertools import product
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from common.build_dataset import OUT, ROOT
from common.evaluate import confusion, loso_splits
from common.labels import CLASSES, cycle_windows
from study1.cycle.run_cycle import resample
from study1.deep.run_healthy_hgb import MODEL_SETTINGS, paired_intervals, summarize, write_csv
from study1.deep.tune_healthy_transition_decisions import (
    cohort, fit, transition_precision, trial_key, validation_scores,
)

PREFIX = ROOT / "results" / "deep_healthy_hgb_activity"
PRIOR = ROOT / "results" / "deep_healthy_hgb_transition_decisions"
DIRECTIONS = ("short_to_long", "long_to_short")
WEIGHTS = (0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
STANDARD = "activity_standard"
TUNED = "activity_transition_tuned"
GUARDED = "activity_precision_guarded"
REFERENCE = "prior_transition_tuned"
BOUNDARIES = ("GI", "GT")
FEATURE_BLOCK = 129
ACTIVITY_COLUMNS = 34


class SeparateGaitClassifiers:
    """Detect walking boundaries separately from the four walking classes."""

    def fit(self, X, y):
        if set(y) != set(CLASSES):
            raise ValueError("A training split lacks one or more gait classes")
        self.classes_ = np.asarray(sorted(CLASSES))
        self.base_width = X.shape[1] - ACTIVITY_COLUMNS
        if self.base_width != 3 * FEATURE_BLOCK + 2:
            raise ValueError("Unexpected cycle and history feature layout")
        # Restrict the walking classifier to statistical features, cadence, flags
        # and activity contrasts. Keep the original feature set for boundaries.
        history_start = 2 * FEATURE_BLOCK + 1
        self.walk_columns = np.r_[
            0:48, FEATURE_BLOCK - 1:FEATURE_BLOCK,
            FEATURE_BLOCK:FEATURE_BLOCK + 48, 2 * FEATURE_BLOCK - 1:2 * FEATURE_BLOCK + 1,
            history_start:history_start + 48, self.base_width - 2:X.shape[1],
        ]
        is_walk = ~np.isin(y, BOUNDARIES)
        collapsed = np.where(is_walk, "walking", y)
        self.boundary = HistGradientBoostingClassifier(**{**MODEL_SETTINGS, "max_iter": 120})
        self.walking = HistGradientBoostingClassifier(**{**MODEL_SETTINGS, "max_iter": 240})
        self.boundary.fit(X[:, :self.base_width], collapsed)
        self.walking.fit(X[is_walk][:, self.walk_columns], y[is_walk])
        return self

    def predict_proba(self, X):
        boundary = self.boundary.predict_proba(X[:, :self.base_width])
        cadence = self.walking.predict_proba(X[:, self.walk_columns])
        outer = {c: boundary[:, i] for i, c in enumerate(self.boundary.classes_)}
        walking = {c: cadence[:, i] for i, c in enumerate(self.walking.classes_)}
        return np.column_stack([outer[c] if c in BOUNDARIES else outer["walking"] * walking[c]
                                for c in self.classes_])


def cycle_descriptor(graph, start, end):
    """Eight channel activity change and timing within one measured FMG window."""
    curve = resample(graph["fmg"][start:end + 1] - graph["baseline"])
    power = curve ** 2
    log_rms = np.log1p(np.sqrt(power.mean(axis=0)))
    halves = [np.log1p(np.sqrt(part.mean(axis=0))) for part in np.split(power, 2)]
    changes = np.abs(np.diff(curve, axis=0))
    centroid = (np.linspace(0, 1, len(changes)) @ changes) / (changes.sum(axis=0) + 1e-6)
    centered = curve - curve.mean(axis=0)
    shape = centered / (np.linalg.norm(centered, axis=0) + 1e-6)
    duration = max((end - start) / 100.0, 0.01)
    return halves[1] - halves[0], centroid, log_rms, shape, np.log(duration)


def activity_features(graphs, dirs, rows, bands, calibration):
    """Contrast each cycle with up to two preceding measured cycles in that limb."""
    windows = [cycle_windows(graph, dirs[trial_key(graph)]) for graph in graphs]
    descriptors = {}
    output = []
    for row in rows:
        graph_id, position = row["graph"], row["position"]
        _, a, b, _ = windows[graph_id][position]
        asymmetry, centroid, rms, shape, log_duration = cycle_descriptor(graphs[graph_id], a, b)
        past = [descriptors[graph_id, k] for k in (position - 2, position - 1)
                if (graph_id, k) in descriptors]
        if past:
            prior_rms, prior_shape, prior_duration = (np.mean(values, axis=0) for values in zip(*past))
            rms_change = rms - prior_rms
            shape_change = np.linalg.norm(shape - prior_shape, axis=0)
            cadence_change = log_duration - prior_duration
        else:
            rms_change = shape_change = np.zeros(8)
            cadence_change = 0.0
        descriptors[graph_id, position] = rms, shape, log_duration
        output.append(np.r_[asymmetry, centroid, rms_change, shape_change,
                            cadence_change, abs(cadence_change)])
    values = np.array(output)
    for band in sorted(set(bands)):
        use = bands == band
        sample = values[use & calibration]
        if len(sample) < 10:
            raise ValueError(f"Insufficient measured calibration windows for {band}")
        values[use] = (values[use] - sample.mean(axis=0)) / (sample.std(axis=0) + 1e-6)
    return values


def predict(prob, classes, weights):
    adjusted = prob.copy()
    for name, weight in zip(DIRECTIONS, weights):
        adjusted[:, np.flatnonzero(classes == name)[0]] *= weight
    return classes[adjusted.argmax(axis=1)]


def precision(y, pred):
    matrix = confusion(y, pred, CLASSES)
    ids = [CLASSES.index(name) for name in DIRECTIONS]
    n = matrix[:, ids].sum()
    return float(matrix.diagonal()[ids].sum() / n) if n else 0.0


def tune(prob, classes, y, people):
    candidates = {}
    for setting in product(WEIGHTS, repeat=2):
        pred = predict(prob, classes, setting)
        ba, f1 = validation_scores(y, pred, people)
        candidates[setting] = ba, f1, precision(y, pred)
    _, base_f1, base_precision = candidates[(1.0, 1.0)]
    allowed = [k for k, (_, f1, prec) in candidates.items()
               if f1 >= base_f1 - 0.01 and prec >= 0.90 * base_precision]

    def rank(key):
        return (*candidates[key], -sum(abs(np.log(w)) for w in key))

    return max(candidates, key=rank), max(allowed, key=rank), candidates


def load_reference(digest, people):
    path = PRIOR.with_name(f"{PRIOR.name}_per_subject.csv")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle)
                if row["config"] == "inner_tuned_transition_decision"]
    if (len(rows) != len(set(people)) or {row["subject"] for row in rows} != set(people)
            or any(row["dataset_sha256"] != digest for row in rows)
            or any(int(row["scored_windows"]) != int((people == row["subject"]).sum()) for row in rows)):
        raise ValueError("Historical reference does not match the healthy cohort")
    return [{**row, "config": REFERENCE, "balanced_accuracy": float(row["balanced_accuracy"]),
             "macro_f1": float(row["macro_f1"])} for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--separate-boundaries", action="store_true",
                        help="Fit separate classifiers for boundaries and walking subtypes.")
    args = parser.parse_args()
    if args.separate_boundaries:
        prefix = PREFIX.with_name("deep_healthy_hgb_separate_gait")
        model_name = "HGB_separate_boundaries"

        def fit_model(X, y, train):
            return SeparateGaitClassifiers().fit(X[train], y[train])
    else:
        prefix = PREFIX
        model_name = "HGB"
        fit_model = fit
    content = (OUT / "healthy_graphs.pkl").read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    X, y, people, calibration_count = cohort(pickle.loads(content), extra_features=activity_features)
    reference = load_reference(digest, people)
    base = {"model": model_name, "protocol": "LOSO", "labels": "provisional",
            "dataset_sha256": digest, "calibration_windows": calibration_count}
    names = (STANDARD, TUNED, GUARDED)
    predictions = {name: np.full(len(y), "", dtype=y.dtype) for name in names}
    tuning = []
    rng = np.random.default_rng(0)
    with threadpool_limits(limits=4):
        for held_out, train, test in loso_splits(people):
            start = perf_counter()
            train_people = np.unique(people[train])
            if held_out in train_people or len(train_people) < 3:
                raise ValueError("Expected disjoint participants and enough inner training subjects")
            val_people = rng.choice(train_people, 2, replace=False)
            mask = np.isin(people[train], val_people)
            val, inner_train = train[mask], train[~mask]
            model = fit_model(X, y, inner_train)
            tuned, guarded, candidates = tune(model.predict_proba(X[val]), model.classes_, y[val], people[val])
            tuning.extend({
                "outer_test_subject": held_out, "inner_validation_subjects": " ".join(sorted(val_people)),
                "short_to_long_multiplier": key[0], "long_to_short_multiplier": key[1],
                "selected_tuned": key == tuned, "selected_guarded": key == guarded,
                "validation_balanced_accuracy_pct": ba * 100, "validation_macro_f1_pct": f1 * 100,
                "validation_transition_precision_pct": prec * 100,
            } for key, (ba, f1, prec) in candidates.items())
            model = fit_model(X, y, train)
            prob = model.predict_proba(X[test])
            for name, setting in zip(names, ((1.0, 1.0), tuned, guarded)):
                predictions[name][test] = predict(prob, model.classes_, setting)
            print(f"{held_out}: transition weights {tuned}; precision guard {guarded} "
                  f"({perf_counter() - start:.1f}s)", flush=True)
    summaries, subjects, matrices = [], [], []
    for name, pred in predictions.items():
        if np.any(pred == ""):
            raise ValueError("Missing held-out predictions")
        summary, per_subject, matrix = summarize(y, pred, people, {**base, "config": name})
        summary["transition_precision_pct"] = transition_precision(matrix)
        summary["overall_accuracy_pct"] = 100 * float(np.mean(y == pred))
        summaries.append(summary)
        subjects.extend(per_subject)
        matrices.extend(matrix)
        print(f"{name}: BA {summary['balanced_accuracy_mean']:.2f}%, "
              f"macro-F1 {summary['macro_f1_mean']:.2f}%, "
              f"transition precision {summary['transition_precision_pct']}%", flush=True)
    paired_intervals(summaries, [*subjects, *reference], reference=REFERENCE)
    for suffix, rows in (("summary", summaries), ("per_subject", subjects), ("confusion", matrices),
                         ("tuning", tuning)):
        write_csv(suffix, rows, prefix=prefix)


if __name__ == "__main__":
    main()
