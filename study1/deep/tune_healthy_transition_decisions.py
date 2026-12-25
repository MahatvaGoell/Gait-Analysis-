"""Tune HGB transition decisions using training participants inside each LOSO fold."""
from __future__ import annotations

import hashlib
import pickle
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from common.build_dataset import OUT, ROOT
from common.evaluate import loso_splits, scores
from common.labels import CLASSES, directions
from study1.cycle.run_transitions import build
from study1.deep.run_healthy_hgb import (
    MODEL_SETTINGS, PRIMARY, paired_intervals, prepare_graphs, representations, summarize,
    trial_key, write_csv,
)
from study1.realtime.run_realtime import calibration_trials

PREFIX = ROOT / "results" / "deep_healthy_hgb_transition_decisions"
MULTIPLIERS = (0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)
TRANSITIONS = {"short_to_long", "long_to_short"}


def choose(probabilities, classes, multiplier):
    weights = np.array([multiplier if name in TRANSITIONS else 1.0 for name in classes])
    return classes[np.argmax(probabilities * weights, axis=1)]


def validation_scores(y, predictions, people):
    results = [scores(y[people == p], predictions[people == p], CLASSES)
               for p in sorted(set(people))]
    return tuple(float(np.mean([r[key] for r in results]))
                 for key in ("balanced_accuracy", "macro_f1"))


def transition_precision(matrix):
    counts = np.array([[row[name] for name in CLASSES] for row in matrix])
    indices = [index for index, name in enumerate(CLASSES) if name in TRANSITIONS]
    n = counts[:, indices].sum()
    return float(100 * counts.diagonal()[indices].sum() / n) if n else None


def cohort(graphs, *, include_sequences=False, extra_features=None):
    dirs, _ = directions(graphs)
    graphs, _ = prepare_graphs(graphs, dirs)
    reserved = calibration_trials(graphs, dirs)
    rows = [row for row in build(graphs, dirs) if row["measured"]]
    row_graphs = [graphs[row["graph"]] for row in rows]
    cal = np.array([trial_key(g) in reserved for g in row_graphs])
    bands = np.array([f"{g['subject']}/{g['side']}" for g in row_graphs])
    y = np.array([row["label"] for row in rows])[~cal]
    subjects = np.array([g["subject"] for g in row_graphs])[~cal]
    X = representations(rows, bands, cal)[PRIMARY][~cal]
    if extra_features is not None:
        extra = extra_features(graphs, dirs, rows, bands, cal)
        X = np.column_stack((X, extra[~cal]))
    data = (X, y, subjects, int(cal.sum()))
    if not include_sequences:
        return data
    limb_keys = np.array([r["graph"] for r in rows])[~cal]
    positions = np.array([r["position"] for r in rows])[~cal]
    return (*data, limb_keys, positions)


def fit(X, y, train):
    if set(y[train]) != set(CLASSES):
        raise ValueError("A training split lacks one or more gait classes")
    return HistGradientBoostingClassifier(**MODEL_SETTINGS).fit(X[train], y[train])


def main():
    data = (OUT / "healthy_graphs.pkl").read_bytes()
    X, y, people, cal_count = cohort(pickle.loads(data))
    base = {"model": "HGB", "protocol": "LOSO", "labels": "provisional",
            "dataset_sha256": hashlib.sha256(data).hexdigest(), "calibration_windows": cal_count}
    default = np.full(len(y), "", dtype=y.dtype)
    tuned = default.copy()
    tuning = []
    rng = np.random.default_rng(0)
    with threadpool_limits(limits=4):
        for held_out, train, test in loso_splits(people):
            start = perf_counter()
            training_people = np.unique(people[train])
            if held_out in training_people or len(training_people) < 3:
                raise ValueError("Expected disjoint participants and a nonempty inner training set")
            val_people = rng.choice(training_people, 2, replace=False)
            inner = np.isin(people[train], val_people)
            validation, inner_train = train[inner], train[~inner]
            inner_model = fit(X, y, inner_train)
            prob = inner_model.predict_proba(X[validation])
            candidates = []
            for multiplier in MULTIPLIERS:
                p = choose(prob, inner_model.classes_, multiplier)
                ba, f1 = validation_scores(y[validation], p, people[validation])
                candidates.append((ba, f1, -abs(np.log(multiplier)), multiplier))
            chosen = max(candidates)[-1]
            tuning.extend({
                "outer_test_subject": held_out, "inner_validation_subjects": " ".join(sorted(val_people)),
                "inner_training_subjects": " ".join(sorted(set(people[inner_train]))),
                "transition_multiplier": multiplier, "selected": multiplier == chosen,
                "validation_balanced_accuracy_pct": ba * 100, "validation_macro_f1_pct": f1 * 100,
            } for ba, f1, _, multiplier in candidates)
            model = fit(X, y, train)
            p = model.predict_proba(X[test])
            default[test] = choose(p, model.classes_, 1.0)
            tuned[test] = choose(p, model.classes_, chosen)
            print(f"{held_out}: selected {chosen:g}x on inner validation "
                  f"({perf_counter() - start:.1f}s)", flush=True)
    if np.any(default == "") or np.any(tuned == ""):
        raise ValueError("Missing held-out predictions")
    summaries, participants, matrices = [], [], []
    for name, pred in (("standard_decision", default), ("inner_tuned_transition_decision", tuned)):
        summary, rows, matrix = summarize(y, pred, people, {**base, "config": name})
        summary["transition_precision_pct"] = transition_precision(matrix)
        summaries.append(summary)
        participants.extend(rows)
        matrices.extend(matrix)
        precision = summary["transition_precision_pct"]
        precision_text = "undefined" if precision is None else f"{precision:.2f}%"
        print(f"{name}: BA {summary['balanced_accuracy_mean']:.2f}%, "
              f"macro-F1 {summary['macro_f1_mean']:.2f}%, "
              f"transition precision {precision_text}", flush=True)
    paired_intervals(summaries, participants, reference="standard_decision")
    for name, rows in (("summary", summaries), ("per_subject", participants),
                       ("confusion", matrices), ("tuning", tuning)):
        write_csv(name, rows, prefix=PREFIX)


if __name__ == "__main__":
    main()
