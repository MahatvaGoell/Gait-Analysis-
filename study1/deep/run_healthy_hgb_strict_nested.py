"""Compare two HGB settings with nested LOSO and measured-only calibration."""
from __future__ import annotations

import hashlib
import pickle
from itertools import combinations
from time import perf_counter

import numpy as np
import sklearn
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import HistGradientBoostingClassifier

from common.build_dataset import OUT, ROOT
from common.evaluate import loso_splits, scores
from common.labels import CLASSES
from study1.deep.run_healthy_hgb import MODEL_SETTINGS, paired_intervals, summarize, write_csv
from study1.deep.run_healthy_hgb_version_check import array_digest
from study1.deep.tune_healthy_transition_decisions import cohort

PREFIX = ROOT / "results" / "deep_healthy_hgb_strict_nested"
SETTINGS = {
    "baseline_rate_depth": {**MODEL_SETTINGS, "learning_rate": 0.1, "max_depth": None},
    "slow_shallow": MODEL_SETTINGS,
}


def fit(X, y, train, setting):
    if set(y[train]) != set(CLASSES):
        raise ValueError(f"A class is absent in the {setting} training split")
    return HistGradientBoostingClassifier(**SETTINGS[setting]).fit(X[train], y[train])


def inner_pair(X, y, people, first, second, setting):
    train = (people != first) & (people != second)
    model = fit(X, y, train, setting)
    rows = []
    for outer, inner in ((first, second), (second, first)):
        evaluate = people == inner
        metrics = scores(y[evaluate], model.predict(X[evaluate]), CLASSES)
        rows.append({
            "outer_test_subject": outer, "inner_validation_subject": inner, "setting": setting,
            "balanced_accuracy": metrics["balanced_accuracy"] * 100, "macro_f1": metrics["macro_f1"] * 100,
        })
    return rows


def choose_setting(held_out, inner_rows, n_inner):
    rows = [row for row in inner_rows if row["outer_test_subject"] == held_out]
    validation = []
    for name in SETTINGS:
        entries = [row for row in rows if row["setting"] == name]
        if (len({row["inner_validation_subject"] for row in entries}) != n_inner
                or any(row["inner_validation_subject"] == held_out for row in entries)):
            raise ValueError(f"Incomplete or overlapping inner predictions for {held_out}")
        validation.append((np.mean([row["balanced_accuracy"] for row in entries]),
                           np.mean([row["macro_f1"] for row in entries]), name))
    ba, f1, name = max(validation)
    return {"held_out": held_out, "setting": name, "inner_balanced_accuracy_pct": ba,
            "inner_macro_f1_pct": f1, "learning_rate": SETTINGS[name]["learning_rate"],
            "max_depth": SETTINGS[name]["max_depth"]}


def outer_fold(X, y, train, test):
    return {name: fit(X, y, train, name).predict(X[test]) for name in SETTINGS}


def main():
    content = (OUT / "healthy_graphs.pkl").read_bytes()
    X, y, people, cal_count, limbs, positions = cohort(pickle.loads(content), include_sequences=True)
    subjects = sorted(set(people))
    base = {"model": "HGB", "protocol": "LOSO", "labels": "provisional",
            "dataset_sha256": hashlib.sha256(content).hexdigest(),
            "ordered_inputs_sha256": array_digest(X, y, people, limbs, positions),
            "measured_calibration_windows": cal_count, "sklearn_version": sklearn.__version__}
    start = perf_counter()
    tasks = [(a, b, setting) for a, b in combinations(subjects, 2) for setting in SETTINGS]
    folds = list(loso_splits(people))
    print(f"{len(y)} scored windows, {cal_count} reserved; {len(tasks)} distinct inner fits", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        jobs = Parallel(n_jobs=6, return_as="generator_unordered")(
            delayed(inner_pair)(X, y, people, a, b, setting) for a, b, setting in tasks
        )
        inner_rows = []
        for count, rows in enumerate(jobs, start=1):
            inner_rows.extend(rows)
            if count % 8 == 0 or count == len(tasks):
                print(f"{count}/{len(tasks)} inner fits complete ({perf_counter() - start:.1f}s)", flush=True)
        inner_rows.sort(key=lambda row: (row["outer_test_subject"], row["inner_validation_subject"], row["setting"]))
        choices = [choose_setting(s, inner_rows, len(subjects) - 1) for s, _, _ in folds]
        fold_predictions = Parallel(n_jobs=6)(
            delayed(outer_fold)(X, y, train, test) for _, train, test in folds
        )
    names = (*SETTINGS, "nested_choice")
    predictions = {name: np.full(len(y), "", dtype=y.dtype) for name in names}
    for (_, _, test), block, choice in zip(folds, fold_predictions, choices):
        for name in names:
            predictions[name][test] = block[choice["setting"] if name == "nested_choice" else name]
    summaries, by_subject, matrices = [], [], []
    for name, pred in predictions.items():
        if np.any(pred == ""):
            raise ValueError("Missing held-out predictions")
        summary, per_subject, matrix = summarize(y, pred, people, {**base, "config": name})
        summaries.append(summary)
        by_subject.extend(per_subject)
        matrices.extend(matrix)
        print(f"{name}: BA {summary['balanced_accuracy_mean']:.2f}%, "
              f"macro-F1 {summary['macro_f1_mean']:.2f}%", flush=True)
    paired_intervals(summaries, by_subject, reference="baseline_rate_depth")
    for suffix, rows in (("summary", summaries), ("per_subject", by_subject),
                         ("confusion", matrices), ("chosen", choices), ("inner_scores", inner_rows)):
        write_csv(suffix, rows, prefix=PREFIX)


if __name__ == "__main__":
    main()
