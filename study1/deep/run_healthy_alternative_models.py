"""Compare alternative healthy gait classifiers on the shared LOSO cohort."""
from __future__ import annotations

import csv
import hashlib
import pickle
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier, __version__ as catboost_version
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

from common.build_dataset import OUT, ROOT
from common.evaluate import loso_splits
from common.labels import CLASSES
from study1.deep.run_healthy_hgb import paired_intervals, summarize, write_csv
from study1.deep.run_healthy_hgb_sequence import (
    filter_scores, has_previous, learn_transitions, select_settings,
)
from study1.deep.tune_healthy_transition_decisions import choose, cohort, transition_precision

PREFIX = ROOT / "results" / "deep_healthy_alternative_models"
REFERENCE = "inner_tuned_causal_filter"
MODELS = ("catboost", "extra_trees", "equal_vote")
CLASS_ORDER = np.asarray(sorted(CLASSES))


def catboost_model(**overrides):
    settings = dict(
        iterations=260, depth=5, learning_rate=0.07, rsm=0.70, border_count=32,
        loss_function="MultiClass", auto_class_weights="Balanced",
        random_seed=0, thread_count=4, verbose=False, allow_writing_files=False,
    )
    return CatBoostClassifier(**{**settings, **overrides})


def extra_trees_model():
    return ExtraTreesClassifier(
        n_estimators=400, class_weight="balanced", max_features="sqrt",
        min_samples_leaf=2, random_state=0, n_jobs=4,
    )


def train_models(X, y, train):
    if set(y[train]) != set(CLASS_ORDER):
        raise ValueError("A training split lacks one or more gait classes")
    cat, trees = catboost_model(), extra_trees_model()
    return {"catboost": cat.fit(X[train], y[train]),
            "extra_trees": trees.fit(X[train], y[train])}


def predict_models(models, X):
    """Align probabilities before averaging the two independent classifiers."""
    probabilities = {}
    for name, model in models.items():
        order = [list(model.classes_).index(label) for label in CLASS_ORDER]
        probabilities[name] = model.predict_proba(X)[:, order]
    probabilities["equal_vote"] = (probabilities["catboost"] + probabilities["extra_trees"]) / 2
    return probabilities


def load_reference(digest, people):
    path = ROOT / "results" / "deep_healthy_hgb_sequence_per_subject.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["config"] == REFERENCE]
    if (len(rows) != len(set(people)) or {row["subject"] for row in rows} != set(people)
            or any(row["dataset_sha256"] != digest for row in rows)
            or any(int(row["scored_windows"]) != int((people == row["subject"]).sum()) for row in rows)):
        raise ValueError("HGB reference doesn't match the current dataset and scored participants")
    return [{**row, "balanced_accuracy": float(row["balanced_accuracy"]),
             "macro_f1": float(row["macro_f1"])} for row in rows]


def main():
    content = (OUT / "healthy_graphs.pkl").read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    X, y, people, cal_count, limbs, positions = cohort(pickle.loads(content), include_sequences=True)
    reference = load_reference(digest, people)
    variants = ("standard", "tuned_pointwise", "tuned_causal")
    configs = [(model, variant) for model in MODELS for variant in variants]
    predictions = {key: np.full(len(y), "", dtype=y.dtype) for key in configs}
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
            val, inner = train[mask], train[~mask]
            val_models = train_models(X, y, inner)
            val_prob = predict_models(val_models, X[val])
            val_adjacent = has_previous(limbs[val], positions[val])
            inner_matrix = learn_transitions(y[inner], limbs[inner], positions[inner], CLASS_ORDER)
            settings = {}
            for name, prob in val_prob.items():
                pointwise, causal, candidates = select_settings(
                    prob, CLASS_ORDER, y[val], people[val], val_adjacent, inner_matrix,
                )
                settings[name] = ((0.0, 1.0), pointwise, causal)
                for flag, key in (("tuned_pointwise", pointwise), ("tuned_causal", causal)):
                    ba, f1 = candidates[key]
                    tuning.append({
                        "outer_test_subject": held_out, "inner_validation_subjects": " ".join(sorted(val_people)),
                        "inner_training_subjects": " ".join(sorted(set(people[inner]))),
                        "model": name, "variant": flag, "prior_strength": key[0],
                        "transition_multiplier": key[1], "validation_balanced_accuracy_pct": 100 * ba,
                        "validation_macro_f1_pct": 100 * f1,
                    })
            outer_models = train_models(X, y, train)
            test_prob = predict_models(outer_models, X[test])
            outer_matrix = learn_transitions(y[train], limbs[train], positions[train], CLASS_ORDER)
            test_adjacent = has_previous(limbs[test], positions[test])
            for name, prob in test_prob.items():
                for variant, (strength, multiplier) in zip(variants, settings[name]):
                    posterior = filter_scores(prob, test_adjacent, outer_matrix, strength)
                    predictions[name, variant][test] = choose(posterior, CLASS_ORDER, multiplier)
            print(f"{held_out}: completed CatBoost, Extra Trees and their vote "
                  f"({perf_counter() - start:.1f}s)", flush=True)
    base = {"protocol": "LOSO", "labels": "provisional", "dataset_sha256": digest,
            "calibration_windows": cal_count, "seed": 0,
            "catboost_version": catboost_version, "sklearn_version": sklearn_version}
    summaries, subjects, matrices = [], [], []
    for (model, variant), pred in predictions.items():
        if np.any(pred == ""):
            raise ValueError("Missing held-out predictions")
        info = {**base, "model": model, "config": f"{model}_{variant}", "decision": variant}
        summary, participants, matrix = summarize(y, pred, people, info)
        summary["transition_precision_pct"] = transition_precision(matrix)
        summary["overall_accuracy_pct"] = 100 * float(np.mean(pred == y))
        summaries.append(summary)
        subjects.extend(participants)
        matrices.extend(matrix)
        print(f"{info['config']}: BA {summary['balanced_accuracy_mean']:.2f}%, "
              f"macro-F1 {summary['macro_f1_mean']:.2f}%", flush=True)
    paired_intervals(summaries, [*subjects, *reference], reference=REFERENCE)
    for suffix, rows in (("summary", summaries), ("per_subject", subjects),
                         ("confusion", matrices), ("tuning", tuning)):
        write_csv(suffix, rows, prefix=PREFIX)


if __name__ == "__main__":
    main()
