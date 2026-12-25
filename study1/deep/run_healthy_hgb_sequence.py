"""Test a causal posterior filter learned from training walks in nested LOSO splits."""
from __future__ import annotations

import hashlib
import pickle
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from common.build_dataset import OUT, ROOT
from common.evaluate import loso_splits
from study1.deep.run_healthy_hgb import paired_intervals, summarize, write_csv
from study1.deep.tune_healthy_transition_decisions import (
    MULTIPLIERS, choose, cohort, fit, transition_precision, validation_scores,
)

PREFIX = ROOT / "results" / "deep_healthy_hgb_sequence"
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
SEQUENCE_MULTIPLIERS = (*MULTIPLIERS, 5.0, 6.0, 8.0, 10.0)


def has_previous(limbs, positions):
    # Use cycle numbers only to identify a gap in available predictions.
    return np.r_[False, (limbs[1:] == limbs[:-1]) & (np.diff(positions) == 1)]


def learn_transitions(y, limbs, positions, classes):
    """Count adjacent observed states in training data, with Laplace smoothing."""
    ids = {name: index for index, name in enumerate(classes)}
    labels = np.array([ids[name] for name in y], dtype=int)
    adjacent = has_previous(limbs, positions)[1:]
    counts = np.ones((len(classes), len(classes)))
    np.add.at(counts, (labels[:-1][adjacent], labels[1:][adjacent]), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def filter_scores(prob, adjacent, transitions, strength):
    """Update each state's probability using current FMG and the previous posterior."""
    if strength == 0:
        return prob
    out = prob.copy()
    for index, carry in enumerate(adjacent):
        if carry:
            prior = out[index - 1] @ transitions
            weighted = prob[index] * prior ** strength
            out[index] = weighted / weighted.sum()
    return out


def select_settings(prob, classes, y, people, adjacent, transitions):
    candidates = {}
    for strength in STRENGTHS:
        posterior = filter_scores(prob, adjacent, transitions, strength)
        # Keep the zero-history comparator identical to the previous experiment.
        multipliers = MULTIPLIERS if strength == 0 else SEQUENCE_MULTIPLIERS
        for multiplier in multipliers:
            pred = choose(posterior, classes, multiplier)
            candidates[strength, multiplier] = validation_scores(y, pred, people)

    def rank(setting):
        strength, multiplier = setting
        return (*candidates[setting], -strength, -abs(np.log(multiplier)))

    pointwise = max((s for s in candidates if s[0] == 0), key=rank)
    sequence = max(candidates, key=rank)
    return pointwise, sequence, candidates


def main():
    content = (OUT / "healthy_graphs.pkl").read_bytes()
    X, y, people, cal_count, limbs, positions = cohort(pickle.loads(content), include_sequences=True)
    config = {"model": "HGB", "protocol": "LOSO", "labels": "provisional",
              "dataset_sha256": hashlib.sha256(content).hexdigest(), "calibration_windows": cal_count}
    names = ["standard_decision", "inner_tuned_pointwise", "inner_tuned_causal_filter"]
    preds = {name: np.full(len(y), "", dtype=y.dtype) for name in names}
    tuning, weights = [], []
    rng = np.random.default_rng(0)
    with threadpool_limits(limits=4):
        for held_out, train, test in loso_splits(people):
            start = perf_counter()
            training_people = np.unique(people[train])
            if held_out in training_people or len(training_people) < 3:
                raise ValueError("Expected disjoint participants and enough inner training subjects")
            val_people = rng.choice(training_people, 2, replace=False)
            inner = np.isin(people[train], val_people)
            validation, inner_train = train[inner], train[~inner]
            inner_model = fit(X, y, inner_train)
            classes = inner_model.classes_
            inner_matrix = learn_transitions(y[inner_train], limbs[inner_train], positions[inner_train], classes)
            val_prob = inner_model.predict_proba(X[validation])
            pointwise, sequence, candidates = select_settings(
                val_prob, classes, y[validation], people[validation],
                has_previous(limbs[validation], positions[validation]), inner_matrix,
            )
            tuning.extend({
                "outer_test_subject": held_out, "inner_validation_subjects": " ".join(sorted(val_people)),
                "inner_training_subjects": " ".join(sorted(set(people[inner_train]))),
                "prior_strength": strength, "transition_multiplier": multiplier,
                "selected_pointwise": (strength, multiplier) == pointwise,
                "selected_filter": (strength, multiplier) == sequence,
                "validation_balanced_accuracy_pct": ba * 100, "validation_macro_f1_pct": f1 * 100,
            } for (strength, multiplier), (ba, f1) in candidates.items())
            model = fit(X, y, train)
            classes = model.classes_
            matrix = learn_transitions(y[train], limbs[train], positions[train], classes)
            prob = model.predict_proba(X[test])
            adjacency = has_previous(limbs[test], positions[test])
            for name, (strength, multiplier) in zip(names, [(0.0, 1.0), pointwise, sequence]):
                posterior = filter_scores(prob, adjacency, matrix, strength)
                preds[name][test] = choose(posterior, classes, multiplier)
            weights.extend({"outer_test_subject": held_out, "previous_class": previous,
                            **dict(zip(classes, row))} for previous, row in zip(classes, matrix))
            print(f"{held_out}: prior strength {sequence[0]:g}, transition multiplier "
                  f"{sequence[1]:g} ({perf_counter() - start:.1f}s)", flush=True)
    summaries, per_subject, matrices = [], [], []
    for name, pred in preds.items():
        if np.any(pred == ""):
            raise ValueError("Missing held-out predictions")
        summary, participants, matrix = summarize(y, pred, people, {**config, "config": name})
        summary["transition_precision_pct"] = transition_precision(matrix)
        summaries.append(summary)
        per_subject.extend(participants)
        matrices.extend(matrix)
        precision = summary["transition_precision_pct"]
        precision_text = "undefined" if precision is None else f"{precision:.2f}%"
        print(f"{name}: BA {summary['balanced_accuracy_mean']:.2f}%, "
              f"macro-F1 {summary['macro_f1_mean']:.2f}%, transition precision {precision_text}", flush=True)
    paired_intervals(summaries, per_subject, reference="inner_tuned_pointwise")
    for suffix, rows in (("summary", summaries), ("per_subject", per_subject), ("confusion", matrices),
                         ("tuning", tuning), ("transition_matrix", weights)):
        write_csv(suffix, rows, prefix=PREFIX)


if __name__ == "__main__":
    main()
