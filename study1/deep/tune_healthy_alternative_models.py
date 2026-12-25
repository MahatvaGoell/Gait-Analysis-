"""Tune alternative gait classifiers against training-side false alarm budgets."""
from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from common.build_dataset import OUT, ROOT
from common.evaluate import loso_splits
from study1.deep.run_healthy_alternative_models import CLASS_ORDER, catboost_model, extra_trees_model
from study1.deep.run_healthy_hgb import paired_intervals, summarize, write_csv
from study1.deep.run_healthy_hgb_sequence import filter_scores, has_previous, learn_transitions
from study1.deep.tune_healthy_transition_decisions import (
    MULTIPLIERS, TRANSITIONS, choose, cohort, transition_precision, validation_scores,
)

PREFIX = ROOT / "results" / "deep_healthy_alternative_alarm_tuning"
CAT_CONFIGS = {
    "reference": {},
    "shallow": {"depth": 4, "iterations": 420, "learning_rate": 0.06, "l2_leaf_reg": 5},
    "deep": {"depth": 6, "iterations": 340, "learning_rate": 0.06, "l2_leaf_reg": 5},
    "deep_sqrt_weight": {"depth": 6, "iterations": 340, "learning_rate": 0.06,
                         "l2_leaf_reg": 5, "auto_class_weights": "SqrtBalanced"},
}
MODEL_FRACTIONS = {"catboost": (1.0,), "catboost_extra_trees": (0.50, 0.75, 0.90)}
STRENGTHS = (0.0, 0.25, 0.50)
DIRECTION_WEIGHTS = (0.75, 1.0, 1.5, 2.25, 3.5, 5.0, 7.0)
ALARM_MARGIN = 0.95
TRANSITION_NAMES = ("short_to_long", "long_to_short")
TRANSITION_INDICES = [int(np.flatnonzero(CLASS_ORDER == label)[0]) for label in TRANSITION_NAMES]
VARIANTS = ("previous_tuned", "alarm_guarded", "strict_alarm_guarded")


@dataclass(frozen=True)
class Setting:
    cat: str
    cat_fraction: float
    strength: float
    weights: tuple[float, float]


def fit_models(X, y, train, cats):
    if set(y[train]) != set(CLASS_ORDER):
        raise ValueError("A training split lacks one or more gait classes")
    models = {name: catboost_model(**CAT_CONFIGS[name]).fit(X[train], y[train]) for name in cats}
    models["extra_trees"] = extra_trees_model().fit(X[train], y[train])
    return models


def probabilities(models, X):
    output = {}
    for name, model in models.items():
        order = [list(model.classes_).index(c) for c in CLASS_ORDER]
        output[name] = model.predict_proba(X)[:, order]
    return output


def alarm_counts(y, pred):
    true_transition = np.isin(y, tuple(TRANSITIONS))
    predicted_transition = np.isin(pred, tuple(TRANSITIONS))
    return (int((predicted_transition & (pred != y)).sum()),
            int((predicted_transition & ~true_transition).sum()))


def mixture(prob, cat, fraction):
    if fraction == 1:
        return prob[cat]
    return fraction * prob[cat] + (1 - fraction) * prob["extra_trees"]


def decide(posterior, weights):
    adjusted = posterior.copy()
    adjusted[:, TRANSITION_INDICES] *= weights
    return CLASS_ORDER[adjusted.argmax(axis=1)]


def previous_setting(prob, y, people, fraction):
    """Reproduce the earlier pointwise choice on the same inner participants."""
    distribution = mixture(prob, "reference", fraction)
    def rank(multiplier):
        pred = choose(distribution, CLASS_ORDER, multiplier)
        return (*validation_scores(y, pred, people), -abs(np.log(multiplier)))
    multiplier = max(MULTIPLIERS, key=rank)
    return Setting("reference", fraction, 0.0, (multiplier, multiplier))


def predict_setting(prob, adjacency, matrix, setting):
    posterior = filter_scores(mixture(prob, setting.cat, setting.cat_fraction), adjacency, matrix, setting.strength)
    return decide(posterior, setting.weights)


def select(prob, y, people, adjacency, matrix, fractions):
    prior = previous_setting(prob, y, people, fractions[0])
    prior_pred = predict_setting(prob, adjacency, matrix, prior)
    strict_pred = decide(prob["reference"], (1.0, 1.0))
    prior_budget = alarm_counts(y, prior_pred)
    strict_budget = alarm_counts(y, strict_pred)
    baseline_ba, baseline_f1 = validation_scores(y, prior_pred, people)
    best = {"previous_tuned": (prior, baseline_ba, baseline_f1, prior_budget)}
    rank = (baseline_ba, baseline_f1, -prior_budget[0])
    ranks = {"alarm_guarded": rank}
    best["alarm_guarded"] = best["previous_tuned"]
    for cat, fraction in product(CAT_CONFIGS, fractions):
        blended = mixture(prob, cat, fraction)
        for strength in STRENGTHS:
            posterior = filter_scores(blended, adjacency, matrix, strength)
            for weights in product(DIRECTION_WEIGHTS, repeat=2):
                pred = decide(posterior, weights)
                alarms = alarm_counts(y, pred)
                qualifies = [
                    name for name, budget in (("alarm_guarded", prior_budget),
                                              ("strict_alarm_guarded", strict_budget))
                    if all(actual <= limit * ALARM_MARGIN for actual, limit in zip(alarms, budget))
                ]
                if not qualifies:
                    continue
                ba, f1 = validation_scores(y, pred, people)
                rank = ba, f1, -alarms[0]
                for name in qualifies:
                    if name not in ranks or rank > ranks[name]:
                        ranks[name] = rank
                        best[name] = Setting(cat, fraction, strength, weights), ba, f1, alarms
    # If there is no eligible strict candidate, report the corresponding
    # untuned family as a fallback with its observed validation alarm count.
    if "strict_alarm_guarded" not in best:
        setting = Setting("reference", fractions[0], 0.0, (1.0, 1.0))
        pred = predict_setting(prob, adjacency, matrix, setting)
        ba, f1 = validation_scores(y, pred, people)
        best["strict_alarm_guarded"] = setting, ba, f1, alarm_counts(y, pred)
    return best, prior_budget, strict_budget


def main():
    content = (OUT / "healthy_graphs.pkl").read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    X, y, people, cal_count, limbs, positions = cohort(pickle.loads(content), include_sequences=True)
    base = {"protocol": "LOSO", "labels": "provisional", "dataset_sha256": digest,
            "calibration_windows": cal_count, "seed": 0}
    keys = tuple(product(MODEL_FRACTIONS, VARIANTS))
    predictions = {key: np.full(len(y), "", dtype=y.dtype) for key in keys}
    tuning = []
    rng = np.random.default_rng(0)
    with threadpool_limits(limits=4):
        for held_out, train, test in loso_splits(people):
            start = perf_counter()
            training_people = np.unique(people[train])
            if held_out in training_people or len(training_people) < 3:
                raise ValueError("Expected disjoint participants and enough inner training subjects")
            val_people = rng.choice(training_people, 2, replace=False)
            mask = np.isin(people[train], val_people)
            val, inner = train[mask], train[~mask]
            val_prob = probabilities(fit_models(X, y, inner, CAT_CONFIGS), X[val])
            val_adjacency = has_previous(limbs[val], positions[val])
            inner_matrix = learn_transitions(y[inner], limbs[inner], positions[inner], CLASS_ORDER)
            selections = {}
            for model, fractions in MODEL_FRACTIONS.items():
                chosen, prior, strict = select(val_prob, y[val], people[val], val_adjacency, inner_matrix, fractions)
                for variant, (setting, ba, f1, alarms) in chosen.items():
                    selections[model, variant] = setting
                    tuning.append({
                        "outer_test_subject": held_out,
                        "inner_validation_subjects": " ".join(sorted(val_people)),
                        "inner_training_subjects": " ".join(sorted(set(people[inner]))),
                        "model": model, "variant": variant, "catboost_config": setting.cat,
                        "catboost_fraction": setting.cat_fraction, "prior_strength": setting.strength,
                        "short_to_long_weight": setting.weights[0], "long_to_short_weight": setting.weights[1],
                        "validation_false_transition_calls": alarms[0],
                        "validation_nontransition_false_calls": alarms[1],
                        "validation_previous_false_transition_calls": prior[0],
                        "validation_previous_nontransition_false_calls": prior[1],
                        "validation_standard_catboost_false_transition_calls": strict[0],
                        "validation_standard_catboost_nontransition_false_calls": strict[1],
                        "validation_balanced_accuracy_pct": ba * 100,
                        "validation_macro_f1_pct": f1 * 100,
                    })
            cats = sorted({s.cat for s in selections.values()})
            test_prob = probabilities(fit_models(X, y, train, cats), X[test])
            test_matrix = learn_transitions(y[train], limbs[train], positions[train], CLASS_ORDER)
            adjacency = has_previous(limbs[test], positions[test])
            for key, setting in selections.items():
                predictions[key][test] = predict_setting(test_prob, adjacency, test_matrix, setting)
            print(f"{held_out}: evaluated both alarm budgets ({perf_counter() - start:.1f}s)", flush=True)
    summaries, subjects, matrices = [], [], []
    for model in MODEL_FRACTIONS:
        model_rows, participants = [], []
        reference_pred = predictions[model, "previous_tuned"]
        ref_false, ref_nontransition = alarm_counts(y, reference_pred)
        for variant in VARIANTS:
            pred = predictions[model, variant]
            if np.any(pred == ""):
                raise ValueError("Missing held-out predictions")
            info = {**base, "model": model, "config": variant}
            summary, per_subject, matrix = summarize(y, pred, people, info)
            false, false_nontransition = alarm_counts(y, pred)
            summary.update({
                "false_transition_calls": false,
                "false_calls_on_nontransition_windows": false_nontransition,
                "false_transition_calls_change": false - ref_false,
                "false_calls_on_nontransition_windows_change": false_nontransition - ref_nontransition,
                "transition_precision_pct": transition_precision(matrix),
            })
            for row in per_subject:
                use = people == row["subject"]
                row["false_transition_calls"], row["false_calls_on_nontransition_windows"] = alarm_counts(y[use], pred[use])
            model_rows.append(summary)
            participants.extend(per_subject)
            matrices.extend(matrix)
            print(f"{model}/{variant}: BA {summary['balanced_accuracy_mean']:.2f}%, "
                  f"false transition calls {false} ({false - ref_false:+d})", flush=True)
        paired_intervals(model_rows, participants, reference="previous_tuned")
        summaries.extend(model_rows)
        subjects.extend(participants)
    for suffix, rows in (("summary", summaries), ("per_subject", subjects),
                         ("confusion", matrices), ("tuning", tuning)):
        write_csv(suffix, rows, prefix=PREFIX)


if __name__ == "__main__":
    main()
