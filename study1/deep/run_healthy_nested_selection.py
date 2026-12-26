"""Select the healthy classifier and decision rule with full inner LOSO."""
from __future__ import annotations

import argparse
import hashlib
import pickle
from itertools import combinations, product
from time import perf_counter

import numpy as np
import sklearn
from catboost import __version__ as catboost_version
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import HistGradientBoostingClassifier

from common.build_dataset import OUT, ROOT
from common.evaluate import loso_splits
from study1.deep.run_healthy_alternative_models import CLASS_ORDER, catboost_model, extra_trees_model
from study1.deep.run_healthy_hgb import MODEL_SETTINGS, paired_intervals, summarize, write_csv
from study1.deep.run_healthy_hgb_sequence import filter_scores, has_previous, learn_transitions
from study1.deep.run_healthy_hgb_version_check import array_digest
from study1.deep.tune_healthy_alternative_models import alarm_counts, decide
from study1.deep.tune_healthy_transition_decisions import cohort, transition_precision, validation_scores

PREFIX = ROOT / "results" / "deep_healthy_nested_selection"
STRENGTHS = (0.0, 0.25, 0.5)
DIRECTION_WEIGHTS = (0.75, 1.0, 1.5, 2.25, 3.5, 5.0)
STANDARD_CATBOOST = ("catboost", 0.0, (1.0, 1.0))
STANDARD_HGB = ("hgb", 0.0, (1.0, 1.0))
NAMES = ("standard_hgb", "standard_catboost", "nested_accuracy", "nested_alarm_guarded")


def fit_panel(X, y, train, test, limbs, positions, seed):
    if set(y[train]) != set(CLASS_ORDER):
        raise ValueError("A training split lacks one or more gait classes")
    models = {
        "hgb": HistGradientBoostingClassifier(**{**MODEL_SETTINGS, "random_state": seed}),
        "catboost": catboost_model(thread_count=2, random_seed=seed),
        "catboost_deep": catboost_model(depth=6, iterations=340, learning_rate=0.06,
                                       l2_leaf_reg=5, thread_count=2, random_seed=seed),
        "extra_trees": extra_trees_model().set_params(n_jobs=2, random_state=seed),
    }
    probabilities = {}
    for name, model in models.items():
        model.fit(X[train], y[train])
        order = [list(model.classes_).index(c) for c in CLASS_ORDER]
        probabilities[name] = model.predict_proba(X[test])[:, order]
    for name in ("catboost", "catboost_deep"):
        for weight in (0.5, 0.75):
            probabilities[f"{name}_vote_{weight:g}"] = (
                weight * probabilities[name] + (1 - weight) * probabilities["extra_trees"]
            )
    matrix = learn_transitions(y[train], limbs[train], positions[train], CLASS_ORDER)
    adjacent = has_previous(limbs[test], positions[test])
    posterior = {(name, strength): filter_scores(prob, adjacent, matrix, strength)
                 for name, prob in probabilities.items() for strength in STRENGTHS}
    return test, posterior


def inner_pair(X, y, people, limbs, positions, first, second, seed):
    mask = (people == first) | (people == second)
    indices, values = fit_panel(X, y, np.flatnonzero(~mask), np.flatnonzero(mask), limbs, positions, seed)
    return (first, second), indices, values


def inner_predictions(held_out, subjects, people, pair_predictions):
    outer_train = np.flatnonzero(people != held_out)
    order = np.full(len(people), -1, dtype=int)
    order[outer_train] = np.arange(len(outer_train))
    assembled = {}
    filled = np.zeros(len(outer_train), dtype=bool)
    for inner_subject in subjects:
        if inner_subject == held_out:
            continue
        pair = tuple(sorted((held_out, inner_subject)))
        indices, probabilities = pair_predictions[pair]
        mask = people[indices] == inner_subject
        targets = order[indices[mask]]
        if not np.all(targets >= 0) or np.any(filled[targets]):
            raise ValueError("Overlapping or held-out inner-validation indices")
        for key, values in probabilities.items():
            if key not in assembled:
                assembled[key] = np.empty((len(outer_train), len(CLASS_ORDER)))
            assembled[key][targets] = values[mask]
        filled[targets] = True
    if not filled.all():
        raise ValueError("Missing inner-validation predictions")
    return outer_train, assembled


def predict(prob, setting):
    model, strength, weights = setting
    return decide(prob[model, strength], weights)


def select(prob, y, people):
    anchor = predict(prob, STANDARD_CATBOOST)
    alarm_budget = alarm_counts(y, anchor)
    best = {}
    for model, strength in prob:
        for weights in product(DIRECTION_WEIGHTS, repeat=2):
            setting = model, strength, weights
            pred = predict(prob, setting)
            alarms = alarm_counts(y, pred)
            ba, f1 = validation_scores(y, pred, people)
            rank = ba, f1, -alarms[0]
            entry = {"setting": setting, "rank": rank, "alarms": alarms}
            for name in ("nested_accuracy", "nested_alarm_guarded"):
                if (name == "nested_alarm_guarded"
                        and any(actual > limit for actual, limit in zip(alarms, alarm_budget))):
                    continue
                if name not in best or rank > best[name]["rank"]:
                    best[name] = entry
    if set(best) != {"nested_accuracy", "nested_alarm_guarded"}:
        raise ValueError("Failed to select settings; standard CatBoost should satisfy its own alarm budget")
    return best, alarm_budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.seed < 0 or args.jobs < 1:
        parser.error("use a nonnegative seed and at least one worker")
    prefix = PREFIX if args.seed == 0 else PREFIX.with_name(f"{PREFIX.name}_seed_{args.seed}")
    data = (OUT / "healthy_graphs.pkl").read_bytes()
    X, y, people, cal_count, limbs, positions = cohort(pickle.loads(data), include_sequences=True)
    subjects = sorted(set(people))
    folds = list(loso_splits(people))
    start = perf_counter()
    pairs = list(combinations(subjects, 2))
    print(f"Seed {args.seed}: {len(y)} scored windows; {len(pairs)} distinct inner training sets", flush=True)
    pair_predictions = {}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        jobs = Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
            delayed(inner_pair)(X, y, people, limbs, positions, a, b, args.seed) for a, b in pairs
        )
        for count, (pair, indices, values) in enumerate(jobs, 1):
            pair_predictions[pair] = indices, values
            if count % 4 == 0 or count == len(pairs):
                print(f"{count}/{len(pairs)} inner panels ready ({perf_counter()-start:.1f}s)", flush=True)
        settings, audit = {}, []
        for held_out, _, _ in folds:
            idx, inner_prob = inner_predictions(held_out, subjects, people, pair_predictions)
            choices, budget = select(inner_prob, y[idx], people[idx])
            settings[held_out] = {"standard_hgb": STANDARD_HGB, "standard_catboost": STANDARD_CATBOOST,
                                  **{name: entry["setting"] for name, entry in choices.items()}}
            for name, entry in choices.items():
                model, strength, weights = entry["setting"]
                ba, f1, _ = entry["rank"]
                audit.append({
                    "outer_test_subject": held_out, "selection_policy": name,
                    "inner_validation_subjects": " ".join(sorted(set(people[idx]))),
                    "classifier": model, "prior_strength": strength,
                    "short_to_long_multiplier": weights[0], "long_to_short_multiplier": weights[1],
                    "inner_balanced_accuracy_pct": ba * 100, "inner_macro_f1_pct": f1 * 100,
                    "inner_false_transition_calls": entry["alarms"][0],
                    "inner_false_calls_on_nontransition_windows": entry["alarms"][1],
                    "standard_catboost_false_transition_budget": budget[0],
                    "standard_catboost_nontransition_budget": budget[1],
                })
            print(f"{held_out}: {choices['nested_accuracy']['setting'][0]} for accuracy; "
                  f"{choices['nested_alarm_guarded']['setting'][0]} under alarm budget", flush=True)
        outer = Parallel(n_jobs=args.jobs)(
            delayed(fit_panel)(X, y, train, test, limbs, positions, args.seed) for _, train, test in folds
        )
    predictions = {name: np.full(len(y), "", dtype=y.dtype) for name in NAMES}
    for (held_out, _, test), (indices, probabilities) in zip(folds, outer):
        if not np.array_equal(indices, test):
            raise ValueError("Outer predictions lost their test order")
        for name in NAMES:
            predictions[name][test] = predict(probabilities, settings[held_out][name])
    summary_rows, participants, matrices = [], [], []
    base = {"protocol": "LOSO", "labels": "provisional", "seed": args.seed,
            "sklearn_version": sklearn.__version__, "catboost_version": catboost_version,
            "dataset_sha256": hashlib.sha256(data).hexdigest(), "calibration_windows": cal_count,
            "ordered_inputs_sha256": array_digest(X, y, people, limbs, positions)}
    for name, pred in predictions.items():
        if np.any(pred == ""):
            raise ValueError("Missing outer predictions")
        summary, per_subject, matrix = summarize(y, pred, people, {**base, "config": name})
        summary["false_transition_calls"], summary["false_calls_on_nontransition_windows"] = alarm_counts(y, pred)
        summary["transition_precision_pct"] = transition_precision(matrix)
        for row in per_subject:
            mask = people == row["subject"]
            row["false_transition_calls"], row["false_calls_on_nontransition_windows"] = alarm_counts(y[mask], pred[mask])
        summary_rows.append(summary)
        participants.extend(per_subject)
        matrices.extend(matrix)
        print(f"{name}: BA {summary['balanced_accuracy_mean']:.2f}%, "
              f"macro-F1 {summary['macro_f1_mean']:.2f}%, "
              f"false transition calls {summary['false_transition_calls']}", flush=True)
    paired_intervals(summary_rows, participants, reference="standard_hgb")
    for suffix, rows in (("summary", summary_rows), ("per_subject", participants),
                         ("confusion", matrices), ("choices", audit)):
        write_csv(suffix, rows, prefix=prefix)


if __name__ == "__main__":
    main()
