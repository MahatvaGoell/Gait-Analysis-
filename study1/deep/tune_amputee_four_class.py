"""Check four-class transition decisions using nested whole-walk validation."""
from __future__ import annotations

import hashlib
import pickle

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from common.build_dataset import AMPUTEE, OUT, ROOT
from common.evaluate import scores, within_subject_splits
from study1.deep.run_amputee_four_class import CLASSES, fit, phase_rows, report
from study1.deep.run_healthy_alternative_models import catboost_model
from study1.deep.run_healthy_hgb import trial_key, write_csv

PREFIX = ROOT / "results" / "deep_amputee_four_class_tuned"
CLASS_ORDER = np.array(sorted(CLASSES))
TRANSITION = int(np.flatnonzero(CLASS_ORDER == "transition")[0])
MODEL_NAMES = ("hgb", "catboost")
TRANSITION_WEIGHTS = (0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def fit_probabilities(X, y, train, test):
    models = {
        "hgb": fit(X[train], y[train]),
        "catboost": catboost_model(depth=4, iterations=220).fit(X[train], y[train]),
    }
    out = {}
    for name, model in models.items():
        order = [list(model.classes_).index(c) for c in CLASS_ORDER]
        out[name] = model.predict_proba(X[test])[:, order]
    return out


def decide(prob, weight):
    adjusted = prob.copy()
    adjusted[:, TRANSITION] *= weight
    return CLASS_ORDER[adjusted.argmax(axis=1)]


def false_calls(y, pred):
    return int(((pred == "transition") & (y != "transition")).sum())


def choose(prob, y):
    budget = false_calls(y, decide(prob["hgb"], 1.0))
    best = {}
    for model in MODEL_NAMES:
        for weight in TRANSITION_WEIGHTS:
            pred = decide(prob[model], weight)
            metrics = scores(y, pred, CLASSES)
            alarms = false_calls(y, pred)
            rank = metrics["balanced_accuracy"], metrics["macro_f1"], -alarms
            for policy in ("nested_accuracy", "nested_alarm_guarded"):
                if policy == "nested_alarm_guarded" and alarms > budget:
                    continue
                if policy not in best or rank > best[policy]["rank"]:
                    best[policy] = {"model": model, "weight": weight, "rank": rank, "false_calls": alarms}
    return budget, best


def inner_probabilities(subject, X, y, trials, train):
    cohort = np.repeat(subject, len(train))
    output = {name: np.full((len(train), len(CLASSES)), np.nan) for name in MODEL_NAMES}
    for _, local_train, local_val in within_subject_splits(cohort, trials[train], folds=4):
        if set(trials[train[local_train]]) & set(trials[train[local_val]]):
            raise ValueError(f"Overlapping inner training and validation walks for {subject}")
        models = fit_probabilities(X, y, train[local_train], train[local_val])
        for name, values in models.items():
            output[name][local_val] = values
    if any(not np.isfinite(matrix).all() for matrix in output.values()):
        raise ValueError(f"Missing inner predictions for {subject}")
    return output


def evaluate_subject(graphs, subject, provenance):
    X, y, sources, _ = phase_rows(graphs)
    sides = np.array([g["side"] for g in sources])
    trials = np.array(["/".join(map(str, trial_key(g))) for g in sources])
    names = ("hgb_standard", "catboost_standard", "nested_accuracy", "nested_alarm_guarded")
    out = {name: np.full(len(y), "", dtype=y.dtype) for name in names}
    audit = []
    for fold, train, test in within_subject_splits(np.repeat(subject, len(y)), trials):
        if set(trials[train]) & set(trials[test]):
            raise ValueError(f"Overlapping outer training and test walks in {fold}")
        inner = inner_probabilities(subject, X, y, trials, train)
        budget, selections = choose(inner, y[train])
        outer_prob = fit_probabilities(X, y, train, test)
        for model in MODEL_NAMES:
            out[f"{model}_standard"][test] = decide(outer_prob[model], 1.0)
        for policy, selected in selections.items():
            model, weight = selected["model"], selected["weight"]
            out[policy][test] = decide(outer_prob[model], weight)
            ba, f1, _ = selected["rank"]
            audit.append({"subject": subject, "fold": fold, "policy": policy, "model": model,
                          "transition_weight": weight, "inner_false_call_budget": budget,
                          "inner_false_calls": selected["false_calls"], "inner_balanced_accuracy_pct": 100 * ba,
                          "inner_macro_f1_pct": 100 * f1, "test_walks": len(set(trials[test]))})
        print(f"{fold}: four-class nested decisions fitted", flush=True)
    if any(np.any(pred == "") for pred in out.values()):
        raise ValueError(f"Missing outer predictions for {subject}")
    rows, matrices = report(subject, y, sides, trials, out, provenance)
    for row in rows:
        use = np.ones(len(y), bool) if row["side"] == "both" else sides == row["side"]
        pred = out[row["model"]][use]
        row["false_transition_calls"] = false_calls(y[use], pred)
        n = int((pred == "transition").sum())
        row["transition_precision_pct"] = 100 * (n - row["false_transition_calls"]) / n if n else None
        print(f"{subject} {row['side']} {row['model']}: BA {row['balanced_accuracy_pct']:.2f}%, "
              f"transition recall {row['recall_transition_pct']:.2f}%, false calls {row['false_transition_calls']}",
              flush=True)
    return rows, matrices, audit


def main():
    content = (OUT / "amputee_phase_graphs.pkl").read_bytes()
    graphs = pickle.loads(content)
    metadata = {"dataset_sha256": hashlib.sha256(content).hexdigest(), "sklearn_version": sklearn.__version__}
    summaries, matrices, audit = [], [], []
    with threadpool_limits(limits=4):
        for subject in AMPUTEE:
            rows, matrix, folds = evaluate_subject([g for g in graphs if g["subject"] == subject], subject, metadata)
            summaries.extend(rows)
            matrices.extend(matrix)
            audit.extend(folds)
    for name, rows in (("summary", summaries), ("confusion", matrices), ("choices", audit)):
        write_csv(name, rows, prefix=PREFIX)


if __name__ == "__main__":
    main()
