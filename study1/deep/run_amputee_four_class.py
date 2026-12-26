"""Evaluate direction-independent amputee HGB models on held-out whole walks."""
from __future__ import annotations

import hashlib
import pickle
from collections import Counter

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from common.build_dataset import AMPUTEE, OUT, ROOT
from common.evaluate import confusion, scores, within_subject_splits
from common.labels import cycle_windows, directions
from study1.cycle.run_transitions import build, history
from study1.deep.run_amputee_hgb import uncertain_terminal_window
from study1.deep.run_healthy_hgb import MODEL_SETTINGS, prepare_graphs, trial_key, write_csv
from study1.realtime.run_realtime import calibration_trials

CLASSES = ("GI", "steady", "transition", "GT")
COLLAPSE = {
    "GI": "GI", "short": "steady", "long": "steady",
    "short_to_long": "transition", "long_to_short": "transition", "GT": "GT",
}
PREFIX = ROOT / "results" / "deep_amputee_four_class"


def phase_graph(graph):
    """Use the observed rest boundary when present and preserve other cuts."""
    final_boundary = graph["valleys"][-1]
    rest_valid = final_boundary < graph["rest"] < graph["n"]
    # The common labeler clips GT at n - 1. Cap it at observed rest for
    # eligible GT windows rather than letting the minimum-duration fallback extend it.
    return {**graph, "n": graph["rest"] + 1 if rest_valid else graph["n"],
            "exclude_gt": graph.get("exclude_gt", False) or not rest_valid}


def measured_phase_rows(graphs, reserved=()):
    screened, excluded = prepare_graphs(graphs)
    screened = [phase_graph(graph) for graph in screened]
    # The existing feature builder takes a direction to name steps. Prove that
    # collapsing those names gives identical window classes and times either way.
    for graph in screened:
        plans = [
            [(COLLAPSE[label], a, b, position)
             for label, a, b, position in cycle_windows(graph, direction)]
            for direction in ("short_to_long", "long_to_short")
        ]
        if plans[0] != plans[1]:
            raise ValueError(f"Direction changed the collapsed windows for {trial_key(graph)}")
    directions_for_indexing = {trial_key(graph): "short_to_long" for graph in screened}
    rows, sources = [], []
    for row in build(screened, directions_for_indexing):
        graph = screened[row["graph"]]
        if trial_key(graph) in reserved:
            excluded["reserved_calibration_windows"] += 1
        elif uncertain_terminal_window(row, graph):
            excluded["uncertain_terminal_windows"] += 1
        elif not row["measured"]:
            excluded["unmeasured_signal_windows"] += 1
        else:
            rows.append({**row, "label": COLLAPSE[row["label"]]})
            sources.append(graph)
    if not rows:
        raise ValueError("No eligible measured phase windows")
    return rows, sources, excluded


def phase_rows(graphs, reserved=()):
    rows, sources, excluded = measured_phase_rows(graphs, reserved)
    return history(rows), np.array([r["label"] for r in rows]), sources, excluded


def fit(X, y):
    if set(y) != set(CLASSES):
        raise ValueError(f"A training fold lacks classes: {sorted(set(CLASSES) - set(y))}")
    return HistGradientBoostingClassifier(**MODEL_SETTINGS).fit(X, y)


def evaluate_personal(subject, X, y, trials, sides):
    groups = np.repeat(subject, len(y))
    n_trials = len(set(trials))
    if n_trials < 2:
        raise ValueError(f"{subject} needs at least two usable physical walks")
    folds = list(within_subject_splits(groups, trials, folds=min(5, n_trials)))
    predictions = np.full(len(y), "", dtype=y.dtype)
    trial_audit = []
    for name, train, test in folds:
        if set(trials[train]) & set(trials[test]) or np.any(predictions[test] != ""):
            raise ValueError(f"Overlapping train/test walks in {name}")
        predictions[test] = fit(X[train], y[train]).predict(X[test])
        for key in sorted(set(trials[test])):
            use = test[trials[test] == key]
            trial_audit.append({"subject": subject, "fold": name, "test_walk": key,
                                "left_windows": int((sides[use] == "L").sum()),
                                "right_windows": int((sides[use] == "R").sum())})
        print(f"{name}: {len(set(trials[train]))} training walks, {len(set(trials[test]))} held-out walks",
              flush=True)
    if np.any(predictions == "") or len(trial_audit) != n_trials:
        raise ValueError(f"Incomplete whole-walk predictions for {subject}")
    return predictions, trial_audit


def report(subject, y, sides, trials, predictions, provenance):
    summaries, matrices = [], []
    for name, pred in predictions.items():
        for side in ("both", "L", "R"):
            use = np.ones(len(y), dtype=bool) if side == "both" else sides == side
            if not np.any(use):
                continue
            support = Counter(y[use])
            base = {**provenance, "subject": subject, "model": name, "side": side,
                    "protocol": "held_out_whole_walks", "labels": "reviewed_segmentation_four_class"}
            metrics = scores(y[use], pred[use], CLASSES)
            summaries.append({**base, "scored_walks": len(set(trials[use])), "scored_windows": int(use.sum()),
                              **{f"support_{label}": support[label] for label in CLASSES},
                              **{f"{metric}_pct": value * 100 for metric, value in metrics.items()}})
            matrices.extend({**base, "true_class": label, **dict(zip(CLASSES, row))}
                            for label, row in zip(CLASSES, confusion(y[use], pred[use], CLASSES)))
    return summaries, matrices


def save_estimator(path, model, subject, X, provenance):
    joblib.dump({"estimator": model, "subject": subject, "classes": list(model.classes_),
                 "representation": "standing_baseline_and_two_previous_cycles_history", **provenance}, path)
    restored = joblib.load(path)["estimator"]
    np.testing.assert_array_equal(model.predict(X[:16]), restored.predict(X[:16]))


def main():
    healthy = (OUT / "healthy_graphs.pkl").read_bytes()
    amputee = (OUT / "amputee_phase_graphs.pkl").read_bytes()
    healthy_graphs = pickle.loads(healthy)
    amputee_graphs = pickle.loads(amputee)
    provenance = {"dataset_sha256": hashlib.sha256(amputee).hexdigest(),
                  "healthy_dataset_sha256": hashlib.sha256(healthy).hexdigest(),
                  "sklearn_version": sklearn.__version__}
    healthy_directions, _ = directions(healthy_graphs)
    healthy_graphs, _ = prepare_graphs(healthy_graphs, healthy_directions)
    reserved = calibration_trials(healthy_graphs, healthy_directions)
    healthy_X, healthy_y, _, _ = phase_rows(healthy_graphs, reserved)
    summaries, matrices, trial_audit, exclusions = [], [], [], []
    with threadpool_limits(limits=4):
        source_model = fit(healthy_X, healthy_y)
        for subject in AMPUTEE:
            recordings = [g for g in amputee_graphs if g["subject"] == subject]
            X, y, sources, excluded = phase_rows(recordings)
            sides = np.array([g["side"] for g in sources])
            trials = np.array(["/".join(map(str, trial_key(g))) for g in sources])
            print(f"{subject}: {len(recordings)} approved limb recordings, {len(y)} scored windows "
                  f"across {len(set(trials))} whole walks", flush=True)
            personal, audit = evaluate_personal(subject, X, y, trials, sides)
            transfer = source_model.predict(X)
            result, matrix = report(subject, y, sides, trials,
                                    {"healthy_transfer": transfer, "personalized": personal}, provenance)
            summaries.extend(result)
            matrices.extend(matrix)
            trial_audit.extend(audit)
            exclusions.append({"subject": subject, "approved_limb_recordings": len(recordings),
                               "excluded_unmeasured_baseline_limb_recordings": excluded["unmeasured_baseline_limb_graphs"],
                               "excluded_uncertain_terminal_windows": excluded["uncertain_terminal_windows"],
                               "excluded_unmeasured_signal_windows": excluded["unmeasured_signal_windows"]})
            save_estimator(OUT / f"{subject}_four_class_hgb.joblib", fit(X, y), subject, X, provenance)
            for row in result:
                print(f"{subject} {row['side']} {row['model']}: "
                      f"BA {row['balanced_accuracy_pct']:.2f}%, macro-F1 {row['macro_f1_pct']:.2f}%",
                      flush=True)
    for suffix, rows in (("summary", summaries), ("confusion", matrices),
                         ("fold_walks", trial_audit), ("exclusions", exclusions)):
        write_csv(suffix, rows, prefix=PREFIX)


if __name__ == "__main__":
    main()
