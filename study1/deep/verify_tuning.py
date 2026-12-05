"""Reconcile generated tuning records and create a baseline comparison table."""
import argparse
import csv
import pickle

import numpy as np

from common.evaluate import loso_splits, within_subject_splits
from common.labels import directions
from study1.deep.run_deep import RESULTS, ROOT, write_csv, cycle_data, realtime_data
from study1.deep.tune_transitions import index_hash, inner_split

TRACKS = ("cycle", "tcn")
PROTOCOLS = ("LOSO", "within-subject")


def read(name):
    with (RESULTS / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify(prefix, track, protocol, cohort):
    (summary,) = read(f"{prefix}_summary")
    candidates = read(f"{prefix}_tuning")
    choices = read(f"{prefix}_choices")
    histories = read(f"{prefix}_history")
    subjects = read(f"{prefix}_per_subject")
    seeds = read(f"{prefix}_seeds")
    confusion = read(f"{prefix}_confusion")
    assert len(choices) == (8 if protocol == "LOSO" else 40)
    assert len({c["fold"] for c in choices}) == len(choices)
    assert len(candidates) == 3 * len(choices)
    assert len(subjects) == 24 and len(seeds) == 3
    assert {r["seed"] for r in seeds} == {"11", "29", "47"}
    assert int(summary["scored_windows"]) == (6216 if track == "cycle" else 483009)
    assert int(summary["scored_subjects"]) == 8 and int(summary["seeds"]) == 3
    y, people, trials, allowed = cohort
    splits = loso_splits(people) if protocol == "LOSO" else within_subject_splits(people, trials)
    expected_folds = {str(name): (train, test) for name, train, test in splits}
    assert set(expected_folds) == {c["fold"] for c in choices}
    for choice in choices:
        train, test = expected_folds[choice["fold"]]
        inner_train, val = inner_split(train, people, trials, protocol, y)
        inner_train, val, refit = inner_train[allowed[inner_train]], val[allowed[val]], train[allowed[train]]
        assert not np.intersect1d(train, test).size
        assert not (set(trials[train]) & set(trials[test]))
        assert not (set(trials[inner_train]) & set(trials[val]))
        assert set(y[inner_train]) == set(y[val]) == set(y[refit])
        for column, expected in (("inner_train", inner_train), ("validation", val), ("test", test), ("refit", refit)):
            assert choice[f"{column}_hash"] == index_hash(expected)
        for column, expected in (("inner_train_samples", inner_train), ("inner_validation_samples", val),
                                 ("refit_samples", refit), ("test_samples", test)):
            assert int(choice[column]) == len(expected)
        pool = [r for r in candidates if r["fold"] == choice["fold"]]
        assert len({r["name"] for r in pool}) == 3
        chosen = max(pool, key=lambda r: float(r["validation_macro_f1"]))
        assert chosen["name"] == choice["candidate"]
        assert chosen["best_epoch"] == choice["epochs"]
        if protocol == "LOSO":
            assert not (set(choice["validation_subjects"].split()) & set(choice["outer_test_subjects"].split()))
        assert len({choice[k] for k in ("inner_train_hash", "validation_hash", "test_hash")}) == 3
        for row in pool:
            trace = [h for h in histories if h["fold"] == row["fold"] and h["candidate"] == row["name"]]
            assert list(map(lambda r: int(r["epoch"]), trace)) == list(range(1, len(trace) + 1))
            selected = max(trace, key=lambda r: float(r["validation_macro_f1"]))
            # Differences below the predeclared 1e-5 improvement tolerance can retain an earlier epoch.
            assert abs(float(selected["validation_macro_f1"]) - float(row["validation_macro_f1"])) <= 1e-5
    for metric in ("balanced_accuracy", "macro_f1"):
        people = sorted({r["subject"] for r in subjects})
        assert len(people) == 8
        means = [np.mean([float(r[metric]) for r in subjects if r["subject"] == p]) for p in people]
        assert abs(np.mean(means) - float(summary[f"{metric}_mean"])) < .00501
        assert abs(np.std(means) - float(summary[f"{metric}_sd"])) < .00501
        overall = [float(s[f"{metric}_mean"]) for s in seeds]
        assert abs(np.std(overall) - float(summary[f"{metric}_seed_sd"])) < .00501
    labels = list(dict.fromkeys(r["true_class"] for r in confusion))
    assert len(labels) == (6 if track == "cycle" else 7)
    total_matrix = np.zeros((len(labels), len(labels)), dtype=int)
    supports = []
    for seed in ("11", "29", "47"):
        rows = [r for r in confusion if r["seed"] == seed]
        assert [r["true_class"] for r in rows] == labels
        m = np.array([[int(r[c]) for c in labels] for r in rows])
        assert m.sum() == int(summary["scored_windows"])
        total_matrix += m
        supports.append(m.sum(1))
        per = [r for r in subjects if r["seed"] == seed]
        assert len(per) == 8 and sum(int(r["scored_windows"]) for r in per) == m.sum()
    assert all((s == supports[0]).all() for s in supports)
    for k, label in enumerate(labels):
        assert abs(100 * total_matrix[k, k] / total_matrix[k].sum()
                   - float(summary[f"recall_{label}"])) < .00501
    if track == "tcn":
        for event in ("GI", "transition", "GT"):
            for field in (f"{event}_detected_pct", f"{event}_delay_median_ms"):
                values = [float(s[field]) for s in seeds if s[field]]
                assert not values or abs(np.mean(values) - float(summary[field])) < .00501
            assert 0 <= float(summary[f"{event}_detected_pct"]) <= 100
        m2 = [r for r in read("realtime_m2_lda_confusion")
              if r["window_ms"] == "400" and r["channel_set"] == "full_band" and r["protocol"] == protocol]
        expected = np.array([sum(int(r[c]) for c in labels) for r in m2])
        np.testing.assert_array_equal(supports[0], expected)
    else:
        base = [r for r in read("deep_cycle_confusion")
                if r["model"] == "SVM_matched" and r["protocol"] == protocol]
        np.testing.assert_array_equal(supports[0], [sum(int(r[c]) for c in labels) for r in base])
    print(prefix, "verified", len(choices), "outer folds and three seeds")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available-only", action="store_true")
    args = parser.parse_args()
    with (ROOT / "datasets/healthy_graphs.pkl").open("rb") as f:
        graphs = pickle.load(f)
    dirs, _ = directions(graphs)
    _, y, people, trials, _ = cycle_data(graphs, dirs)
    _, _, _, ty, tpeople, ttrials, mask = realtime_data(graphs, dirs)
    cohorts = {"cycle": (y, people, trials, np.ones(len(y), bool)),
               "tcn": (ty, tpeople, ttrials, mask)}
    summaries = []
    for track in TRACKS:
        for protocol in PROTOCOLS:
            prefix = f"deep_tuned_{track}_{protocol.replace('-', '_').lower()}"
            if args.available_only and not (RESULTS / f"{prefix}_summary.csv").exists():
                continue
            summaries.append(verify(prefix, track, protocol, cohorts[track]))
    if args.available_only:
        return
    assert len(summaries) == 4
    write_csv(RESULTS / "deep_tuned_summary.csv", summaries)
    baseline = read("deep_summary")
    # Check the extra SVM against the same cycle cohort, without using its
    # results to select any neural-network configuration.
    (svm,) = read("deep_svm_no_duration_summary")
    svm_per = read("deep_svm_no_duration_per_subject")
    svm_cm = read("deep_svm_no_duration_confusion")
    cycle_labels = list(dict.fromkeys(r["true_class"] for r in svm_cm))
    assert len(svm_per) == len({r["subject"] for r in svm_per}) == 8
    assert int(svm["scored_windows"]) == 6216
    for metric in ("balanced_accuracy", "macro_f1"):
        vals = np.array([float(r[metric]) for r in svm_per])
        assert abs(vals.mean() - float(svm[f"{metric}_mean"])) < .00501
        assert abs(vals.std() - float(svm[f"{metric}_sd"])) < .00501
    matrix = np.array([[int(r[c]) for c in cycle_labels] for r in svm_cm])
    original = [r for r in read("deep_cycle_confusion")
                if r["model"] == "SVM_matched" and r["protocol"] == "LOSO"]
    np.testing.assert_array_equal(matrix.sum(axis=1),
                                  [sum(int(r[c]) for c in cycle_labels) for r in original])
    for i, label in enumerate(cycle_labels):
        assert abs(100 * matrix[i, i] / matrix[i].sum() - float(svm[f"recall_{label}"])) < .00501
    baseline.append(svm)
    comparison = []
    fields = ("balanced_accuracy_mean", "balanced_accuracy_sd", "macro_f1_mean", "macro_f1_sd",
              "recall_short_to_long", "recall_long_to_short",
              "transition_detected_pct", "transition_delay_median_ms",
              "transition_window_precision_pct", "false_switches_per_trial_median")
    for tuned in summaries:
        rows = [r for r in baseline if r["track"] == ("cycle" if tuned["track"] == "cycle" else "realtime")
                and r["protocol"] == tuned["protocol"] and r["window_ms"] == tuned["window_ms"]]
        for ref in rows + [tuned]:
            comparison.append({"track": tuned["track"], "protocol": tuned["protocol"],
                               "window_ms": tuned["window_ms"], "model": ref["model"],
                               **{k: ref.get(k, "") for k in fields}})
        if tuned["track"] == "tcn":
            for model in ("lda", "hgb"):
                for ref in read(f"realtime_m2_{model}_summary"):
                    if (ref["channel_set"], ref["window_ms"], ref["protocol"]) == (
                            "full_band", tuned["window_ms"], tuned["protocol"]):
                        matrices = [r for r in read(f"realtime_m2_{model}_confusion")
                                    if (r["channel_set"], r["window_ms"], r["protocol"]) ==
                                    ("full_band", tuned["window_ms"], tuned["protocol"])]
                        transition_labels = ("short_to_long", "long_to_short")
                        predicted = sum(int(r[c]) for r in matrices for c in transition_labels)
                        correct = sum(int(r[r["true_class"]]) for r in matrices
                                      if r["true_class"] in transition_labels)
                        ref["transition_window_precision_pct"] = (
                            round(100 * correct / predicted, 2) if predicted else "")
                        comparison.append({"track": "tcn", "protocol": tuned["protocol"],
                                           "window_ms": tuned["window_ms"], "model": ref["model"],
                                           **{k: ref.get(k, "") for k in fields}})
    write_csv(RESULTS / "deep_tuned_comparison.csv", comparison)
    for r in comparison:
        print(r)


if __name__ == "__main__":
    main()
