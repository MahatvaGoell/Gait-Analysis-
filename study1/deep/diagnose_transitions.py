"""Summarize saved transition confusion without modifying model results."""
import csv
import pickle

import numpy as np

from common.evaluate import loso_splits, within_subject_splits
from common.labels import directions
from study1.deep.run_deep import RESULTS, ROOT, cycle_data, realtime_data, write_csv


def main():
    rows = []
    for track, model in (("cycle", "CNN"), ("tcn", "TCN")):
        with (RESULTS / f"deep_{track}_confusion.csv").open(encoding="utf-8", newline="") as f:
            source = [r for r in csv.DictReader(f) if r["model"] == model and r["protocol"] == "LOSO"
                      and (track == "cycle" or r["window_ms"] == "400")]
        labels = ["GI", "short", "long", "short_to_long", "long_to_short", "GT"]
        if track == "tcn":
            labels.insert(0, "standing")
        for seed in sorted({r["seed"] for r in source}):
            values = [r for r in source if r["seed"] == seed]
            matrix = np.array([[int(r[c]) for c in labels] for r in values])
            assert [r["true_class"] for r in values] == labels
            for direction in ("short_to_long", "long_to_short"):
                i = labels.index(direction)
                total = int(matrix[i].sum())
                rows.append({"track": track, "model": model, "seed": seed, "direction": direction,
                             "true_transition_examples": total,
                             "predicted_direction_examples": int(matrix[:, i].sum()),
                             "correct_direction_examples": int(matrix[i, i]),
                             "recall_pct": 100 * matrix[i, i] / total,
                             **{f"predicted_as_{label}": int(matrix[i, j])
                                for j, label in enumerate(labels)}})
    write_csv(RESULTS / "deep_transition_diagnosis.csv", rows)
    with (ROOT / "datasets/healthy_graphs.pkl").open("rb") as f:
        graphs = pickle.load(f)
    dirs, _ = directions(graphs)
    _, y, people, trials, _ = cycle_data(graphs, dirs)
    _, _, _, ty, tpeople, ttrials, allowed = realtime_data(graphs, dirs)
    budgets = []
    for track, target, subjects, groups, mask, epochs in (
        ("cycle", y, people, trials, np.ones(len(y), bool), 15),
        ("tcn", ty, tpeople, ttrials, allowed, 8),
    ):
        labels = ["GI", "short", "long", "short_to_long", "long_to_short", "GT"]
        if track == "tcn":
            labels.insert(0, "standing")
        for protocol, folds in (("LOSO", loso_splits(subjects)),
                                ("within-subject", within_subject_splits(subjects, groups))):
            for name, train, _ in folds:
                train = train[mask[train]]
                counts = np.bincount(target[train], minlength=len(labels))
                transition = [labels.index(c) for c in ("short_to_long", "long_to_short")]
                old_mass = np.sqrt(counts)
                budgets.append({
                    "track": track, "protocol": protocol, "fold": name, "training_examples": len(train),
                    "original_epochs": epochs, "original_batch_size": 512,
                    "original_optimizer_updates": epochs * int(np.ceil(len(train) / 512)),
                    "transition_training_examples": int(counts[transition].sum()),
                    "transition_example_share_pct": 100 * counts[transition].sum() / len(train),
                    "original_sqrt_weight_transition_loss_mass_pct":
                        100 * old_mass[transition].sum() / old_mass.sum(),
                    "full_inverse_weight_transition_loss_mass_pct": 100 * len(transition) / len(labels),
                })
    write_csv(RESULTS / "deep_training_diagnosis.csv", budgets)


if __name__ == "__main__":
    main()
