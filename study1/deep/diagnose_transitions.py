"""Summarize saved transition confusion without modifying model results."""
import csv

import numpy as np

from study1.deep.run_deep import RESULTS, write_csv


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


if __name__ == "__main__":
    main()
