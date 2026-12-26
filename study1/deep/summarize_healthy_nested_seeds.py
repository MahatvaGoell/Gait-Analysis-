"""Summarize repeated fully nested healthy model selection across seeds."""
from __future__ import annotations

import csv

import numpy as np

from common.labels import CLASSES
from study1.deep.run_healthy_hgb import paired_intervals, write_csv
from study1.deep.run_healthy_nested_selection import NAMES, PREFIX

SEEDS = (0, 11, 29)
TOTAL_PREFIX = PREFIX.with_name(f"{PREFIX.name}_seed_stability")
METRICS = ("balanced_accuracy", "macro_f1", "accuracy")


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    summaries, participants = {}, {}
    for seed in SEEDS:
        prefix = PREFIX if seed == 0 else PREFIX.with_name(f"{PREFIX.name}_seed_{seed}")
        summary = read(prefix.with_name(f"{prefix.name}_summary.csv"))
        by_subject = read(prefix.with_name(f"{prefix.name}_per_subject.csv"))
        summaries[seed] = {r["config"]: r for r in summary}
        participants[seed] = {(r["config"], r["subject"]): r for r in by_subject}
        if (set(summaries[seed]) != set(NAMES) or len(participants[seed]) != len(by_subject)
                or any(int(row["seed"]) != seed for row in [*summary, *by_subject])):
            raise ValueError(f"Incomplete or mislabeled results at seed {seed}")
    inputs = {row["ordered_inputs_sha256"] for collection in summaries.values() for row in collection.values()}
    keys = set(participants[SEEDS[0]])
    if len(inputs) != 1 or any(set(participants[seed]) != keys for seed in SEEDS):
        raise ValueError("Input arrays or subject panels differ across seeds")
    aggregate, participant_rows = [], []
    for name in NAMES:
        seed_rows = [summaries[seed][name] for seed in SEEDS]
        config = {"config": name, "protocol": "LOSO", "labels": "provisional",
                  "seeds": ",".join(map(str, SEEDS)), "ordered_inputs_sha256": next(iter(inputs)),
                  "scored_windows_per_seed": int(seed_rows[0]["scored_windows"])}
        people = sorted(subject for config_name, subject in keys if config_name == name)
        subject_metrics = []
        for subject in people:
            rows = [participants[seed][name, subject] for seed in SEEDS]
            if len({r["scored_windows"] for r in rows}) != 1:
                raise ValueError(f"Window count differs across seeds for {name}/{subject}")
            subject_metrics.append({**config, "subject": subject,
                                    "scored_windows_per_seed": int(rows[0]["scored_windows"]),
                                    **{key: np.mean([float(r[key]) for r in rows]) for key in METRICS},
                                    "false_transition_calls_mean": np.mean(
                                        [float(r["false_transition_calls"]) for r in rows])})
        participant_rows.extend(subject_metrics)
        result = {**config, "scored_subjects": len(people)}
        for key in METRICS:
            subject_values = [r[key] for r in subject_metrics]
            seed_values = [np.mean([float(participants[seed][name, p][key]) for p in people])
                           for seed in SEEDS]
            result.update({f"{key}_mean": np.mean(subject_values),
                           f"{key}_sd_across_subjects": np.std(subject_values),
                           f"{key}_sd_across_seeds": np.std(seed_values)})
        for key in ("false_transition_calls", "false_calls_on_nontransition_windows", "transition_precision_pct",
                    *(f"recall_{label}" for label in CLASSES)):
            values = [float(r[key]) for r in seed_rows]
            result.update({f"{key}_mean": np.mean(values), f"{key}_sd_across_seeds": np.std(values)})
        aggregate.append(result)
        print(f"{name}: BA {result['balanced_accuracy_mean']:.2f}%, "
              f"macro-F1 {result['macro_f1_mean']:.2f}%, "
              f"mean false calls {result['false_transition_calls_mean']:.1f}", flush=True)
    paired_intervals(aggregate, participant_rows, reference="standard_hgb")
    write_csv("summary", aggregate, prefix=TOTAL_PREFIX)
    write_csv("per_subject", participant_rows, prefix=TOTAL_PREFIX)


if __name__ == "__main__":
    main()
