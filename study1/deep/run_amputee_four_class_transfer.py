"""Check four-class healthy transfer with and without unlabelled target calibration."""
from __future__ import annotations

import argparse
import hashlib
import pickle

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from common.build_dataset import AMPUTEE, OUT, ROOT
from common.evaluate import confusion, within_subject_splits
from common.labels import directions
from study1.cycle.run_transitions import history
from study1.deep.run_amputee_four_class import CLASSES, fit, measured_phase_rows, report
from study1.deep.run_healthy_hgb import PRIMARY, prepare_graphs, representations, trial_key, write_csv
from study1.realtime.run_realtime import calibration_trials

PREFIX = ROOT / "results" / "deep_amputee_four_class_transfer"
TARGET_CALIBRATION_WALKS = 4


def band_ids(sources):
    return np.array([f"{graph['subject']}/{graph['side']}" for graph in sources])


def healthy_references(graphs):
    labels, _ = directions(graphs)
    graphs, _ = prepare_graphs(graphs, labels)
    reserved = calibration_trials(graphs, labels)
    rows, sources, _ = measured_phase_rows(graphs)
    is_cal = np.array([trial_key(graph) in reserved for graph in sources])
    features = representations(rows, band_ids(sources), is_cal)
    y = np.array([row["label"] for row in rows])[~is_cal]
    return (
        fit(features["history"][~is_cal], y),
        fit(features[PRIMARY][~is_cal], y),
        int(is_cal.sum()),
        len(y),
    )


def target_predictions(graphs, subject, raw_model, calibrated_model):
    rows, sources, _ = measured_phase_rows(graphs)
    keys = [trial_key(graph) for graph in sources]
    trials = np.array(["/".join(map(str, key)) for key in keys])
    bands = band_ids(sources)
    y = np.array([row["label"] for row in rows])
    raw = raw_model.predict(history(rows))
    calibrated = np.full(len(y), "", dtype=y.dtype)
    audit = []
    if len(set(trials)) < 5:
        raise ValueError(f"{subject}: whole-walk transfer check needs five eligible walks")
    for name, train, test in within_subject_splits(np.repeat(subject, len(y)), trials):
        candidate = sorted({keys[i] for i in train})
        calibration_keys = set(candidate[:TARGET_CALIBRATION_WALKS])
        is_cal = np.array([key in calibration_keys for key in keys])
        if (np.any(is_cal[test]) or set(trials[train]) & set(trials[test])
                or np.any(calibrated[test] != "")):
            raise ValueError(f"Overlapping target calibration or scored walks in {name}")
        features = representations(rows, bands, is_cal)[PRIMARY]
        calibrated[test] = calibrated_model.predict(features[test])
        audit.append({"subject": subject, "fold": name, "calibration_walks": len(calibration_keys),
                      "calibration_windows": int(is_cal.sum()),
                      "calibration_left_windows": int((is_cal & np.char.endswith(bands, "/L")).sum()),
                      "calibration_right_windows": int((is_cal & np.char.endswith(bands, "/R")).sum()),
                      "scored_walks": len(set(trials[test])), "scored_windows": len(test)})
    if np.any(calibrated == ""):
        raise ValueError(f"Missing calibrated predictions for {subject}")
    return y, np.array([graph["side"] for graph in sources]), trials, raw, calibrated, audit


def paired_walk_intervals(subject, y, sides, trials, direct, adapted):
    """Bootstrap within this person, preserving both sides of every sampled walk."""
    rng = np.random.default_rng(0)
    rows = []
    for side in ("both", "L", "R"):
        use = np.ones(len(y), dtype=bool) if side == "both" else sides == side
        walks = sorted(set(trials[use]))
        if not walks:
            continue
        pre, post = [], []
        for walk in walks:
            mask = use & (trials == walk)
            pre.append(confusion(y[mask], direct[mask], CLASSES))
            post.append(confusion(y[mask], adapted[mask], CLASSES))
        draw = rng.integers(len(walks), size=(10_000, len(walks)))
        matrices = [np.asarray(item)[draw].sum(axis=1) for item in (pre, post)]
        support = matrices[0].sum(axis=2)
        valid = np.all(support > 0, axis=1)
        if not valid.any():
            raise ValueError(f"No complete-class bootstrap resamples for {subject}/{side}")
        scores = [np.mean(np.diagonal(matrix[valid], axis1=1, axis2=2) / support[valid], axis=1)
                  for matrix in matrices]
        low, high = np.quantile((scores[1] - scores[0]) * 100, (0.025, 0.975))
        rows.append({"subject": subject, "side": side, "walks": len(walks),
                     "complete_class_bootstrap_draws": int(valid.sum()),
                     "calibration_ba_change_ci_low_pp": low, "calibration_ba_change_ci_high_pp": high})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    healthy = (OUT / "healthy_graphs.pkl").read_bytes()
    amputee = (OUT / "amputee_phase_graphs.pkl").read_bytes()
    healthy_graphs, amputee_graphs = pickle.loads(healthy), pickle.loads(amputee)
    summaries, matrices, audit, intervals = [], [], [], []
    with threadpool_limits(limits=args.threads):
        raw, calibrated, source_reserved, source_fit = healthy_references(healthy_graphs)
        metadata = {
            "dataset_sha256": hashlib.sha256(amputee).hexdigest(),
            "healthy_dataset_sha256": hashlib.sha256(healthy).hexdigest(),
            "sklearn_version": sklearn.__version__,
            "healthy_calibration_windows": source_reserved,
            "healthy_training_windows": source_fit,
        }
        for subject in AMPUTEE:
            selected = [g for g in amputee_graphs if g["subject"] == subject]
            y, sides, trials, direct, adapted, folds = target_predictions(selected, subject, raw, calibrated)
            rows, matrix = report(subject, y, sides, trials,
                                  {"healthy_direct": direct, "healthy_unlabelled_calibration": adapted}, metadata)
            summaries.extend(rows)
            matrices.extend(matrix)
            audit.extend(folds)
            intervals.extend(paired_walk_intervals(subject, y, sides, trials, direct, adapted))
            for row in rows:
                print(f"{subject} {row['side']} {row['model']}: "
                      f"BA {row['balanced_accuracy_pct']:.2f}%, macro-F1 {row['macro_f1_pct']:.2f}%", flush=True)
    for name, rows in (("summary", summaries), ("confusion", matrices), ("calibration_folds", audit),
                       ("paired_walk_intervals", intervals)):
        write_csv(name, rows, prefix=PREFIX)


if __name__ == "__main__":
    main()
