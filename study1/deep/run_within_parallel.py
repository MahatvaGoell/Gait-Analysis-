"""Finish the secondary TCN protocol in resumable independent participant jobs."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import pickle

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from common.labels import directions
from study1.deep.run_deep import ROOT, RESULTS, SEEDS, realtime_data, summarize, write_csv
from study1.deep.tune_transitions import run, experiment_signature
from study1.realtime.run_realtime import LABELS


def initialize_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def worker(subject):
    cache = ROOT / "datasets/deep_tuning_cache" / f"tcn_{subject}.npz"
    if cache.exists():
        with np.load(cache) as saved:
            if str(saved["signature"]) == experiment_signature():
                return subject
    with threadpool_limits(limits=1):
        run("tcn", "within-subject", 512, subject=subject)
    return subject


def main():
    with (ROOT / "datasets/healthy_graphs.pkl").open("rb") as f:
        graphs = pickle.load(f)
    dirs, _ = directions(graphs)
    data, _, _, y, people, _, _ = realtime_data(graphs, dirs)
    subjects = sorted(set(people))
    with ProcessPoolExecutor(max_workers=4, initializer=initialize_worker) as pool:
        pending = {pool.submit(worker, subject): subject for subject in subjects}
        for task in as_completed(pending):
            print("Finished and cached", task.result(), flush=True)
    predictions = {seed: np.full(len(y), -1, dtype=int) for seed in SEEDS}
    for subject in subjects:
        mask = people == subject
        with np.load(ROOT / "datasets/deep_tuning_cache" / f"tcn_{subject}.npz") as saved:
            assert str(saved["signature"]) == experiment_signature()
            np.testing.assert_array_equal(saved["y"], y[mask])
            for seed in SEEDS:
                predictions[seed][mask] = saved[f"p{seed}"]
    assert all((pred >= 0).all() for pred in predictions.values())
    prefix = "deep_tuned_tcn_within_subject"
    for suffix in ("choices", "history", "tuning"):
        records = []
        for subject in subjects:
            with (RESULTS / f"{prefix}_part_{subject}_{suffix}.csv").open(encoding="utf-8", newline="") as f:
                records.extend(csv.DictReader(f))
        write_csv(RESULTS / f"{prefix}_{suffix}.csv", records)
    result = summarize({"track": "tcn", "model": "TCN_tuned", "window_ms": 400,
                        "protocol": "within-subject", "epochs": "inner_validation_selected",
                        "batch_size": 512}, y, predictions, people, LABELS, data)
    for suffix, rows in (("summary", [result[0]]), ("seeds", result[1]),
                         ("per_subject", result[2]), ("confusion", result[3])):
        write_csv(RESULTS / f"{prefix}_{suffix}.csv", rows)


if __name__ == "__main__":
    main()
