"""Re-run only the primary healthy HGB LOSO model in the active sklearn version."""
from __future__ import annotations

import argparse
import hashlib
import pickle
import platform
from time import perf_counter

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from common.build_dataset import OUT, ROOT
from common.evaluate import loso_splits
from common.labels import directions
from study1.cycle.run_cycle_combined import build as build_cycle_rows, eligible
from study1.cycle.run_cycle_context import calibrate
from study1.deep.run_healthy_hgb import PRIMARY, evaluate, summarize, write_csv
from study1.deep.tune_healthy_transition_decisions import cohort


def array_digest(*arrays):
    """Hash ordered inputs as well as labels and fold membership."""
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(repr((array.dtype.str, array.shape)).encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def cycle_layout_cohort(graphs):
    """Use the corrected cycle-track layout with the same scored-only policy."""
    labels, _ = directions(graphs)
    graphs, _ = eligible(graphs, labels)
    rows = build_cycle_rows(graphs, labels)
    people = np.array([row["subject"] for row in rows])
    bands = np.array([row["band"] for row in rows])
    measured = np.array([row["measured"] for row in rows])
    calibration = np.array([row["calibration"] for row in rows])
    reference = np.array([row["f"] for row in rows])
    current = calibrate(reference, bands, calibration, measured)
    history = []
    flags = []
    for lag in ("prev1", "prev2"):
        ok = np.array([row[f"{lag}_ok"] for row in rows])
        prior = np.array([row[lag] for row in rows])
        prior = calibrate(prior, bands, calibration, measured, ref_from=reference)
        history.append(np.where((ok & measured)[:, None], current - prior, 0))
        flags.append(ok.astype(float))
    keep = measured & ~calibration
    X = np.column_stack((current, *history, *flags))[keep]
    y = np.array([row["label"] for row in rows])[keep]
    limbs = np.array([row["graph"] for row in rows])[keep]
    positions = np.array([row["position"] for row in rows])[keep]
    return X, y, people[keep], int((measured & calibration).sum()), limbs, positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sklearn", required=True)
    parser.add_argument("--cycle-layout", action="store_true",
                        help="Use the corrected cycle-track feature layout with calibration walks reserved.")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.expected_sklearn != sklearn.__version__:
        parser.error(f"expected sklearn {args.expected_sklearn}; found {sklearn.__version__}")
    if args.threads < 1:
        parser.error("--threads must be positive")
    content = (OUT / "healthy_graphs.pkl").read_bytes()
    graphs = pickle.loads(content)
    if args.cycle_layout:
        X, y, people, reserved, limbs, positions = cycle_layout_cohort(graphs)
    else:
        X, y, people, reserved, limbs, positions = cohort(graphs, include_sequences=True)
    metadata = {
        "model": "HGB", "config": PRIMARY, "protocol": "LOSO", "labels": "provisional",
        "dataset_sha256": hashlib.sha256(content).hexdigest(),
        "ordered_inputs_sha256": array_digest(X, y, people, limbs, positions),
        "calibration_windows": reserved,
        "sklearn_version": sklearn.__version__, "numpy_version": np.__version__,
        "scipy_version": scipy.__version__, "python_version": platform.python_version(),
    }
    print(f"sklearn {sklearn.__version__}: {len(y)} scored windows, {reserved} calibration windows, "
          f"input digest {metadata['ordered_inputs_sha256']}", flush=True)
    start = perf_counter()
    with threadpool_limits(limits=args.threads):
        pred = evaluate(X, y, people, limbs, list(loso_splits(people)), "LOSO")
    summary, by_subject, matrix = summarize(y, pred, people, metadata)
    layout = "cycle_layout_" if args.cycle_layout else ""
    prefix = ROOT / "results" / f"deep_healthy_hgb_{layout}sklearn_{sklearn.__version__.replace('.', '_')}"
    for suffix, rows in (("summary", [summary]), ("per_subject", by_subject), ("confusion", matrix)):
        write_csv(suffix, rows, prefix=prefix)
    print(f"BA {summary['balanced_accuracy_mean']:.2f}% +/- {summary['balanced_accuracy_sd']:.2f}, "
          f"macro-F1 {summary['macro_f1_mean']:.2f}% ({perf_counter() - start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
