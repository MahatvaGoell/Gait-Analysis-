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
from study1.deep.run_healthy_hgb import PRIMARY, evaluate, summarize, write_csv
from study1.deep.tune_healthy_transition_decisions import cohort


def array_digest(*arrays):
    """Hash ordered inputs as well as labels and fold membership."""
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(repr((array.dtype.str, array.shape)).encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sklearn", required=True)
    args = parser.parse_args()
    if args.expected_sklearn != sklearn.__version__:
        parser.error(f"expected sklearn {args.expected_sklearn}; found {sklearn.__version__}")
    content = (OUT / "healthy_graphs.pkl").read_bytes()
    X, y, people, reserved, limbs, positions = cohort(pickle.loads(content), include_sequences=True)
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
    with threadpool_limits(limits=4):
        pred = evaluate(X, y, people, limbs, list(loso_splits(people)), "LOSO")
    summary, by_subject, matrix = summarize(y, pred, people, metadata)
    prefix = ROOT / "results" / f"deep_healthy_hgb_sklearn_{sklearn.__version__.replace('.', '_')}"
    for suffix, rows in (("summary", [summary]), ("per_subject", by_subject), ("confusion", matrix)):
        write_csv(suffix, rows, prefix=prefix)
    print(f"BA {summary['balanced_accuracy_mean']:.2f}% +/- {summary['balanced_accuracy_sd']:.2f}, "
          f"macro-F1 {summary['macro_f1_mean']:.2f}% ({perf_counter() - start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
