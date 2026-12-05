"""Additional matched LOSO SVM without duration, which the CNN cannot see."""
import pickle

import numpy as np
from threadpoolctl import threadpool_limits

from common.evaluate import loso_splits
from common.labels import CLASSES, directions
from study1.cycle.run_cycle import MODELS, features
from study1.deep.run_deep import ROOT, RESULTS, cycle_data, summarize, write_csv


def main():
    with (ROOT / "datasets/healthy_graphs.pkl").open("rb") as f:
        graphs = pickle.load(f)
    curves, y, people, _, _ = cycle_data(graphs, directions(graphs)[0])
    x = np.array([features(c, True) for c in curves])
    pred = np.full(len(y), -1, dtype=int)
    with threadpool_limits(limits=1):
        for _, train, test in loso_splits(people):
            model = MODELS["SVM"]()
            model.fit(x[train], y[train])
            pred[test] = model.predict(x[test])
    assert (pred >= 0).all()
    result = summarize({"track": "cycle", "model": "SVM_matched_no_duration", "window_ms": "",
                        "protocol": "LOSO", "epochs": ""}, y, {0: pred}, people, CLASSES)
    for suffix, rows in (("summary", [result[0]]), ("seeds", result[1]),
                         ("per_subject", result[2]), ("confusion", result[3])):
        write_csv(RESULTS / f"deep_svm_no_duration_{suffix}.csv", rows)


if __name__ == "__main__":
    main()
