"""Study 1: how much of the healthy decision boundary survives amputation?

Model H is trained on all eight healthy participants and applied, unchanged, to each amputee
participant. This is the cross-population row of the letter: a prosthesis shipped with a model
trained on able-bodied walkers, before it has seen its own user.

Two conditions, which differ only in where the per-feature scale comes from:

* `healthy scaling` -- the amputee features are standardised with the statistics of the healthy
  calibration windows, pooled. This is the model with no access to its user at all.
* `own calibration` -- they are standardised per band with that participant's own calibration walks,
  exactly as Model H standardises a healthy band. The calibration walks carry no labels and are never
  scored, so this costs the user two walks and no annotation; it is available on day one.

The difference between the two is what a short unsupervised calibration buys when the user's body no
longer matches the training population.

The direction is still unconfirmed, and here it matters
-------------------------------------------------------
In `run_amputee_models.py` the assumed direction cancels, because flipping it renames the classes of
the training set and the test set together. Here it does not: the model is trained on healthy data
whose class names are fixed, so flipping the amputee labels genuinely changes the score. Both
hypotheses are therefore run, and the pair brackets the true value rather than naming it.

`run_direction_probe.py` found that the healthy short/long boundary separates nothing on amputee
thigh FMG -- every one of the 42 amputee walks had a smaller margin than the weakest 5% of healthy
walks. The expectation here is therefore set in advance: the step-length classes should be near
chance whatever the direction, and whatever accuracy survives should sit in GI and GT, which do not
depend on the direction at all. The GI and GT recalls are the part of this table that no labelling
question can touch.

Limb roles are unconfirmed, so sides are reported as L, R and both pooled. Windows the builder flags
as partly synthesised are removed exactly as in `run_amputee_models.py`, so the two tables score the
same amputee windows.

Run:  python -m study1.cycle.run_cross_population   ->  results/cycle_cross_population_*.csv
"""
from __future__ import annotations

import csv
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.evaluate import confusion, scores  # noqa: E402
from common.labels import CLASSES, directions, walk_order  # noqa: E402
from study1.cycle.run_amputee_models import (  # noqa: E402
    DATASET, HYPOTHESES, directions_from, drop_flagged_windows)
from study1.cycle.run_cycle_combined import MODELS, build, eligible  # noqa: E402
from study1.cycle.run_cycle_context import calibrate  # noqa: E402

RESULTS = ROOT / "results"
# aligned_flipped is only the self-check of run_amputee_models and is not a separate hypothesis here.
TESTED = {k: v for k, v in HYPOTHESES.items() if k != "aligned_flipped"}


def parts(rows: list[dict]) -> dict:
    return {"bands": np.array([r["band"] for r in rows]),
            "is_cal": np.array([r["calibration"] for r in rows]),
            "measured": np.array([r["measured"] for r in rows]),
            "ok1": np.array([r["prev1_ok"] for r in rows]),
            "ok2": np.array([r["prev2_ok"] for r in rows]),
            "F": np.array([r["f"] for r in rows]),
            "P1": np.array([r["prev1"] for r in rows]),
            "P2": np.array([r["prev2"] for r in rows])}


def combined(p: dict, scaler) -> np.ndarray:
    """The +calibration+history design matrix, with `scaler` deciding where the scale comes from."""
    Fc, P1c, P2c = scaler(p["F"], p["F"]), scaler(p["P1"], p["F"]), scaler(p["P2"], p["F"])
    use1, use2 = (p["ok1"] & p["measured"])[:, None], (p["ok2"] & p["measured"])[:, None]
    return np.column_stack([Fc, np.where(use1, Fc - P1c, 0.0), np.where(use2, Fc - P2c, 0.0),
                            p["ok1"].astype(float), p["ok2"].astype(float)])


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()

    with (ROOT / "datasets" / "healthy_graphs.pkl").open("rb") as fh:
        healthy_graphs = pickle.load(fh)
    h_dirs, _ = directions(healthy_graphs)
    healthy_graphs, _ = eligible(healthy_graphs, h_dirs)
    h_rows = build(healthy_graphs, h_dirs)          # the expensive step; built once
    h = parts(h_rows)

    per_band = lambda X, ref: calibrate(X, h["bands"], h["is_cal"], h["measured"], ref_from=ref)
    X_train = combined(h, per_band)
    y_train = np.array([r["label"] for r in h_rows], dtype=object)
    fit_on = h["measured"] & ~h["is_cal"]
    print(f"healthy training set: {fit_on.sum()} windows of {len(y_train)} "
          f"({h['is_cal'].sum()} in calibration walks)", flush=True)

    # The pooled healthy calibration statistics: the only thing a model with no user knows.
    ref = h["F"][h["is_cal"]]
    h_mean, h_sd = ref.mean(0), ref.std(0)

    with DATASET.open("rb") as fh:
        all_amputee = pickle.load(fh)
    order = walk_order(all_amputee)

    summary = []
    for hypothesis, first_walk in TESTED.items():
        a_dirs = directions_from(order, first_walk)
        graphs, _ = eligible(all_amputee, a_dirs)
        a_rows = build(graphs, a_dirs)
        flagged = drop_flagged_windows(a_rows, graphs)   # synthesised terminal windows, as in A-I/A-II
        a = parts(a_rows)
        y = np.array([r["label"] for r in a_rows], dtype=object)
        subject_of = np.array([r["subject"] for r in a_rows])
        side_of = np.array([r["band"].rsplit("/", 1)[1] for r in a_rows])
        scored = a["measured"] & ~a["is_cal"]

        designs = {
            "healthy scaling": combined(a, lambda X, _ref: (X - h_mean) / (h_sd + 1e-6)),
            "own calibration": combined(a, lambda X, ref: calibrate(X, a["bands"], a["is_cal"], a["measured"], ref_from=ref)),
        }
        print(f"\n### {hypothesis}: {scored.sum()} scored amputee windows of {len(y)} "
              f"({flagged} dropped for a synthesised terminal window or last cycle)", flush=True)

        for model_name in ("SVM", "HGB_tuned"):
            model = MODELS[model_name]()
            model.fit(X_train[fit_on], y_train[fit_on])
            for condition, X in designs.items():
                pred = model.predict(X)
                for subject in sorted(set(subject_of)):
                    for side in ("L", "R", "both"):
                        m = scored & (subject_of == subject)
                        if side != "both":
                            m = m & (side_of == side)
                        if not m.any():
                            continue
                        s = scores(y[m], pred[m], CLASSES)
                        summary.append({
                            "hypothesis": hypothesis, "model": model_name, "condition": condition,
                            "subject": subject, "side": side, "scored_windows": int(m.sum()),
                            "balanced_accuracy": round(s["balanced_accuracy"] * 100, 1),
                            "macro_f1": round(s["macro_f1"] * 100, 1),
                            **{k: round(v * 100, 1) for k, v in s.items() if k.startswith("recall_")}})
                        if side == "both":
                            tag = f"{hypothesis}_{condition}_{subject}_{model_name}".replace(" ", "_")
                            np.savetxt(RESULTS / f"cycle_cross_population_{tag}_confusion.csv",
                                       confusion(y[m], pred[m], CLASSES), fmt="%d",
                                       delimiter=",", header=",".join(CLASSES))
                            print(f"  {model_name:9s} {condition:16s} {subject} BA "
                                  f"{s['balanced_accuracy'] * 100:5.1f}  F1 "
                                  f"{s['macro_f1'] * 100:5.1f}  GI {s['recall_GI'] * 100:5.1f}  "
                                  f"GT {s['recall_GT'] * 100:5.1f}  short "
                                  f"{s['recall_short'] * 100:5.1f}  long "
                                  f"{s['recall_long'] * 100:5.1f}", flush=True)

    with (RESULTS / "cycle_cross_population_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    print(f"\nwrote {RESULTS / 'cycle_cross_population_summary.csv'}  ({time.time() - t0:.0f}s)")
