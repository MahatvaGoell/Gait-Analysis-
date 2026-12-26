"""Study 1: is the per-side calibration asymmetry a limb effect or a band-orientation artefact?

run_cross_population.py reports that re-centring an amputee band on the participant's own
calibration walks helps the right recording side and hurts the left, in 7 of 8 rows each way. With
the affected side inferred in run_band_orientation.py-adjacent work as R for both participants, that
reads as a mechanism: personal re-centring is what the prosthetic limb needs and what the intact limb
does not. The paper now says so.

There is one other way that an L/R split could arise, and it has nothing to do with amputation.
run_cross_population.py builds the `healthy scaling` reference by pooling every healthy calibration
window -- both bands of all eight participants:

    ref = h["F"][h["is_cal"]];  h_mean, h_sd = ref.mean(0), ref.std(0)

run_band_orientation.py finds the two bands are mirrored, so channel i is not the same muscle on the
two sides. The pooled reference is then a blend of two muscles per channel, and `healthy scaling` is
mis-specified on both sides while `own calibration`, being per band, is not. A reviewer will ask
whether that blend, and not the prosthesis, is what the L/R difference measures.

This script answers it by removing the blend. A third condition standardises each amputee band with
the healthy calibration statistics of the *matching side only*, so the reference is never mixed
across orientations. Everything else -- folds, windows, models, both direction hypotheses -- is
unchanged from run_cross_population.py, which this imports rather than copies.

What each outcome would mean, fixed before the run:

* If the asymmetry survives under the per-side reference, the blend is not its cause and the limb
  explanation stands.
* If it collapses, the paper's new mechanism is an artefact of pooling two mountings and must go.

The prediction is that it survives, because a mirror blend is symmetric: it is wrong by one muscle
on the left and by the mirror muscle on the right, which should damage both sides, not help one and
hurt the other. That is a prediction, not a result, and the run decides it.

Run:  python -m study1.cycle.run_cross_population_sidecheck
      ->  results/cycle_cross_population_sidecheck.csv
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
from common.evaluate import scores  # noqa: E402
from common.labels import CLASSES, directions, walk_order  # noqa: E402
from study1.cycle.run_amputee_models import (  # noqa: E402
    DATASET, directions_from, drop_flagged_windows)
from study1.cycle.run_cross_population import RESULTS, TESTED, combined, parts  # noqa: E402
from study1.cycle.run_cycle_combined import MODELS, build, eligible  # noqa: E402
from study1.cycle.run_cycle_context import calibrate  # noqa: E402


def side_of(bands: np.ndarray) -> np.ndarray:
    return np.array([b.rsplit("/", 1)[1] for b in bands])


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    with (ROOT / "datasets" / "healthy_graphs.pkl").open("rb") as fh:
        healthy_graphs = pickle.load(fh)
    h_dirs, _ = directions(healthy_graphs)
    healthy_graphs, _ = eligible(healthy_graphs, h_dirs)
    h_rows = build(healthy_graphs, h_dirs)
    h = parts(h_rows)
    h_side = side_of(h["bands"])

    per_band = lambda X, ref: calibrate(X, h["bands"], h["is_cal"], h["measured"], ref_from=ref)
    X_train = combined(h, per_band)
    y_train = np.array([r["label"] for r in h_rows], dtype=object)
    fit_on = h["measured"] & ~h["is_cal"]

    # pooled reference, exactly as run_cross_population.py builds it
    ref_all = h["F"][h["is_cal"]]
    pooled = (ref_all.mean(0), ref_all.std(0))
    # and one reference per recording side, which never mixes two mountings
    per_side = {}
    for s in ("L", "R"):
        r = h["F"][h["is_cal"] & (h_side == s)]
        per_side[s] = (r.mean(0), r.std(0))
        print(f"healthy {s} reference from {len(r)} calibration windows", flush=True)

    with DATASET.open("rb") as fh:
        all_amputee = pickle.load(fh)
    order = walk_order(all_amputee)

    rows = []
    for hypothesis, first_walk in TESTED.items():
        a_dirs = directions_from(order, first_walk)
        graphs, _ = eligible(all_amputee, a_dirs)
        a_rows = build(graphs, a_dirs)
        drop_flagged_windows(a_rows, graphs)
        a = parts(a_rows)
        y = np.array([r["label"] for r in a_rows], dtype=object)
        subj = np.array([r["subject"] for r in a_rows])
        a_side = side_of(a["bands"])
        scored = a["measured"] & ~a["is_cal"]

        def pooled_scaler(X, _ref, m=pooled[0], sd=pooled[1]):
            return (X - m) / (sd + 1e-6)

        def sided_scaler(X, _ref):
            """Standardise each window with the healthy statistics of its own recording side."""
            out = np.empty_like(X, dtype=float)
            for s in ("L", "R"):
                m, sd = per_side[s]
                sel = a_side == s
                out[sel] = (X[sel] - m) / (sd + 1e-6)
            return out

        designs = {
            "healthy scaling (pooled)": combined(a, pooled_scaler),
            "healthy scaling (per side)": combined(a, sided_scaler),
            "own calibration": combined(a, lambda X, ref: calibrate(
                X, a["bands"], a["is_cal"], a["measured"], ref_from=ref)),
        }
        print(f"\n### {hypothesis}: {scored.sum()} scored amputee windows", flush=True)

        for model_name in ("SVM", "HGB_tuned"):
            model = MODELS[model_name]().fit(X_train[fit_on], y_train[fit_on])
            got = {}
            for condition, X in designs.items():
                pred = model.predict(X)
                for subject in sorted(set(subj)):
                    for side in ("L", "R", "both"):
                        m = scored & (subj == subject)
                        if side != "both":
                            m = m & (a_side == side)
                        if not m.any():
                            continue
                        ba = scores(y[m], pred[m], CLASSES)["balanced_accuracy"] * 100
                        got[(condition, subject, side)] = ba
                        rows.append({"hypothesis": hypothesis, "model": model_name,
                                     "condition": condition, "subject": subject, "side": side,
                                     "scored_windows": int(m.sum()),
                                     "balanced_accuracy": round(ba, 1)})
            # the quantity the paper reports: what own calibration buys over each reference
            for base in ("healthy scaling (pooled)", "healthy scaling (per side)"):
                for subject in sorted(set(subj)):
                    line = [f"{got[('own calibration', subject, s)] - got[(base, subject, s)]:+6.1f}"
                            for s in ("L", "R", "both")]
                    print(f"  {model_name:9s} vs {base:27s} {subject}  "
                          f"L {line[0]}  R {line[1]}  both {line[2]}", flush=True)

    with (RESULTS / "cycle_cross_population_sidecheck.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)

    # The headline: does the L-hurt / R-help split survive the per-side reference? This is the
    # quantity the paper quotes, so it is written to a file of its own rather than only printed.
    gains = []
    print("\nown calibration minus healthy scaling, averaged over the four model x hypothesis rows")
    print(f"{'reference':30s} {'subject':9s} {'L':>7s} {'R':>7s}")
    for base in ("healthy scaling (pooled)", "healthy scaling (per side)"):
        for subject in sorted({r["subject"] for r in rows}):
            cell = {}
            for side in ("L", "R"):
                d = []
                for hyp in TESTED:
                    for mdl in ("SVM", "HGB_tuned"):
                        f = lambda c: next(r["balanced_accuracy"] for r in rows
                                           if r["hypothesis"] == hyp and r["model"] == mdl
                                           and r["condition"] == c and r["subject"] == subject
                                           and r["side"] == side)
                        d.append(f("own calibration") - f(base))
                cell[side] = float(np.mean(d))
                gains.append({"reference": base, "subject": subject, "side": side,
                              "rows_averaged": len(d),
                              "calibration_gain": round(cell[side], 1)})
            print(f"{base:30s} {subject:9s} {cell['L']:+7.1f} {cell['R']:+7.1f}")

    with (RESULTS / "cycle_cross_population_sidecheck_gain.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(gains[0]), lineterminator="\n")
        w.writeheader(); w.writerows(gains)
    print(f"\nwrote {RESULTS / 'cycle_cross_population_sidecheck.csv'}  ({time.time() - t0:.0f}s)")
