"""Study 1: does the classifier need the whole gait cycle, or only its stance phase?

The supervisor's question, 27 December 2026: "have you considered complete gait cycle or only
stance or swing phase data for classification? It is recommended to consider the stance phase data
for classification as this phase precedes the next cycle execution."

What the paper does today. Every feature comes from the WHOLE cycle: run_cycle_combined.py takes
the window (v[k-1], v[k]) between consecutive foot contacts and resamples all eight channels over
it. So the answer to the question as asked is "complete gait cycle", and the recommendation has not
been tested. This script tests it.

Why it matters, and it is not mainly accuracy. A feature vector that spans the whole cycle is not
finished until the cycle is over, so its classification arrives when the cycle it describes has
already happened. A controller cannot set impedance for a cycle it has already executed. A stance
window closes partway through, which is what the supervisor means by "precedes the next cycle
execution": the decision is available with time left to act on it. This script therefore reports
the lead time of each window as well as its accuracy, because a window that loses a little accuracy
and gains a few hundred milliseconds of lead may be the better one for a device.

How stance is cut. CoP and vGRF are never a model input (AGENTS.md) and they are not inputs here
either. The cut uses the event samples the data set already stores: a step runs from CoP valley
v[k-1] to v[k], and the CoP peak p[k-1] recorded inside it is the point of maximum CoP excursion.
Measured over 6,897 healthy steps the peak falls at 0.454 +- 0.069 of the cycle. That is the same
kind of use the cycle boundaries already make of the insole -- segmentation, not input -- but it is
worth saying plainly that it is an insole-derived boundary, so a thigh-band-only device would have
to find it another way.

Four windows are compared, all with the same features, models, folds and seeds:

    full cycle          (v[k-1], v[k])          what the paper reports now
    stance (CoP peak)   (v[k-1], p[k-1])        the supervisor's recommendation, cut at the CoP peak
    stance (first 60%)  first 0.60 of the cycle the textbook stance fraction, no insole peak needed
    swing (CoP peak)    (p[k-1], v[k])          the complement, for contrast

GT has no CoP peak after v[11], so its stance cut uses the measured 0.454 fraction; GI uses p[0],
which lies inside (rise, v[1]).

All four windows are scored on the same 6,176 windows the paper reports, so the only thing that
differs between them is where the features come from.

Prediction, written before the run. Stance should lose a little: the swing phase of a thigh FMG
signal carries the hamstring and quadriceps activity that sets the next step's length, and the
paper's hardest classes are exactly the step-length transitions. The question is how much, and
whether the lead time is worth it. If stance comes within about two points of the full cycle, the
recommendation should be adopted, because a result a controller can act on beats a slightly better
result that arrives too late.

Run:  python -m study1.cycle.run_stance_window   ->  results/cycle_stance_window*.csv
"""
from __future__ import annotations

import collections
import csv
import itertools
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.evaluate import loso_splits, scores  # noqa: E402
from common.labels import CLASSES, cycle_windows, directions, walk_order  # noqa: E402
from study1.cycle.run_cycle import features, resample  # noqa: E402
from study1.cycle.run_cycle_context import CALIBRATION_WALKS, calibrate  # noqa: E402
from study1.cycle.run_cycle_combined import (BASELINE_SAMPLES, MODELS, eligible)  # noqa: E402

RESULTS = ROOT / "results"
STANCE_FRACTION = 0.454        # measured median position of the CoP peak; used where no peak exists
MIN_SAMPLES = 12               # a window shorter than this cannot be resampled meaningfully
WINDOWS = ["full cycle", "stance (CoP peak)", "stance (first 60%)", "swing (CoP peak)"]
DESIGNS = ["one cycle", "+calibration+history"]
RUN_MODELS = ["SVM", "HGB_tuned"]


def peak_in(graph: dict, a: int, b: int) -> int | None:
    """The stored CoP peak lying strictly inside (a, b), if the data set has one there."""
    inside = [p for p in graph["peaks"] if a < p < b]
    return inside[0] if len(inside) == 1 else None


def cut(graph: dict, a: int, b: int, window: str) -> tuple[int, int]:
    """The sample range the features are taken from, for one labelled cycle and one window rule."""
    if window == "full cycle":
        return a, b
    if window == "stance (first 60%)":
        return a, a + max(MIN_SAMPLES, int(round(0.60 * (b - a))))
    p = peak_in(graph, a, b)
    if p is None:                                        # GT, and any cycle with no single peak
        p = a + int(round(STANCE_FRACTION * (b - a)))
    p = min(max(p, a + MIN_SAMPLES), b - MIN_SAMPLES) if b - a > 2 * MIN_SAMPLES else (a + b) // 2
    return (a, p) if window.startswith("stance") else (p, b)


def feature_vector(graph: dict, a: int, b: int) -> np.ndarray:
    """The 128 FMG features of the sample range plus its duration in seconds.

    Duration is the duration of the FEATURE window, not of the cycle. Handing the model the cycle
    duration while showing it only the stance phase would leak the end of a cycle the device has
    not reached yet, which is the very thing the stance window exists to avoid.
    """
    seg = graph["fmg"][a:b + 1] - graph["baseline"]
    return np.append(features(resample(seg), True), (b - a) / 100.0)


def build(graphs: list[dict], dirs: dict, window: str) -> tuple[list[dict], dict]:
    """One row per labelled cycle, features taken from `window`, carrying its two predecessors."""
    order = walk_order(graphs)
    walks = collections.defaultdict(list)
    for key, (block, walk) in order.items():
        walks[(key[0], dirs[key])].append(((block[1], walk), key))
    calibration = {key for lst in walks.values() for _, key in sorted(lst)[:CALIBRATION_WALKS]}

    rows, lead = [], []
    for gi, g in enumerate(graphs):
        key = (g["subject"], g["record"], g["trial"])
        stand_a, stand_b = max(0, g["rise"] - 100), g["rise"]
        f_stand = feature_vector(g, stand_a, stand_b)
        stand_ok = not g["estimated"][stand_a:stand_b + 1].any()
        past = [(f_stand, stand_ok), (f_stand, stand_ok)]
        for position, (label, a, b, _) in enumerate(cycle_windows(g, dirs[key])):
            fa, fb = cut(g, a, b, window)
            # Measured is judged on the WHOLE cycle, not on the samples the cut actually reads.
            # Judging it on the cut looks more generous -- a stance window is not failed by an
            # imputed sample in the swing it never sees, and the first run of this script scored
            # 6,238 stance windows against 6,176 full-cycle ones for exactly that reason -- but it
            # scores the four windows on four different sets, so a difference between them could
            # come from the windows rather than from the cut. The full-cycle mask is the strictest
            # of the four and so is their intersection, which makes this a properly paired test.
            measured = not g["estimated"][a:b + 1].any()
            lead.append((b - fb) / 100.0)                # seconds between the window closing and
            f = feature_vector(g, fa, fb)                # the end of the cycle it describes
            rows.append({
                "graph": gi, "subject": g["subject"], "band": f"{g['subject']}/{g['side']}",
                "trial": f"{key[0]}/{key[1]}#{key[2]}", "label": label,
                "calibration": key in calibration, "measured": measured,
                "f": f, "prev1": past[-1][0], "prev1_ok": past[-1][1],
                "prev2": past[-2][0], "prev2_ok": past[-2][1],
            })
            past.append((f, measured))
    return rows, {"lead_mean_s": float(np.mean(lead)), "lead_sd_s": float(np.std(lead))}


def matrices(rows: list[dict]) -> dict:
    """The design matrices of the two configurations this script compares."""
    bands = np.array([r["band"] for r in rows])
    is_cal = np.array([r["calibration"] for r in rows])
    measured = np.array([r["measured"] for r in rows])
    ok1 = np.array([r["prev1_ok"] for r in rows])
    ok2 = np.array([r["prev2_ok"] for r in rows])
    F = np.array([r["f"] for r in rows])
    P1 = np.array([r["prev1"] for r in rows])
    P2 = np.array([r["prev2"] for r in rows])
    Fc = calibrate(F, bands, is_cal, measured)
    P1c = calibrate(P1, bands, is_cal, measured, ref_from=F)
    P2c = calibrate(P2, bands, is_cal, measured, ref_from=F)
    use1, use2 = (ok1 & measured)[:, None], (ok2 & measured)[:, None]
    D1c, D2c = np.where(use1, Fc - P1c, 0.0), np.where(use2, Fc - P2c, 0.0)
    flags = np.column_stack([ok1.astype(float), ok2.astype(float)])
    return {"one cycle": F, "+calibration+history": np.column_stack([Fc, D1c, D2c, flags])}


def sign_flip_p(d: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation test. With eight subjects all 256 flips are enumerable."""
    d = np.asarray(d, dtype=float)
    obs = abs(d.mean())
    flips = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return float((abs((flips * d).mean(1)) >= obs - 1e-12).mean())


def run(X, y, subjects, scored, trainable, model_name) -> dict:
    """LOSO with the project's splits and metrics. Returns per-subject balanced accuracy and F1."""
    pred = np.empty(len(y), dtype=object)
    for _, train, test in loso_splits(subjects):
        train = train[trainable[train]]
        model = MODELS[model_name]()
        model.fit(X[train], y[train])
        pred[test] = model.predict(X[test])
    per = {s: scores(y[scored & (subjects == s)], pred[scored & (subjects == s)], CLASSES)
           for s in sorted(set(subjects))}
    return per


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    with (ROOT / "datasets" / "healthy_graphs.pkl").open("rb") as fh:
        graphs = pickle.load(fh)
    dirs, _ = directions(graphs)
    graphs, dropped = eligible(graphs, dirs)
    print(f"limb graphs kept: {len(graphs)}; dropped: {dict(dropped)}", flush=True)

    summary, per_subject = [], {}
    for window in WINDOWS:
        rows, timing = build(graphs, dirs, window)
        subjects = np.array([r["subject"] for r in rows])
        y = np.array([r["label"] for r in rows], dtype=object)
        is_cal = np.array([r["calibration"] for r in rows])
        measured = np.array([r["measured"] for r in rows])
        scored = measured & ~is_cal
        trainable = scored                      # the rule the paper reports
        X_by_design = matrices(rows)
        print(f"\n== {window}: {scored.sum()} scored windows, "
              f"lead {timing['lead_mean_s']:.3f} +- {timing['lead_sd_s']:.3f} s "
              f"before the cycle ends", flush=True)
        for design in DESIGNS:
            for model_name in RUN_MODELS:
                t0 = time.time()
                per = run(X_by_design[design], y, subjects, scored, trainable, model_name)
                ba = np.array([v["balanced_accuracy"] for v in per.values()]) * 100
                f1 = np.array([v["macro_f1"] for v in per.values()]) * 100
                per_subject[(window, design, model_name)] = ba
                summary.append({
                    "window": window, "design": design, "model": model_name,
                    "scored_windows": int(scored.sum()),
                    "lead_mean_s": round(timing["lead_mean_s"], 3),
                    "lead_sd_s": round(timing["lead_sd_s"], 3),
                    "balanced_accuracy_mean": round(ba.mean(), 1), "balanced_accuracy_sd": round(ba.std(), 1),
                    "macro_f1_mean": round(f1.mean(), 1), "macro_f1_sd": round(f1.std(), 1),
                    **{f"recall_{c}": round(float(np.mean([v[f"recall_{c}"] for v in per.values()])) * 100, 1)
                       for c in CLASSES},
                })
                print(f"  {design:22s} {model_name:9s} BA {ba.mean():5.1f} +- {ba.std():4.1f}  "
                      f"F1 {f1.mean():5.1f} +- {f1.std():4.1f}   ({time.time() - t0:.0f}s)", flush=True)

    with (RESULTS / "cycle_stance_window.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)

    # Paired against the full cycle, subject by subject, with the exact permutation test. A paired
    # test is the right one: the same eight folds, the same features, only the window differs.
    paired = []
    for design in DESIGNS:
        for model_name in RUN_MODELS:
            base = per_subject[("full cycle", design, model_name)]
            for window in WINDOWS[1:]:
                d = per_subject[(window, design, model_name)] - base
                paired.append({
                    "design": design, "model": model_name, "window": window,
                    "full_cycle_mean": round(base.mean(), 1),
                    "window_mean": round(per_subject[(window, design, model_name)].mean(), 1),
                    "mean_difference": round(d.mean(), 2), "sd_difference": round(d.std(), 2),
                    "subjects_worse": int((d < 0).sum()), "subjects": len(d),
                    "permutation_p": round(sign_flip_p(d), 4),
                })
    with (RESULTS / "cycle_stance_window_paired.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(paired[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(paired)

    print("\npaired against the full cycle:")
    for r in paired:
        print(f"  {r['design']:22s} {r['model']:9s} {r['window']:20s} "
              f"{r['full_cycle_mean']:5.1f} -> {r['window_mean']:5.1f}  "
              f"{r['mean_difference']:+6.2f} pp  worse in {r['subjects_worse']}/{r['subjects']}  "
              f"p={r['permutation_p']:.4f}")
    print("\nwrote results/cycle_stance_window.csv and results/cycle_stance_window_paired.csv")
