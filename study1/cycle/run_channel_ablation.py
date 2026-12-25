"""Study 1, per-gait-cycle track: how much of the headline result needs all eight channels.

Why this exists. Reference r12 of the letter (Godiyal and Joshi, IEEE J. Biomed. Health Inform. 25(4)
959-968, 2021) reports that the best FMG placement for transfemoral amputees is proximal on the thigh
with a minimum of three channels on the anterior part. We use eight around the full circumference and
the letter never says why. From the same group, in a journal of the same family, that is the question
a reviewer asks, and it is answerable from the data we already have.

It is also the kind of result IEEE Sensors Letters asks for. The journal rules out submissions that
bear only on algorithms and not on sensor devices or systems; how many sensing channels a band needs,
and where, is a statement about the band.

Method. The design is the letter's `+calibration+history` representation restricted to a subset of
channels, evaluated by LOSO on the same windows, under the same training rule, with the same two
models. Only the channel columns change, so the comparison is like for like. Features, eligibility,
calibration and scoring are imported from run_cycle_combined.py rather than reimplemented.

    python -m study1.cycle.run_channel_ablation [--train-on scored_only|measured]

Writes results/cycle_channel_ablation_summary.csv (plus per-subject and confusion files per row).
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.evaluate import confusion, loso_splits, scores  # noqa: E402
from common.labels import CLASSES, directions  # noqa: E402
import study1.cycle.run_cycle_combined as C  # noqa: E402

RESULTS = ROOT / "results"

# Channel layout of the 129-feature vector, from run_cycle.features(curve, shape=True):
# six statistics across all channels first (mean, SD, RMS, p90-p10, mean |diff|, slope), each a block
# of eight in channel order, then the ten waveform points per channel channel-major, then duration.
N_CHANNELS, N_STATS, N_POINTS = 8, 6, 10
DURATION = N_STATS * N_CHANNELS + N_POINTS * N_CHANNELS          # index 128


def columns(channels: tuple[int, ...]) -> np.ndarray:
    """Indices of the 129-feature vector belonging to these channels, duration always kept."""
    idx = []
    for c in channels:
        idx += [s * N_CHANNELS + c for s in range(N_STATS)]
        idx += [N_STATS * N_CHANNELS + N_POINTS * c + p for p in range(N_POINTS)]
    return np.array(sorted(idx) + [DURATION])


# S1 rectus femoris, S2 vastus medialis, S3 gracilis/adductor longus, S4 adductor magnus,
# S5 semitendinosus, S6 biceps femoris, S7 iliotibial tract, S8 vastus lateralis, as the letter lists
# them. "Anterior 3" is the subset r12's finding points at.
SUBSETS = {
    "all 8":                       (0, 1, 2, 3, 4, 5, 6, 7),
    "anterior 3 (S1,S2,S8)":       (0, 1, 7),
    "anterior 4 (S1,S2,S7,S8)":    (0, 1, 6, 7),
    "posterior 4 (S3,S4,S5,S6)":   (2, 3, 4, 5),
    "alternating 4 (S1,S3,S5,S7)": (0, 2, 4, 6),
    "S1 alone":                    (0,),
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-on", choices=("measured", "scored_only"), default="scored_only",
                    help="the letter reports scored_only, so that is the default here")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    with (ROOT / "datasets" / "healthy_graphs.pkl").open("rb") as fh:
        graphs = pickle.load(fh)
    dirs, _ = directions(graphs)
    graphs, dropped = C.eligible(graphs, dirs)
    rows = C.build(graphs, dirs)

    subjects = np.array([r["subject"] for r in rows])
    bands = np.array([r["band"] for r in rows])
    y = np.array([r["label"] for r in rows], dtype=object)
    is_cal = np.array([r["calibration"] for r in rows])
    measured = np.array([r["measured"] for r in rows])
    ok1 = np.array([r["prev1_ok"] for r in rows])
    ok2 = np.array([r["prev2_ok"] for r in rows])
    F = np.array([r["f"] for r in rows])
    P1 = np.array([r["prev1"] for r in rows])
    P2 = np.array([r["prev2"] for r in rows])

    scored = measured & ~is_cal
    trainable = measured if args.train_on == "measured" else scored
    print(f"{len(graphs)} limb graphs (dropped {dict(dropped)}); {scored.sum()} scored windows; "
          f"training on {trainable.sum()} ({args.train_on})", flush=True)

    summary = []
    for name, channels in SUBSETS.items():
        cols = columns(channels)
        # Calibrate the restricted columns, exactly as run_cycle_combined does for the full set: the
        # predecessors take the measured windows' statistics so the difference is on one scale.
        f, p1, p2 = F[:, cols], P1[:, cols], P2[:, cols]
        fc = C.calibrate(f, bands, is_cal, measured)
        p1c = C.calibrate(p1, bands, is_cal, measured, ref_from=f)
        p2c = C.calibrate(p2, bands, is_cal, measured, ref_from=f)
        use1, use2 = (ok1 & measured)[:, None], (ok2 & measured)[:, None]
        d1 = np.where(use1, fc - p1c, 0.0)
        d2 = np.where(use2, fc - p2c, 0.0)
        flags = np.column_stack([ok1.astype(float), ok2.astype(float)])
        X = np.column_stack([fc, d1, d2, flags])

        for model_name in ("SVM", "HGB_tuned"):
            t0 = time.time()
            pred = np.empty(len(y), dtype=object)
            for _, train, test in loso_splits(subjects):
                train = train[trainable[train]]
                model = C.MODELS[model_name]()
                model.fit(X[train], y[train])
                pred[test] = model.predict(X[test])

            per = {s: scores(y[scored & (subjects == s)], pred[scored & (subjects == s)], CLASSES)
                   for s in sorted(set(subjects))}
            ba = np.array([v["balanced_accuracy"] for v in per.values()])
            f1 = np.array([v["macro_f1"] for v in per.values()])
            pooled = scores(y[scored], pred[scored], CLASSES)
            row = {"channels": name, "n_channels": len(channels), "n_features": X.shape[1],
                   "model": model_name, "train_on": args.train_on,
                   "balanced_accuracy_mean": round(float(ba.mean()), 1),
                   "balanced_accuracy_sd": round(float(ba.std(ddof=1)), 1),
                   "macro_f1_mean": round(float(f1.mean()), 1),
                   "macro_f1_sd": round(float(f1.std(ddof=1)), 1)}
            row |= {f"recall_{c}": round(100 * pooled["recall"][c], 1) for c in CLASSES}
            summary.append(row)
            print(f"  {name:28s} {model_name:10s} {X.shape[1]:4d} feat  "
                  f"BA {ba.mean():5.1f} +- {ba.std(ddof=1):4.1f}  F1 {f1.mean():5.1f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

            tag = f"{name.split(' (')[0].replace(' ', '_')}_{model_name}"
            with (RESULTS / f"cycle_channel_ablation_{tag}_per_subject.csv").open("w", newline="") as fh:
                w = csv.writer(fh, lineterminator="\n")
                w.writerow(["subject", "balanced_accuracy", "macro_f1"])
                for s, v in per.items():
                    w.writerow([s, round(v["balanced_accuracy"], 1), round(v["macro_f1"], 1)])
            with (RESULTS / f"cycle_channel_ablation_{tag}_confusion.csv").open("w", newline="") as fh:
                csv.writer(fh, lineterminator="\n").writerows(confusion(y[scored], pred[scored], CLASSES))

    out = RESULTS / "cycle_channel_ablation_summary.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    print(f"\nwrote {out}")
