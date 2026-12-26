"""Study 1, per-gait-cycle track: do the two thigh bands sit the same way round?

Every model in this track pools the left and right limb recordings and treats channel i as one
feature on both. That is only correct if both bands are mounted in the same rotational orientation.
Nothing in the protocol sheet, the placement figure or the review template says that they were, and
the figure describes one band on one thigh.

The data can settle it without anyone remembering. A band is a ring of eight sensors, so a remounting
is a rotation of the ring, and wearing the same band the same physical way on the other thigh is a
*reflection* of it, because the limb is mirrored: going round the ring in index order runs
anterior to medial on one leg and anterior to lateral on the other. Within a subject the two thighs
are near mirror images walking the same cycle, so the mean per-channel waveform over the gait cycle
should match channel for channel if, and only if, the mounting agrees.

Part 1 scores all sixteen maps of the ring's symmetry group on the healthy cohort. Part 2 asks the
only question that matters for the paper: if the two bands disagree, does putting them into
correspondence change what a classifier can do? It reruns the LOSO of run_cycle_combined.py with the
right band's channels remapped, against the same folds and the same windows untouched.

A reflection is a relabelling of inputs, not new information and not a label, so nothing here can
leak: the map is fixed before any fold is cut and is the same for every subject.

Run:  python -m study1.cycle.run_band_orientation
      ->  results/cycle_band_orientation.csv        the sixteen maps, per subject
          results/cycle_band_orientation_loso.csv   LOSO with and without the mirror
"""
from __future__ import annotations

import csv
import itertools
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.evaluate import loso_splits, scores  # noqa: E402
from common.labels import directions  # noqa: E402
from study1.cycle.run_cycle_combined import CLASSES, MODELS, build, eligible  # noqa: E402
from study1.cycle.run_cycle_context import calibrate  # noqa: E402

RESULTS = ROOT / "results"
N = 100  # resampled points per gait cycle

# The reflection that fixes channel 1 (0-indexed 0). In the placement figure S1 is rectus femoris and
# S5 is semitendinosus, the two sensors nearest the thigh's own midline, and they are exactly the two
# this map leaves alone. Everything else swaps medial for lateral: S2 vastus medialis with S8 vastus
# lateralis, S3 adductor longus with S7 iliotibial tract, S4 adductor magnus with S6 biceps femoris.
MIRROR = [(0 - i) % 8 for i in range(8)]


def ring_maps() -> dict[str, list[int]]:
    """The sixteen symmetries of a ring of eight: eight rotations and eight reflections."""
    maps = {}
    for r in range(8):
        maps[f"rot{r}"] = [(i + r) % 8 for i in range(8)]
        maps[f"ref{r}"] = [(r - i) % 8 for i in range(8)]
    return maps


def mean_cycle(g: dict) -> np.ndarray | None:
    """Mean z-scored gait cycle of one limb recording, 8 x N, or None if nothing is usable.

    Cycles containing estimated or non-finite FMG are skipped, the same exclusion the models use, so
    no gap-filled sample reaches the comparison. Each cycle is z-scored per channel before averaging
    so that the comparison is of waveform shape and not of sensor gain, which differs between
    sensors and between mountings and is exactly what calibration later removes.
    """
    fmg, est, valleys = g["fmg"], g["estimated"], g["valleys"]
    out = []
    for a, b in zip(valleys[:-1], valleys[1:]):
        if b - a < 20 or est[a:b].any():
            continue
        seg = np.asarray(fmg[a:b], dtype=float)
        if not np.isfinite(seg).all():
            continue
        t = np.linspace(0, 1, b - a)
        grid = np.linspace(0, 1, N)
        r = np.vstack([np.interp(grid, t, seg[:, c]) for c in range(8)])
        sd = r.std(1, keepdims=True)
        if (sd < 1e-9).any():
            continue
        out.append((r - r.mean(1, keepdims=True)) / sd)
    return np.mean(out, 0) if out else None


def orientation_table(graphs: list[dict]) -> tuple[list[dict], np.ndarray, list[str]]:
    """Score every ring map on every subject that has both limbs."""
    per = defaultdict(list)
    for g in graphs:
        w = mean_cycle(g)
        if w is not None:
            per[(str(g["subject"]), str(g["side"]))].append(w)
    mean = {k: np.mean(v, 0) for k, v in per.items()}
    subjects = sorted({s for s, _ in mean if (s, "L") in mean and (s, "R") in mean})

    maps = ring_maps()
    rows, mats = [], []
    for s in subjects:
        L, R = mean[(s, "L")], mean[(s, "R")]
        C = np.array([[np.corrcoef(L[i], R[j])[0, 1] for j in range(8)] for i in range(8)])
        mats.append(C)
        row = {"subject": s}
        for name, perm in maps.items():
            row[name] = round(float(np.mean([C[i, perm[i]] for i in range(8)])), 4)
        rows.append(row)
    return rows, np.mean(mats, 0), subjects


def sign_flip_p(d: np.ndarray) -> float:
    """Exact two-sided permutation p-value. With eight subjects all 256 sign flips are enumerable."""
    obs = abs(d.mean())
    hits = sum(1 for s in itertools.product([1, -1], repeat=len(d))
               if abs((d * np.array(s)).mean()) >= obs - 1e-12)
    return hits / 2 ** len(d)


def mirror_right(graphs: list[dict]) -> list[dict]:
    """Copy of `graphs` with the right band's eight channels put into the left band's order."""
    out = []
    for g in graphs:
        if str(g["side"]) != "R":
            out.append(g)
            continue
        h = dict(g)
        for key in ("fmg", "estimated", "baseline"):
            a = np.asarray(g[key])
            h[key] = a[..., MIRROR] if a.ndim == 1 else a[:, MIRROR]
        out.append(h)
    return out


def loso_balanced_accuracy(graphs, dirs, design: str) -> dict:
    """LOSO balanced accuracy of HGB_tuned on one rung of the ladder, scored_only."""
    rows = build(graphs, dirs)
    subjects = np.array([r["subject"] for r in rows])
    bands = np.array([r["band"] for r in rows])
    y = np.array([r["label"] for r in rows], dtype=object)
    is_cal = np.array([r["calibration"] for r in rows])
    measured = np.array([r["measured"] for r in rows])
    ok1 = np.array([r["prev1_ok"] for r in rows])
    ok2 = np.array([r["prev2_ok"] for r in rows])
    F = np.array([r["f"] for r in rows])

    if design == "one cycle":
        X = F
    else:
        P1, P2 = np.array([r["prev1"] for r in rows]), np.array([r["prev2"] for r in rows])
        Fc = calibrate(F, bands, is_cal, measured)
        P1c = calibrate(P1, bands, is_cal, measured, ref_from=F)
        P2c = calibrate(P2, bands, is_cal, measured, ref_from=F)
        use1, use2 = (ok1 & measured)[:, None], (ok2 & measured)[:, None]
        X = np.column_stack([Fc, np.where(use1, Fc - P1c, 0.0), np.where(use2, Fc - P2c, 0.0),
                             ok1.astype(float), ok2.astype(float)])

    scored = measured & ~is_cal
    pred = np.empty(len(y), dtype=object)
    for _, train, test in loso_splits(subjects):
        train = train[scored[train]]
        pred[test] = MODELS["HGB_tuned"]().fit(X[train], y[train]).predict(X[test])
    per = {s: scores(y[scored & (subjects == s)], pred[scored & (subjects == s)], CLASSES)
           for s in sorted(set(subjects))}
    return {"per_subject": {s: v["balanced_accuracy"] * 100 for s, v in per.items()},
            "scored_windows": int(scored.sum()),
            **{k: round(v * 100, 1) for k, v in scores(y[scored], pred[scored], CLASSES).items()
               if k.startswith("recall_")}}


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    with (ROOT / "datasets" / "healthy_graphs.pkl").open("rb") as fh:
        graphs = pickle.load(fh)
    dirs, _ = directions(graphs)
    graphs, dropped = eligible(graphs, dirs)
    print(f"limb graphs kept {len(graphs)} (dropped {dict(dropped)})", flush=True)

    rows, C, subjects = orientation_table(graphs)
    maps = ring_maps()
    ranked = sorted(maps, key=lambda n: -np.mean([r[n] for r in rows]))
    print(f"\n{'map':8s} {'mean r':>7s} {'sd':>6s}  wins")
    for name in ranked:
        v = np.array([r[name] for r in rows])
        wins = sum(1 for r in rows if max(r[n] for n in maps) == r[name])
        flag = "  <- anatomical mirror" if name == "ref0" else ("  <- identity" if name == "rot0" else "")
        print(f"{name:8s} {v.mean():7.3f} {v.std():6.3f}  {wins}/{len(rows)}{flag}")

    d = np.array([r["ref0"] - r["rot0"] for r in rows])
    p = sign_flip_p(d)
    print(f"\nmirror minus identity: {d.mean():+.3f} +- {d.std(ddof=1):.3f} over {len(d)} subjects, "
          f"positive in {(d > 0).sum()}/{len(d)}, exact permutation p = {p:.4f}")
    print("\nper-channel best match (left band row, right band column)")
    for i in range(8):
        best = int(np.argmax(C[i]))
        mark = "yes" if best == MIRROR[i] else f"no (mirror says S{MIRROR[i] + 1})"
        print(f"  L-S{i + 1} -> R-S{best + 1}  r={C[i, best]:.2f}   on the mirror: {mark}")
    hits = sum(1 for i in range(8) if int(np.argmax(C[i])) == MIRROR[i])
    print(f"  {hits} of 8 channels pick their mirror partner (1 of 8 expected by chance)")

    with (RESULTS / "cycle_band_orientation.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)

    # The summary the paper quotes, written by the run rather than read off its console.
    stats = [
        {"statistic": "mirror_mean_r", "value": round(float(np.mean([r["ref0"] for r in rows])), 3)},
        {"statistic": "identity_mean_r", "value": round(float(np.mean([r["rot0"] for r in rows])), 3)},
        {"statistic": "mirror_minus_identity", "value": round(float(d.mean()), 3)},
        {"statistic": "subjects_mirror_higher", "value": int((d > 0).sum())},
        {"statistic": "subjects", "value": len(rows)},
        {"statistic": "permutation_p", "value": round(p, 3)},
        {"statistic": "channels_on_mirror", "value": hits},
    ]
    with (RESULTS / "cycle_band_orientation_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["statistic", "value"], lineterminator="\n")
        w.writeheader(); w.writerows(stats)

    print("\nDoes it matter to a classifier? LOSO, HGB_tuned, scored_only, same folds.", flush=True)
    out = []
    for design in ("one cycle", "+calibration+history"):
        for label, gs in (("as recorded", graphs), ("right band mirrored", mirror_right(graphs))):
            r = loso_balanced_accuracy(gs, dirs, design)
            ba = np.array(list(r["per_subject"].values()))
            out.append({"design": design, "channels": label,
                        "scored_windows": r["scored_windows"],
                        "balanced_accuracy_mean": round(ba.mean(), 1),
                        "balanced_accuracy_sd": round(ba.std(), 1),
                        **{k: r[k] for k in r if k.startswith("recall_")},
                        **{f"ba_{s}": round(v, 1) for s, v in r["per_subject"].items()}})
            print(f"  {design:22s} {label:20s} BA {ba.mean():5.1f} +- {ba.std():4.1f}", flush=True)

    with (RESULTS / "cycle_band_orientation_loso.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader(); w.writerows(out)
    for design in ("one cycle", "+calibration+history"):
        a, b = [o for o in out if o["design"] == design]
        diff = np.array([b[f"ba_{s}"] - a[f"ba_{s}"] for s in subjects])
        pv = sign_flip_p(diff)
        for o in (a, b):
            o["mirror_minus_as_recorded"] = round(float(diff.mean()), 2)
            o["mirror_better_in"] = int((diff > 0).sum())
            o["permutation_p"] = round(pv, 4)
        print(f"\n{design}: mirrored minus as recorded {diff.mean():+.2f} +- {diff.std(ddof=1):.2f}, "
              f"better in {(diff > 0).sum()}/{len(diff)}, exact p = {pv:.4f}")
    with (RESULTS / "cycle_band_orientation_loso.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader(); w.writerows(out)
    print(f"\nwrote {RESULTS / 'cycle_band_orientation_loso.csv'}")
