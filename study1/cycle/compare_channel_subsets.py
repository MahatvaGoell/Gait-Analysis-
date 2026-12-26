"""Paired comparison of each channel subset against the full band, over the held-out participants.

`run_channel_ablation.py` reports each subset's mean balanced accuracy, which is not enough to say
whether a subset is worse: the between-participant SD is 6-8 points, far larger than the differences
between subsets, so the means overlap heavily while the *paired* differences may not. This script
reads the per-subject files that run wrote and reports, for each subset, the mean and SD of the
per-participant difference from the full band, a paired t over the eight folds, and how many folds
the subset loses on.

It writes results/cycle_channel_ablation_<rule>_paired.csv, where <rule> is the --train-on value
and must match the rule the ablation itself was run under.

Two cautions that belong with any number it prints:

- Six subsets were compared on the same folds, so the *best* subset's margin is selected and
  optimistic. The claim a subset supports is "not distinguishable from eight", never "better than
  eight".
- Eight paired observations. A p of 0.06 here is a hint, not a result.

    python -m study1.cycle.compare_channel_subsets
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
BASE = "all_8"
SUBSETS = ("posterior_4_S3_S4_S5_S6", "spread_4_S1_S3_S5_S7",
           "anterior_4_S1_S2_S7_S8", "anterior_3_S1_S2_S8", "S1_alone")
MODELS = ("HGB_tuned", "SVM")


def per_subject(tag: str, model: str, rule: str = "scored_only") -> dict[str, float]:
    path = RESULTS / f"cycle_channel_ablation_{rule}_{tag}_{model}_LOSO_per_subject.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found; run study1.cycle.run_channel_ablation first")
    return {r["subject"]: float(r["balanced_accuracy"]) for r in csv.DictReader(path.open())}


def betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)),
                   -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            c = 1.0 + aa / c
            d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
            c = c if abs(c) > 1e-30 else 1e-30
            h *= d * c
    return h


def two_tailed_p(t: float, df: int) -> float:
    """P(|T| >= |t|) for Student's t, as the regularised incomplete beta I_x(df/2, 1/2)."""
    x = df / (df + t * t)
    a, b = df / 2.0, 0.5
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    if x < (a + 1) / (a + b + 2):
        return math.exp(a * math.log(x) + b * math.log(1 - x) - lbeta) * betacf(a, b, x) / a
    return 1 - math.exp(b * math.log(1 - x) + a * math.log(x) - lbeta) * betacf(b, a, 1 - x) / b


if __name__ == "__main__":
    # The rule is named explicitly and goes in the output file name, matching run_channel_ablation.py.
    # It has to match the rule the ablation was run under: the per-subject files it reads are written
    # per rule, so a mismatch is a FileNotFoundError rather than a wrong number, which is the right
    # failure for this to have.
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-on", choices=("measured", "scored_only"), default="scored_only",
                    help="the letter reports scored_only, so that is the default here")
    args = ap.parse_args()

    out = []
    for model in MODELS:
        base = per_subject(BASE, model, args.train_on)
        subjects = sorted(base)
        n = len(subjects)
        print(f"\n{model}: paired difference from the full band, {n} held-out participants "
              f"(df={n - 1})")
        for tag in SUBSETS:
            v = per_subject(tag, model, args.train_on)
            diffs = [v[s] - base[s] for s in subjects]
            mean = sum(diffs) / n
            sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
            t = mean / (sd / math.sqrt(n)) if sd else float("nan")
            p = two_tailed_p(t, n - 1)
            worse = sum(1 for d in diffs if d < 0)
            print(f"  {tag:26s} {mean:+6.2f} +- {sd:4.2f}   t={t:+5.2f}  p={p:.3f}  "
                  f"worse on {worse}/{n}")
            out.append({"model": model, "subset": tag, "n_participants": n,
                        "mean_balanced_accuracy": round(sum(v[s] for s in subjects) / n, 2),
                        "mean_difference": round(mean, 2), "sd_difference": round(sd, 2),
                        "paired_t": round(t, 2), "p_two_tailed": round(p, 4),
                        "folds_worse": worse})

    path = RESULTS / f"cycle_channel_ablation_{args.train_on}_paired.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"\nwrote {path}")
