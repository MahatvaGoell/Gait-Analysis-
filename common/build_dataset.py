"""Build the Study 1 data set of the healthy subjects from the CoP phase cuts.

For every cut limb graph of Sub01_H..Sub08_H this reads the 100 Hz export, phase_cuts.csv and
stance_segments.csv, and stores:

* the limb's 8 FMG channels for the whole recording, with their estimated-sample flags,
* the event samples: rise out of standing, the twelve CoP valleys v0..v11 and the rest point,
* the quiet-standing FMG baseline (median of the 0.5 s before the rise; available before walking starts).

Nothing is re-detected here: every boundary comes from refine_sub08_h_valleys.py.
CoP and vGRF are not stored; they are never a model input.

Run:  python -m common.build_dataset        ->  datasets/healthy_graphs.pkl
      python -m common.build_dataset --amputee-review -> datasets/amputee_review_inventory.csv
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from refine_sub08_h_valleys import SUBJECTS, parse_csv  # noqa: E402

OUT = ROOT / "datasets"
HEALTHY = [name for name in sorted(SUBJECTS) if name.endswith("_H")]
AMPUTEE = [name for name in sorted(SUBJECTS) if name.endswith("_A")]
STEPS = ["S1", "S2", "S3", "S4", "S5", "T", "L1", "L2", "L3", "L4", "L5"]
BASELINE_SAMPLES = 50


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build() -> list[dict]:
    graphs = []
    for subject in HEALTHY:
        source_root, graphs_root = SUBJECTS[subject]
        valleys: dict[tuple, dict] = {}
        for row in read_rows(graphs_root / "stance_segments.csv"):
            valleys.setdefault((row["record"], int(row["trial"]), row["side"]), {})[row["step"]] = row
        for cut in read_rows(graphs_root / "phase_cuts.csv"):
            if cut["status"] != "cop_valley_cut":
                continue
            key = (cut["record"], int(cut["trial"]), cut["side"])
            steps = valleys[key]
            assert list(steps) == STEPS or sorted(steps) == sorted(STEPS), key
            times, values, estimated = parse_csv(source_root / key[0] / f"trial_{key[1]:02d}_{key[2].lower()}_segmented.csv")
            v = [int(steps[name]["cop_valley_sample"]) for name in STEPS] + [int(steps["L5"]["next_valley_sample"])]
            peaks = [int(steps[name]["cop_peak_sample"]) for name in STEPS]
            rise = int(cut["GI_start_sample"])
            rest = int(np.argmin(np.abs(times - float(cut["rest_s"]))))
            fmg = values[:, :8].astype(np.float32)
            graphs.append({
                "subject": subject, "record": key[0], "trial": key[1], "side": key[2],
                "fmg": fmg, "estimated": estimated[:, :8].copy(),
                "rise": rise, "valleys": v, "peaks": peaks, "rest": rest, "n": len(times),
                "baseline": np.nanmedian(fmg[max(0, rise - BASELINE_SAMPLES):max(rise, 1)], axis=0),
                # CoP excursion of every step (valley to peak), used only to check the walking direction
                "cop_excursion": [abs(float(steps[name]["cop_at_peak"]) - float(steps[name]["cop_at_valley"])) for name in STEPS],
                "review_required": cut.get("review_required") == "1",
                "GT_start_kind": cut.get("GT_start_kind", ""),
            })
    return graphs


def amputee_review_inventory() -> list[dict]:
    """Inventory existing cuts for human review before creating training labels."""
    inventory = []
    for subject in AMPUTEE:
        source_root, graphs_root = SUBJECTS[subject]
        stances = {}
        for row in read_rows(graphs_root / "stance_segments.csv"):
            key = row["record"], int(row["trial"]), row["side"]
            stances.setdefault(key, []).append(row)
        for cut in read_rows(graphs_root / "phase_cuts.csv"):
            record, trial, side = key = cut["record"], int(cut["trial"]), cut["side"]
            steps = stances.get(key, [])
            source = source_root / record / f"trial_{trial:02d}_{side.lower()}_segmented.csv"
            issues = []
            if cut["status"] != "cop_valley_cut":
                issues.append("unresolved_cut")
            if sorted(step["step"] for step in steps) != sorted(STEPS):
                issues.append("missing_or_duplicate_stances")
            if not source.is_file():
                issues.append("missing_signal_export")
            if cut["status"] == "cop_valley_cut":
                if float(cut["rest_s"]) <= float(cut["GT_start_s"]):
                    issues.append("rest_at_or_before_GT_start")
            if any(int(step["fmg_estimated_samples"] or 0) > 0 for step in steps):
                issues.append("stance_contains_estimated_FMG")
            inventory.append({
                "subject": subject, "record": record, "trial": trial, "side": side,
                "cut_status": cut["status"], "stance_rows": len(steps),
                "source_csv": source.relative_to(ROOT).as_posix(),
                "existing_review_flag": cut.get("review_required", ""),
                "existing_notes": cut.get("review_notes", ""),
                "unresolved_reason": cut.get("unresolved_reason", ""),
                "data_checks": "; ".join(issues),
            })
    return inventory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amputee-review", action="store_true",
                        help="Write an inventory of candidate cuts for manual review.")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.amputee_review:
        rows = amputee_review_inventory()
        if not rows:
            raise SystemExit("No amputee phase-cut rows found.")
        path = OUT / "amputee_review_inventory.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} limb records for manual review -> {path.relative_to(ROOT)}")
        return
    graphs = build()
    with (OUT / "healthy_graphs.pkl").open("wb") as f:
        pickle.dump(graphs, f)
    subjects = sorted({g["subject"] for g in graphs})
    print(f"{len(graphs)} cut limb graphs from {len(subjects)} healthy subjects -> datasets/healthy_graphs.pkl")
    for s in subjects:
        print(f"  {s}: {sum(g['subject'] == s for g in graphs)} graphs")


if __name__ == "__main__":
    main()
