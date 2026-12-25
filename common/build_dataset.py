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
      python -m common.build_dataset --amputee-labels REVIEWED.csv -> datasets/amputee_graphs.pkl
      python -m common.build_dataset --amputee-phases REVIEWED.csv -> datasets/amputee_phase_graphs.pkl
"""
from __future__ import annotations

import argparse
import csv
import json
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
REVIEW_FIELDS = ("subject", "record", "trial", "side", "decision", "walking_direction", "limb_role")
DIRECTION_FLIP = {"short_to_long": "long_to_short", "long_to_short": "short_to_long"}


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
                "decision": "", "walking_direction": "", "limb_role": "",
            })
    return inventory


def complete_amputee_review(rows: list[dict], protocol: dict) -> list[dict]:
    """Fill approved rows from confirmed block starts and affected sides."""
    completed = []
    for row in rows:
        if row["decision"].strip().lower() != "approve":
            completed.append(row)
            continue
        subject, record, side = row["subject"].strip(), row["record"].strip(), row["side"].strip().upper()
        participant = protocol.get(subject, {})
        block = participant.get("records", {}).get(record, {})
        first = block.get("trial_1_direction")
        if first not in DIRECTION_FLIP or block.get("alternation_confirmed") is not True:
            raise ValueError(f"{subject}/{record}: need confirmed trial 1 direction and alternation")
        affected = participant.get("amputated_side")
        if affected not in {"L", "R", "both"}:
            raise ValueError(f"{subject}: need a confirmed affected side (L, R or both)")
        trial = int(row["trial"])
        if trial < 1:
            raise ValueError(f"{subject}/{record}: trial numbers must start at 1")
        direction = first if trial % 2 else DIRECTION_FLIP[first]
        role = "amputated" if affected in {side, "both"} else "intact"
        completed.append({**row, "walking_direction": direction, "limb_role": role,
                          "direction_confidence": "confirmed block start and alternation"})
    return completed


def read_amputee_approvals(path: Path, protocol: dict | None = None, *, phase_only: bool = False) -> dict:
    """Load explicit review decisions. Blank and excluded rows do not enter training."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = REVIEW_FIELDS[:5] if phase_only else REVIEW_FIELDS
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing review columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if protocol is not None:
        rows = complete_amputee_review(rows, protocol)
    approvals = {}
    seen, directions, roles = set(), {}, {}
    for row in rows:
        key = row["subject"].strip(), row["record"].strip(), int(row["trial"]), row["side"].strip().upper()
        if key in seen or key[0] not in AMPUTEE or key[2] < 1 or key[3] not in {"L", "R"}:
            raise ValueError(f"Duplicate or invalid review key: {key}")
        seen.add(key)
        decision = row["decision"].strip().lower()
        if decision in {"", "exclude"}:
            continue
        if phase_only:
            if decision != "approve":
                raise ValueError(f"{key}: unknown review decision")
            approvals[key] = None
            continue
        direction = row["walking_direction"].strip().lower()
        role = row["limb_role"].strip().lower()
        if (decision != "approve" or direction not in DIRECTION_FLIP
                or role not in {"amputated", "intact"}):
            raise ValueError(f"{key}: approval needs a confirmed walking direction and a limb role")
        if directions.setdefault(key[:3], direction) != direction:
            raise ValueError(f"{key[:3]}: both limbs must have the same walking direction")
        limb = key[0], key[3]
        if roles.setdefault(limb, role) != role:
            raise ValueError(f"{limb}: limb role differs across approved recordings")
        approvals[key] = direction, role
    return approvals


def build_amputee(reviewed: Path, protocol: dict | None = None, *, phase_only: bool = False) -> list[dict]:
    """Build only reviewed cuts, with signal flags preserved for window screening."""
    approvals = read_amputee_approvals(reviewed, protocol, phase_only=phase_only)
    missing = set(AMPUTEE) - {key[0] for key in approvals}
    if missing:
        raise ValueError(f"No approved limb recordings for {', '.join(sorted(missing))}")
    graphs = []
    remaining = set(approvals)
    for subject in AMPUTEE:
        source_root, graphs_root = SUBJECTS[subject]
        stances = {}
        for row in read_rows(graphs_root / "stance_segments.csv"):
            key = row["record"], int(row["trial"]), row["side"]
            stances.setdefault(key, []).append(row)
        for cut in read_rows(graphs_root / "phase_cuts.csv"):
            record, trial, side = key = cut["record"], int(cut["trial"]), cut["side"]
            review_key = subject, *key
            if review_key not in approvals:
                continue
            if review_key not in remaining:
                raise ValueError(f"Duplicate phase cut for {review_key}")
            remaining.remove(review_key)
            steps = stances.get(key, [])
            if cut["status"] != "cop_valley_cut" or sorted(row["step"] for row in steps) != sorted(STEPS):
                raise ValueError(f"{review_key}: approved cut needs all eleven stances")
            indexed = {row["step"]: row for row in steps}
            steps = [indexed[name] for name in STEPS]
            valleys = [int(row["cop_valley_sample"]) for row in steps]
            peaks = [int(row["cop_peak_sample"]) for row in steps]
            ends = [int(row["next_valley_sample"]) for row in steps]
            rise = int(cut["GI_start_sample"])
            path = source_root / record / f"trial_{trial:02d}_{side.lower()}_segmented.csv"
            times, values, estimated = parse_csv(path)
            rest_s = float(cut["rest_s"])
            if not len(times) or not np.isfinite(rest_s) or not times[0] <= rest_s <= times[-1] + 0.005:
                raise ValueError(f"{review_key}: reviewed rest time is outside the recording")
            rest = int(np.argmin(np.abs(times - rest_s)))
            if (not 0 < rise <= valleys[0]
                    or not all(a < p < b for a, p, b in zip(valleys, peaks, ends))
                    or ends[:-1] != valleys[1:]
                    or not ends[-1] < len(times)):
                raise ValueError(f"{review_key}: reviewed onset or stances are out of order")
            inferred_terminal = cut.get("GT_start_kind") == "landing_time_from_other_limb_rhythm"
            metadata = (protocol or {}).get(subject, {})
            fmg = values[:, :8].astype(np.float32)
            graph = {
                "subject": subject, "record": record, "trial": trial, "side": side,
                "population": subject,
                "fmg": fmg, "estimated": estimated[:, :8].copy(),
                "rise": rise, "valleys": valleys + [ends[-1]], "peaks": peaks,
                "rest": rest, "n": len(times),
                "exclude_gt": inferred_terminal or rest <= ends[-1],
                "exclude_last_cycle": inferred_terminal,
                "baseline": np.nanmedian(fmg[max(0, rise - BASELINE_SAMPLES):rise], axis=0),
            }
            if not phase_only:
                direction, role = approvals[review_key]
                graph.update(walking_direction=direction, limb_role=role,
                             amputation_level=metadata.get("amputation_level"),
                             prosthesis_type=metadata.get("prosthesis_type"))
            graphs.append(graph)
    if remaining:
        raise ValueError(f"Approved recordings missing from phase cuts: {sorted(remaining)}")
    return graphs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--amputee-review", action="store_true",
                      help="Write an inventory of candidate cuts for manual review.")
    mode.add_argument("--amputee-labels", type=Path, metavar="REVIEWED.csv",
                      help="Build the amputee dataset from explicit review decisions.")
    mode.add_argument("--amputee-phases", type=Path, metavar="REVIEWED.csv",
                      help="Build the direction-independent dataset from segmentation approvals.")
    parser.add_argument("--confirmed-protocol", type=Path, metavar="CONFIRMED.json",
                        help="Fill reviewed amputee rows from confirmed block starts and affected sides.")
    args = parser.parse_args()
    if args.confirmed_protocol and not args.amputee_labels:
        parser.error("--confirmed-protocol requires --amputee-labels")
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
    reviewed = args.amputee_labels or args.amputee_phases
    if reviewed:
        phase_only = args.amputee_phases is not None
        try:
            protocol = (json.loads(args.confirmed_protocol.read_text(encoding="utf-8-sig"))
                        if args.confirmed_protocol else None)
            graphs = build_amputee(reviewed, protocol, phase_only=phase_only)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"Amputee dataset not built: {exc}\n")
        path = OUT / ("amputee_phase_graphs.pkl" if phase_only else "amputee_graphs.pkl")
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as handle:
            pickle.dump(graphs, handle)
        temp.replace(path)
        for subject in AMPUTEE:
            print(f"{subject}: {sum(g['subject'] == subject for g in graphs)} approved limb recordings")
        print(f"Saved {path.relative_to(ROOT)}")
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
