"""Check every figure in the letter's tables against the CSV a run actually wrote.

AGENTS.md: "never report a number that a run did not produce". This script is how that is checked
rather than remembered. It reads the LaTeX source, pulls the mean +- SD pairs out of Tables II and IV,
and looks for each one in the summary CSV it should have come from. A figure with no match is printed;
the exit status is non-zero if any is unmatched.

    python -m study1.cycle.check_letter_numbers [--letter PATH] [--rule scored_only|measured]

It does not check the prose. The prose carries numbers the tables do not (per-class recalls, the
nested figure, the cross-population and direction results); those are verified in TRAINING_PLAN.md
against the files named there.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
LETTER = ROOT / "output" / "pdf" / "FMG_Sensors_Letter_Three_Models_DRAFT.tex"

# Table II's model column says "HGB" for what the summary calls HGB_tuned: every HGB figure in the
# letter is the lr 0.03 / depth 3 model, which is what Methods now states. Both names are accepted so
# that a future table naming them apart still checks.
MODELS = {"SVM": ("SVM",), "HGB": ("HGB_tuned", "HGB")}
PAIR = re.compile(r"([0-9]+\.[0-9])\s*\$\\pm\$\s*([0-9]+\.[0-9])")


def table(src: str, label: str) -> list[str]:
    """The rows of the tabular carrying \\label{label}."""
    i = src.index(f"\\label{{{label}}}")
    body = src[i:src.index("\\end{table}", i)]
    return [r.strip() for r in body.split("\\\\") if PAIR.search(r)]


def summary(name: str) -> list[dict]:
    path = RESULTS / name
    if not path.exists():
        sys.exit(f"{path} not found; run the script that writes it first")
    return list(csv.DictReader(path.open()))


def pairs_of(rows: list[dict]) -> set[tuple[str, str, str, str]]:
    """(model, BA mean, BA sd, F1 mean) triples the file supports, as formatted strings."""
    out = set()
    for r in rows:
        out.add((r["model"],
                 f'{float(r["balanced_accuracy_mean"]):.1f}', f'{float(r["balanced_accuracy_sd"]):.1f}',
                 f'{float(r["macro_f1_mean"]):.1f}'))
    return out


def check(rows: list[str], supported: set, where: str) -> list[str]:
    bad, model = [], None
    for row in rows:
        cells = [c.strip() for c in row.split("&")]
        for c in cells:
            c = c.replace("\\textbf{", "").strip("} ")
            if c in MODELS or any(c.startswith(m) for m in MODELS):
                model = next(m for m in MODELS if c.startswith(m))
        found = PAIR.findall(row)
        if not found or model is None:
            continue
        (ba_m, ba_s) = found[0]
        f1_m = found[1][0] if len(found) > 1 else None
        if not any((alias, ba_m, ba_s, f1_m) in supported for alias in MODELS[model]):
            bad.append(f"{where}: {model} {ba_m} +- {ba_s} (F1 {f1_m}) matches no row")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--letter", type=Path, default=LETTER)
    ap.add_argument("--rule", choices=("scored_only", "measured"), default="scored_only",
                    help="which training rule the letter's healthy table is reported under")
    args = ap.parse_args()

    src = args.letter.read_text()
    prefix = "cycle_combined_summary.csv" if args.rule == "measured" else f"cycle_combined_{args.rule}_summary.csv"
    problems, checked = [], 0
    for label, name, csv_name in (("tab:h", "Table II", prefix),
                                  ("tab:amp", "Table IV", "cycle_amputee_summary.csv")):
        rows = table(src, label)
        checked += len(rows)
        print(f"{name}: {len(rows)} rows against {csv_name}")
        problems += check(rows, pairs_of(summary(csv_name)), name)

    for p in problems:
        print(p)
    print(f"\n{checked} rows checked, {len(problems)} unmatched, in {args.letter.name} "
          f"against the {args.rule} files")
    sys.exit(1 if problems else 0)
