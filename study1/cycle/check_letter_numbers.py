"""Check every figure in the letter's tables against the CSV a run actually wrote.

AGENTS.md: "never report a number that a run did not produce". This script is how that is checked
rather than remembered. It reads the LaTeX source, pulls the mean +- SD pairs out of Tables II and IV,
and looks for each one in the summary CSV it should have come from. A figure with no match is printed;
the exit status is non-zero if any is unmatched.

    python -m study1.cycle.check_letter_numbers [--letter PATH] [--rule scored_only|measured]

It also checks the integer counts in the Methods prose - the scored-example totals and the per-class
breakdowns - against the row sums of the confusion matrices, since those are the figures most likely
to drift silently when a run is repeated.

It also checks the prose figures the tables do not carry: the per-class recalls, the nested-tuning
figure the abstract quotes, the limb agreement, and the cross-population and direction results. What
it still does not check is any number the letter states as arithmetic over two files rather than as a
figure in one (the 958 of the amputee count chain), and the reference claims.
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

# The sentences that state how many examples were scored and how they divide between the classes.
# Each pattern must find exactly one match in the letter; the counts are compared with the row sums
# of the confusion matrices named beside them, which are the true-class counts by construction.
COUNTS = (
    ("healthy",
     r"This leaves (\d+) scored healthy examples: (\d+) GI, (\d+) short, (\d+) long, "
     r"(\d+) S\$\\to\$L, (\d+) L\$\\to\$S and (\d+) GT",
     ["cycle_combined_plus_calibrationplus_history_HGB_tuned_LOSO_confusion.csv"]),
    ("amputee pooled",
     r"yielding (\d+) scored examples with both limbs pooled: (\d+) GI, (\d+) short, (\d+) long, "
     r"(\d+) S\$\\to\$L, (\d+) L\$\\to\$S and (\d+) GT",
     ["cycle_amputee_aligned_Sub01_A_HGB_tuned_confusion.csv",
      "cycle_amputee_aligned_Sub02_A_HGB_tuned_confusion.csv"]),
)


# Per-class recalls the prose quotes. Each entry is a sentence fragment with the figures replaced by
# a lookup: (file, row key, field). The row key matches on the columns named in KEY_FIELDS of that
# file. These are the figures that have gone wrong most often, because unlike the tables nothing was
# comparing them with anything.
H = "cycle_combined_{rule}_summary.csv"
X = "cycle_cross_population_summary.csv"
A = "cycle_channel_ablation_scored_only_paired.csv"
D = "cycle_direction_probe_transfer.csv"
L = "cycle_limb_agreement.csv"
# The nested-tuning comparison. Until 26 Dec the letter quoted the frozen-setting figure as its
# headline and this file went unchecked, which let the abstract carry a number whose two
# hyper-parameters had been chosen over all eight participants -- the one thing AGENTS.md says
# must never happen. The quoted figure now comes from the nested row, so it is checked.
T = "cycle_combined_tuning_{rule}_summary.csv"


def _rule_file(rule: str) -> str:
    return "cycle_combined_summary.csv" if rule == "measured" else H.format(rule=rule)


def prose_checks(rule: str) -> tuple:
    h = _rule_file(rule)
    t = T.format(rule=rule)
    one = ("one cycle", "HGB_tuned", "LOSO")
    cal = ("+calibration", "HGB_tuned", "LOSO")
    his = ("+calibration+history", "HGB_tuned", "LOSO")
    return (
        # The two classifiers the letter names but does not table. Methods promises four; Table II
        # shows two; this sentence is what makes the promise true, so it is checked like the rest.
        (r"LDA and the random forest, on the same features and folds, reach ([\d.]+) and ([\d.]+)",
         [(h, ("+calibration+history", "LDA", "LOSO"), "balanced_accuracy_mean"),
          (h, ("+calibration+history", "RF", "LOSO"), "balanced_accuracy_mean")]),
        # the calibration/history split, stated in the Abstract and argued in the Discussion
        (r"across participants it falls to ([\d.]+) and ([\d.]+)\\,\\%",
         [(h, one, "recall_short"), (h, one, "recall_long")]),
        (r"lift those recalls to ([\d.]+) and ([\d.]+)\\,\\%",
         [(h, cal, "recall_short"), (h, cal, "recall_long")]),
        (r"lifts the two transition recalls from ([\d.]+) and ([\d.]+)\\,\\% only to ([\d.]+) and "
         r"([\d.]+)\\,\\%, whereas adding the cycle history takes them to ([\d.]+) and ([\d.]+)",
         [(h, one, "recall_short_to_long"), (h, one, "recall_long_to_short"),
          (h, cal, "recall_short_to_long"), (h, cal, "recall_long_to_short"),
          (h, his, "recall_short_to_long"), (h, his, "recall_long_to_short")]),
        # cross-population transfer
        (r"reaches ([\d.]+) and ([\d.]+)\\,\\% BA on A1 and A2 \(HGB; SVM ([\d.]+) and ([\d.]+)\\,\\%\)",
         [(X, ("aligned", "HGB_tuned", "healthy scaling", "Sub01_A", "both"), "balanced_accuracy"),
          (X, ("aligned", "HGB_tuned", "healthy scaling", "Sub02_A", "both"), "balanced_accuracy"),
          (X, ("aligned", "SVM", "healthy scaling", "Sub01_A", "both"), "balanced_accuracy"),
          (X, ("aligned", "SVM", "healthy scaling", "Sub02_A", "both"), "balanced_accuracy")]),
        (r"gait initiation, at ([\d.]+) and ([\d.]+)\\,\\% recall",
         [(X, ("aligned", "HGB_tuned", "healthy scaling", "Sub01_A", "both"), "recall_GI"),
          (X, ("aligned", "HGB_tuned", "healthy scaling", "Sub02_A", "both"), "recall_GI")]),
        (r"Gait termination does not \(([\d.]+) and ([\d.]+)\\,\\%\)",
         [(X, ("aligned", "HGB_tuned", "healthy scaling", "Sub01_A", "both"), "recall_GT"),
          (X, ("aligned", "HGB_tuned", "healthy scaling", "Sub02_A", "both"), "recall_GT")]),
        # the channel ablation. The letter writes the anterior-3 loss without its sign, so the
        # pattern reads the magnitude and the file's value is negated before comparing.
        (r"\(S3--S6, \$\+([\d.]+)\\pm([\d.]+)\$ points paired\)",
         [(A, ("HGB_tuned", "posterior_4_S3_S4_S5_S6"), "mean_difference"),
          (A, ("HGB_tuned", "posterior_4_S3_S4_S5_S6"), "sd_difference")]),
        # the direction probe: the two margins, and the count of healthy walks it recovers
        (r"recovers all (\d+) healthy directions with the participant held out",
         [(D, ("fmg_only",), "healthy_walks:0")]),
        (r"median absolute margin falls to ([\d.]+) against ([\d.]+), below the weakest 5\\% of "
         r"healthy walks for all (\d+)",
         [(D, ("fmg_only",), "amputee_median_abs_margin:3"),
          (D, ("fmg_only",), "healthy_median_abs_margin:2"),
          (D, ("fmg_only",), "amputee_walks:0")]),
        (r"lose \$([\d.]+)\\pm([\d.]+)\$ on seven of the eight \(\$p=([\d.]+)\$\)",
         [(A, ("HGB_tuned", "anterior_3_S1_S2_S8"), "-mean_difference"),
          (A, ("HGB_tuned", "anterior_3_S1_S2_S8"), "sd_difference"),
          (A, ("HGB_tuned", "anterior_3_S1_S2_S8"), "p_two_tailed:3")]),
        # The second limb as an independent check on the direction rule. Both figures lived only in
        # a docstring until 26 Dec; check_limb_agreement.py now writes them. The denominators are
        # walks where BOTH limbs gave clear evidence, which is why they are 271 and 12 rather than
        # the 296 and 42 walks that have two limbs at all.
        # The figure the abstract quotes, and the library default the gain is measured from. Both
        # live in the nested-tuning summary, not in the ladder: the ladder shares one frozen setting.
        (r"training participants only, gives the ([\d.]+)\\,\$\\pm\$\\,([\d.]+)\\,\\%",
         [(t, ("nested tuned",), "balanced_accuracy_mean"),
          (t, ("nested tuned",), "balanced_accuracy_sd")]),
        (r"Against the library defaults \(([\d.]+)\\,\$\\pm\$\\,([\d.]+)\\,\\%\)",
         [(t, ("sklearn default",), "balanced_accuracy_mean"),
          (t, ("sklearn default",), "balanced_accuracy_sd")]),
        (r"balanced accuracy of ([\d.]+)\\,\$\\pm\$\\,([\d.]+)\\,\\% for an unseen healthy",
         [(t, ("nested tuned",), "balanced_accuracy_mean"),
          (t, ("nested tuned",), "balanced_accuracy_sd")]),
        (r"to ([\d.]+)\\,\$\\pm\$\\,([\d.]+)\\,\\%, with gait initiation",
         [(t, ("nested tuned",), "balanced_accuracy_mean"),
          (t, ("nested tuned",), "balanced_accuracy_sd")]),
        (r"the limbs agree in (\d+) of (\d+) healthy walks but in (\d+) of (\d+) amputee walks",
         [(L, ("healthy",), "walks_limbs_agree:0"), (L, ("healthy",), "walks_both_limbs_clear:0"),
          (L, ("amputee",), "walks_limbs_agree:0"), (L, ("amputee",), "walks_both_limbs_clear:0")]),
    )


KEY_FIELDS = {
    "cycle_channel_ablation_scored_only_paired.csv": ("model", "subset"),
    "cycle_direction_probe_transfer.csv": ("input",),
    "cycle_limb_agreement.csv": ("population",),
    "cycle_combined_summary.csv": ("config", "model", "protocol"),
    "cycle_combined_scored_only_summary.csv": ("config", "model", "protocol"),
    "cycle_combined_tuning_summary.csv": ("settings",),
    "cycle_combined_tuning_scored_only_summary.csv": ("settings",),
    "cycle_cross_population_summary.csv": ("hypothesis", "model", "condition", "subject", "side"),
}


def lookup(name: str, key: tuple, field: str) -> str:
    """The field of that row, rounded as the letter prints it.

    A leading '-' negates (the letter writes a loss as a positive magnitude); a trailing ':N' sets
    the number of decimals, which is 1 by default.
    """
    negate = field.startswith("-")
    field = field.lstrip("-")
    field, _, places = field.partition(":")
    path = RESULTS / name
    if not path.exists():
        sys.exit(f"{path} not found; run the script that writes it first")
    fields = KEY_FIELDS[name]
    for r in csv.DictReader(path.open()):
        if tuple(r[f] for f in fields) == key:
            value = -float(r[field]) if negate else float(r[field])
            return f'{value:.{int(places) if places else 1}f}'
    sys.exit(f"{name}: no row {key}")


def check_prose(src: str, rule: str) -> tuple[list[str], int]:
    bad, checked = [], 0
    for pattern, sources in prose_checks(rule):
        found = re.findall(pattern, src)
        if len(found) != 1:
            bad.append(f"prose: {len(found)} matches for {pattern[:48]!r} - "
                       f"reword the pattern or the letter")
            continue
        # findall returns a bare string, not a 1-tuple, when the pattern has a single group
        said = [found[0]] if isinstance(found[0], str) else list(found[0])
        want = [lookup(*s) for s in sources]
        checked += len(want)
        if said != want:
            bad.append(f"prose: letter says {said}, the files give {want} "
                       f"(for {pattern[:48]!r})")
    return bad, checked


def true_counts(names: list[str]) -> list[int]:
    """Row sums of the given confusion matrices, added together."""
    total = [0] * 6
    for name in names:
        path = RESULTS / name
        if not path.exists():
            sys.exit(f"{path} not found; run the script that writes it first")
        rows = [r for r in csv.reader(path.open()) if r and not r[0].startswith("#")]
        for i, row in enumerate(rows):
            total[i] += sum(int(x) for x in row)
    return total


def check_counts(src: str) -> tuple[list[str], int]:
    bad, checked = [], 0
    for where, pattern, files in COUNTS:
        found = re.findall(pattern, src)
        if len(found) != 1:
            bad.append(f"{where}: the sentence stating the counts was not found "
                       f"({len(found)} matches) - reword the pattern or the letter")
            continue
        said = [int(x) for x in found[0]]
        got = true_counts(files)
        checked += 1
        if said[0] != sum(got):
            bad.append(f"{where}: letter says {said[0]} scored, the matrices sum to {sum(got)}")
        if said[1:] != got:
            bad.append(f"{where}: letter says per-class {said[1:]}, the matrices give {got}")
    return bad, checked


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
                                  ("tab:amp", "Table III", "cycle_amputee_summary.csv")):
        rows = table(src, label)
        checked += len(rows)
        print(f"{name}: {len(rows)} rows against {csv_name}")
        problems += check(rows, pairs_of(summary(csv_name)), name)

    count_problems, n_counts = check_counts(src)
    print(f"Methods counts: {n_counts} sentences against the confusion matrices")
    problems += count_problems

    prose_problems, n_prose = check_prose(src, args.rule)
    print(f"Prose recalls:  {n_prose} figures against the summaries")
    problems += prose_problems

    for p in problems:
        print(p)
    print(f"\n{checked} table rows, {n_counts} count sentences and {n_prose} prose figures checked, "
          f"{len(problems)} unmatched, in {args.letter.name} "
          f"against the {args.rule} files")
    sys.exit(1 if problems else 0)
