"""Journal-paper tables, emitted from results/ so no figure is ever typed by hand.

main.tex \input{}s these. AGENTS.md forbids reporting a number a run did not produce; generating the
table bodies makes that structural rather than a thing to remember, and a re-run updates the paper.

Run:  python journal/make_tables.py   ->  journal/tables/*.tex
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent / "tables"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["LDA", "RF", "SVM", "HGB", "HGB_tuned"]
SHOWN = ["LDA", "RF", "SVM", "HGB", "HGB$^\\dagger$"]
CONFIGS = [("one cycle", "single cycle"), ("history", "history only"),
           ("+calibration", "calibration only"), ("+calibration+context", "calib.\\ + 1 cycle"),
           ("+calibration+history", "calib.\\ + 2 cycles"),
           ("+calibration+history+order", "\\quad + order filter")]


def rows(name: str) -> list[dict]:
    with (RESULTS / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def one(rs: list[dict], **kw) -> dict:
    hit = [r for r in rs if all(r[k] == v for k, v in kw.items())]
    if len(hit) != 1:
        raise SystemExit(f"expected one row for {kw}, found {len(hit)}")
    return hit[0]


def write(name: str, body: str) -> None:
    """Emit a table body with its final row break stripped.

    \\input of a file whose last token is \\\\ fails: \\\\ scans ahead for an optional [length],
    the scan runs off the end of the input file, and TeX reports "Misplaced \\noalign" at whatever
    follows in the parent -- usually \\bottomrule. Ending a comment character does not help, because
    the file still ends inside the scan. So the last row break lives in main.tex, which writes
    "\\input{...} \\\\" and then \\bottomrule.
    """
    body = body.rstrip()
    if body.endswith("\\\\"):
        body = body[:-2].rstrip()
    (OUT / name).write_text(body + "\n")
    print("wrote", name)


def ms(r: dict, mean: str, sd: str, bold: bool = False) -> str:
    v = f"{float(r[mean]):.1f} $\\pm$ {float(r[sd]):.1f}"
    return f"\\textbf{{{v}}}" if bold else v


# ----------------------------------------------------------------- Table: healthy ladder
def tab_ladder() -> None:
    rs = rows("cycle_combined_scored_only_summary.csv")
    # The order filter is an upper bound, not a deployable result: it uses the protocol's known
    # five-short-then-five-long structure. Bold the best figure a device could actually reach.
    best = max(float(one(rs, config=c, model=m, protocol="LOSO")["balanced_accuracy_mean"])
               for c, _ in CONFIGS if c != "+calibration+history+order" for m in MODELS)
    lines = []
    for cfg, label in CONFIGS:
        cells = []
        for m in MODELS:
            r = one(rs, config=cfg, model=m, protocol="LOSO")
            cells.append(ms(r, "balanced_accuracy_mean", "balanced_accuracy_sd",
                            float(r["balanced_accuracy_mean"]) == best))
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    write("tab_ladder.tex", "\n".join(lines))


# ----------------------------------------------------------------- Table: LOSO vs within-subject
def tab_protocol() -> None:
    rs = rows("cycle_combined_scored_only_summary.csv")
    # Only these two designs were run under both protocols; the ladder's middle rows are LOSO only.
    both = [(c, l) for c, l in CONFIGS if c in ("one cycle", "+calibration+history")]
    lines = []
    for cfg, label in both:
        cells = []
        for proto in ("LOSO", "within-subject"):
            for m in ("SVM", "HGB_tuned"):
                r = one(rs, config=cfg, model=m, protocol=proto)
                cells.append(ms(r, "balanced_accuracy_mean", "balanced_accuracy_sd"))
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    write("tab_protocol.tex", "\n".join(lines))


# ----------------------------------------------------------------- Table: per-class recall
def tab_perclass() -> None:
    rs = rows("cycle_combined_scored_only_summary.csv")
    cls = [("recall_GI", "GI"), ("recall_short", "short"), ("recall_long", "long"),
           ("recall_short_to_long", "S$\\to$L"), ("recall_long_to_short", "L$\\to$S"),
           ("recall_GT", "GT")]
    lines = []
    for cfg, label in CONFIGS:
        r = one(rs, config=cfg, model="HGB_tuned", protocol="LOSO")
        lines.append(f"{label} & " + " & ".join(f"{float(r[k]):.1f}" for k, _ in cls) + " \\\\")
    write("tab_perclass.tex", "\n".join(lines))
    write("tab_perclass_head.tex", " & ".join(n for _, n in cls))


# ----------------------------------------------------------------- Table: tuning honesty
def tab_tuning() -> None:
    names = {"sklearn default": "library defaults (0.1, unlimited)",
             "O3 default": "fixed at 0.03 / depth 3, chosen over all eight",
             "nested tuned": "re-chosen inside each fold \\emph{(reported)}"}
    lines = []
    for rule, tag in (("scored_only", ""), ("measured", "")):
        rs = rows(f"cycle_combined_tuning_{rule}_summary.csv")
        for key, label in names.items():
            r = one(rs, settings=key)
            shown_rule = rule.replace("_", "\\_")
            lines.append(f"{label} & {shown_rule} & "
                         f"{ms(r, 'balanced_accuracy_mean', 'balanced_accuracy_sd')} & "
                         f"{ms(r, 'macro_f1_mean', 'macro_f1_sd')} & "
                         f"{float(r['recall_short_to_long']):.1f} & "
                         f"{float(r['recall_long_to_short']):.1f} \\\\")
        if not tag:
            lines.append("\\addlinespace")
    write("tab_tuning.tex", "\n".join(lines[:-1]))


# ----------------------------------------------------------------- Table: channel ablation
def tab_ablation() -> None:
    labels = [("posterior_4_S3_S4_S5_S6", "posterior 4 (S3 S4 S5 S6)"),
              ("spread_4_S1_S3_S5_S7", "spread 4 (S1 S3 S5 S7)"),
              ("anterior_4_S1_S2_S7_S8", "anterior 4 (S1 S2 S7 S8)"),
              ("anterior_3_S1_S2_S8", "anterior 3 (S1 S2 S8)"),
              ("S1_alone", "S1 alone")]
    a = rows("cycle_channel_ablation_scored_only_paired.csv")
    b = rows("cycle_channel_ablation_measured_paired.csv")
    lines = []
    for key, label in labels:
        cells = []
        for rs in (a, b):
            r = one(rs, model="HGB_tuned", subset=key)
            d, sd, p = float(r["mean_difference"]), float(r["sd_difference"]), float(r["p_two_tailed"])
            star = "$^{*}$" if p < 0.05 else ""
            cells += [f"{d:+.2f} $\\pm$ {sd:.2f}{star}", f"{p:.3f}", r["folds_worse"] + "/8"]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    write("tab_ablation.tex", "\n".join(lines))


# ----------------------------------------------------------------- Table: amputee models
def tab_amputee() -> None:
    """A1 and A2, subject-dependent, whole walks held out. Reported under the `aligned` direction
    hypothesis, pooled over both limbs, which is the row the protocol sheet's reading gives."""
    rs = rows("cycle_amputee_summary.csv")
    lines = []
    for subject, name in (("Sub01_A", "A1 (model A-I)"), ("Sub02_A", "A2 (model A-II)")):
        for cfg, label in (("one cycle", "single cycle"), ("+history", "history"),
                           ("+calibration+history", "calib.\\ + history")):
            cells = []
            for m in ("SVM", "HGB_tuned"):
                r = one(rs, hypothesis="aligned", subject=subject, record="all", side="both",
                        config=cfg, model=m)
                cells += [ms(r, "balanced_accuracy_mean", "balanced_accuracy_sd"),
                          ms(r, "macro_f1_mean", "macro_f1_sd")]
            head = f"{name} & {label}" if cfg == "one cycle" else f" & {label}"
            lines.append(head + " & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace")
    write("tab_amputee.tex", "\n".join(lines[:-1]))



# ----------------------------------------------------------------- Table: limb roles + transfer
def tab_limb() -> None:
    roles = rows("cycle_limb_roles.csv")
    cp = rows("cycle_cross_population_summary.csv")
    d = {(r["hypothesis"], r["model"], r["condition"], r["subject"], r["side"]):
         float(r["balanced_accuracy"]) for r in cp}
    lines = []
    for r in roles:
        if r["population"] == "healthy":
            lines.append(f"healthy (8) & {r['side']} & {r['clear_cop_evidence']}/"
                         f"{r['limb_recordings']} & {r['percent_clear']} & known intact & -- \\\\")
            continue
        s, sd = r["subject"], r["side"]
        g = [d[(h, m, "own calibration", s, sd)] - d[(h, m, "healthy scaling", s, sd)]
             for h in ("aligned", "opposed") for m in ("SVM", "HGB_tuned")]
        role = "prosthetic" if "prosthetic" in r["inferred_role"] else "intact"
        name = "A1" if s.endswith("01_A") else "A2"
        lines.append(f"{name} & {sd} & {r['clear_cop_evidence']}/{r['limb_recordings']} & "
                     f"{r['percent_clear']} & {role} (inf.) & "
                     f"{sum(g) / len(g):+.1f} \\\\")
    write("tab_limb.tex", "\n".join(lines))


# ----------------------------------------------------------------- Table: stance vs whole cycle
def tab_stance() -> None:
    """Which part of the gait cycle the features should come from (supervisor, 27 December 2026).

    Reported for HGB_tuned, the model the paper reports, on both the single-cycle baseline and the
    combined design. The lead column is what the question is really about: how long before the
    cycle ends the feature window closes, and so how much time a controller has left to act.
    """
    labels = [("full cycle", "whole cycle"),
              ("stance (first 60%)", "stance, first 60\\,\\%"),
              ("stance (CoP peak)", "stance, to CoP peak"),
              ("swing (CoP peak)", "swing, from CoP peak")]
    summary = rows("cycle_stance_window.csv")
    paired = rows("cycle_stance_window_paired.csv")
    lines = []
    for key, label in labels:
        cells = []
        for design in ("one cycle", "+calibration+history"):
            r = one(summary, window=key, design=design, model="HGB_tuned")
            cells.append(ms(r, "balanced_accuracy_mean", "balanced_accuracy_sd"))
            if key == "full cycle":
                cells.append("---")
            else:
                d = one(paired, window=key, design=design, model="HGB_tuned")
                star = "$^{*}$" if float(d["permutation_p"]) < 0.05 else ""
                cells.append(f"{float(d['mean_difference']):+.2f}{star}")
        lead = float(one(summary, window=key, design="one cycle", model="HGB_tuned")["lead_mean_s"])
        lines.append(f"{label} & {lead:.2f} & " + " & ".join(cells) + " \\\\")
    write("tab_stance.tex", "\n".join(lines))

def tab_selection() -> None:
    """Classifier and selection policy, from the deep track's three-seed run.

    These rows come from results Mahatva's run produced on 26 December; CatBoost is not installed
    here and his sklearn was 1.9.1 against 1.6.1 on this machine, so the numbers are read from the
    committed CSVs rather than reproduced. His standard_hgb control is the same design the ladder's
    bottom rung reports and lands within half a point of it, which is what makes the rest of the
    column comparable.

    The alarm columns are the point of the table. Selecting on balanced accuracy alone drives the
    transition reweighting to the ceiling in all eight folds and quadruples the false calls;
    balanced accuracy rewards that because it is the mean of recalls with no precision term.
    """
    labels = [("standard_hgb", "HGB, no reweighting"),
              ("standard_catboost", "CatBoost, no reweighting"),
              ("nested_accuracy", "nested, balanced accuracy"),
              ("nested_alarm_guarded", "nested, alarm-guarded")]
    rs = rows("deep_healthy_nested_selection_seed_stability_summary.csv")
    best = max(float(one(rs, config=k)["macro_f1_mean"]) for k, _ in labels)
    lines = []
    for key, label in labels:
        r = one(rs, config=key)
        f1 = float(r["macro_f1_mean"])
        cells = [ms(r, "balanced_accuracy_mean", "balanced_accuracy_sd_across_subjects"),
                 ms(r, "macro_f1_mean", "macro_f1_sd_across_subjects", bold=f1 == best),
                 f"{float(r['false_transition_calls_mean']):.0f}",
                 f"{float(r['transition_precision_pct_mean']):.1f}"]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    write("tab_selection.tex", "\n".join(lines))


if __name__ == "__main__":
    for fn in (tab_ladder, tab_protocol, tab_perclass, tab_tuning, tab_ablation,
               tab_limb, tab_amputee, tab_stance, tab_selection):
        fn()
