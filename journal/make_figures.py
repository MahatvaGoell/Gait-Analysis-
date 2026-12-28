"""Figures for the journal paper, every number read from a file in results/.

AGENTS.md: "never report a number that a run did not produce". A figure is a report, so nothing here
is typed in by hand -- each panel names the CSV it reads and fails loudly if a row is missing. Run
this after any re-run and the figures follow the results instead of drifting from them.

Run:  python journal/make_figures.py   ->  journal/figures/*.pdf
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
# One column of IEEEtran journal is 3.5 in; two columns 7.16 in.
COL, WIDE = 3.5, 7.16
INK = "#1b1b1b"


def rows(name: str) -> list[dict]:
    with (RESULTS / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def pick(rs: list[dict], **kw) -> dict:
    hit = [r for r in rs if all(r[k] == v for k, v in kw.items())]
    if len(hit) != 1:
        raise SystemExit(f"expected 1 row for {kw}, found {len(hit)}")
    return hit[0]


# ---------------------------------------------------------------- fig: design ladder
def fig_ladder() -> None:
    rs = rows("cycle_combined_scored_only_summary.csv")
    configs = ["one cycle", "history", "+calibration", "+calibration+context",
               "+calibration+history", "+calibration+history+order"]
    short = ["single\ncycle", "history\nonly", "calib.\nonly", "calib. +\n1 cycle",
             "calib. +\n2 cycles", "+ order\nfilter"]
    models = ["LDA", "RF", "SVM", "HGB", "HGB_tuned"]
    shown = ["LDA", "RF", "SVM", "HGB", "HGB (tuned)"]
    colours = ["#b9c6d4", "#8fa8bf", "#5f82a6", "#36618e", "#123b63"]

    fig, ax = plt.subplots(figsize=(WIDE, 2.5))
    x = np.arange(len(configs))
    w = 0.16
    for i, (m, lab, c) in enumerate(zip(models, shown, colours)):
        mu = [float(pick(rs, config=cf, model=m, protocol="LOSO")["balanced_accuracy_mean"])
              for cf in configs]
        sd = [float(pick(rs, config=cf, model=m, protocol="LOSO")["balanced_accuracy_sd"])
              for cf in configs]
        ax.bar(x + (i - 2) * w, mu, w, yerr=sd, label=lab, color=c,
               error_kw={"elinewidth": 0.6, "capsize": 1.5, "capthick": 0.6, "ecolor": "#555"})
    ax.axhline(100 / 6, ls=":", lw=0.8, color="#a33", zorder=0)
    ax.text(len(configs) - 0.45, 100 / 6 + 1.2, "chance", color="#a33", fontsize=6.5, ha="right")
    ax.set_xticks(x); ax.set_xticklabels(short)
    ax.set_ylabel("balanced accuracy (%)"); ax.set_ylim(0, 92)
    ax.legend(ncol=5, frameon=False, loc="upper left", columnspacing=1.1, handlelength=1.2)
    ax.set_title("Leave-one-subject-out, six activities, eight healthy participants", loc="left")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_ladder.pdf"); plt.close(fig)


# ---------------------------------------------------------------- fig: channel ablation
def fig_ablation() -> None:
    rs = rows("cycle_channel_ablation_scored_only_paired.csv")
    order = ["posterior_4_S3_S4_S5_S6", "spread_4_S1_S3_S5_S7", "anterior_4_S1_S2_S7_S8",
             "anterior_3_S1_S2_S8", "S1_alone"]
    label = ["posterior 4\nS3 S4 S5 S6", "spread 4\nS1 S3 S5 S7", "anterior 4\nS1 S2 S7 S8",
             "anterior 3\nS1 S2 S8", "S1 alone"]
    fig, ax = plt.subplots(figsize=(COL, 2.5))
    y = np.arange(len(order))[::-1]
    for dy, model, c, mk in ((0.17, "HGB_tuned", "#123b63", "o"), (-0.17, "SVM", "#8fa8bf", "s")):
        d = [float(pick(rs, model=model, subset=s)["mean_difference"]) for s in order]
        e = [float(pick(rs, model=model, subset=s)["sd_difference"]) / np.sqrt(8) for s in order]
        p = [float(pick(rs, model=model, subset=s)["p_two_tailed"]) for s in order]
        ax.errorbar(d, y + dy, xerr=e, fmt=mk, ms=3.2, lw=0, elinewidth=0.8, capsize=1.8,
                    color=c, ecolor=c, label="HGB (tuned)" if model == "HGB_tuned" else "SVM")
        for di, ei, yi, pi in zip(d, e, y + dy, p):
            if pi < 0.05:
                ax.text(di - ei - 0.35, yi, "*", ha="right", va="center", fontsize=9, color=c)
    ax.axvline(0, lw=0.7, color=INK, zorder=0)
    ax.set_yticks(np.arange(len(order))[::-1]); ax.set_yticklabels(label)
    ax.set_xlabel("change vs all eight channels (pp)")
    ax.legend(frameon=False, loc="lower right", handletextpad=0.4)
    ax.set_title("Paired over participants; $*$ is $p<0.05$", loc="left")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_ablation.pdf"); plt.close(fig)


# ---------------------------------------------------------------- fig: calibration vs limb integrity
def fig_limb() -> None:
    roles = rows("cycle_limb_roles.csv")
    cp = rows("cycle_cross_population_summary.csv")
    d = {(r["hypothesis"], r["model"], r["condition"], r["subject"], r["side"]):
         float(r["balanced_accuracy"]) for r in cp}
    pts = []
    for r in roles:
        if r["population"] != "amputee":
            continue
        s, sd = r["subject"], r["side"]
        g = [d[(h, m, "own calibration", s, sd)] - d[(h, m, "healthy scaling", s, sd)]
             for h in ("aligned", "opposed") for m in ("SVM", "HGB_tuned")]
        pts.append((float(r["percent_clear"]), float(np.mean(g)), g, f"{s[:5]}{s[-1]} {sd}",
                    "prosthetic" in r["inferred_role"]))
    pts.sort()

    fig, ax = plt.subplots(figsize=(COL, 2.5))
    for xc, mu, g, name, pros in pts:
        c = "#a33" if pros else "#123b63"
        ax.plot([xc] * len(g), g, "_", ms=7, color=c, alpha=0.45, mew=0.9)
        ax.plot(xc, mu, "o" if pros else "s", ms=5, color=c)
        # The two intact limbs sit at 95.0 and 95.5 % and their labels collide if both are
        # centred under the marker; put those to the left instead, where the 2.2 pp gap between
        # them is enough to separate the text.
        if xc > 80:
            ax.annotate(name, (xc, mu), textcoords="offset points", xytext=(-9, 0),
                        ha="right", va="center", fontsize=6.4, color=c)
        else:
            ax.annotate(name, (xc, mu), textcoords="offset points",
                        xytext=(0, 8 if mu > 0 else -13), ha="center", fontsize=6.4, color=c)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=0.8, color="#888", zorder=0)

    # The same four limbs against a healthy reference built from the matching recording side only.
    # The bands are mirrored (run_band_orientation.py), so the pooled reference that the filled
    # markers use averages two muscles per channel. A reader should be able to see at a glance which
    # part of this result depends on that and which does not: the two prosthetic gains barely move,
    # A1's intact limb costs more, and A2's intact limb changes sign.
    gain = {(r["subject"], r["side"]): float(r["calibration_gain"])
            for r in rows("cycle_cross_population_sidecheck_gain.csv")
            if r["reference"] == "healthy scaling (per side)"}
    xs = [p[0] for p in pts]
    ys = [gain[(n.split()[0][:5] + "_" + n.split()[0][-1], n.split()[1])] for *_, n, _ in pts]
    ax.plot(xs, ys, "^", ms=4.5, mfc="none", mec="#777", mew=0.9, ls="--", lw=0.7, color="#bbb",
            zorder=0)

    ax.axhline(0, lw=0.7, color=INK, zorder=0)
    ax.set_xlabel("walks whose CoP still encodes step length (%)")
    ax.set_ylabel("gain from own-calibration (pp)")
    ax.set_xlim(-6, 106)
    hp = plt.Line2D([], [], marker="o", ls="", color="#a33", ms=5, label="inferred prosthetic")
    hi = plt.Line2D([], [], marker="s", ls="", color="#123b63", ms=5, label="inferred intact")
    hs = plt.Line2D([], [], marker="^", ls="--", color="#999", mfc="none", ms=4.5,
                    label="per-side reference")
    ax.legend(handles=[hp, hi, hs], frameon=False, loc="upper right", handletextpad=0.4,
              fontsize=6.4)
    ax.set_title("Dashes: the four model $\\times$ direction runs per limb", loc="left")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_limb.pdf"); plt.close(fig)


# ---------------------------------------------------------------- fig: confusion matrix
def fig_confusion() -> None:
    name = "cycle_combined_scored_only_plus_calibrationplus_history_HGB_tuned_LOSO_confusion.csv"
    with (RESULTS / name).open() as fh:
        raw = list(csv.reader(fh))
    labels = [c.lstrip("# ").strip() for c in raw[0]]
    pretty = {"GI": "GI", "short": "short", "long": "long", "short_to_long": "S$\\to$L",
              "long_to_short": "L$\\to$S", "GT": "GT"}
    lab = [pretty.get(l, l) for l in labels]
    M = np.array([[float(x) for x in r] for r in raw[1:]])
    P = 100 * M / M.sum(1, keepdims=True)

    fig, ax = plt.subplots(figsize=(COL, 2.9))
    im = ax.imshow(P, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(lab)):
        for j in range(len(lab)):
            ax.text(j, i, f"{P[i, j]:.0f}", ha="center", va="center", fontsize=6.8,
                    color="white" if P[i, j] > 55 else INK)
    ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, rotation=45, ha="right")
    ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab)
    ax.set_xlabel("predicted"); ax.set_ylabel("true activity")
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("% of the true class", fontsize=7); cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_linewidth(0.6)
    ax.set_title("Row-normalised, pooled over the eight folds", loc="left", fontsize=8)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_confusion.pdf"); plt.close(fig)


# ------------------------------------------------- fig: graphical abstract (IEEE Sensors Letters)
def fig_graphical_abstract() -> None:
    """The single summary image IEEE Sensors Letters requires beside the abstract.

    Every number is read from the same CSVs the tables are built from. Three panels, left to right:
    what is worn, what it has to tell apart, and what that is worth for a participant the model has
    never seen. The last panel is the paper's headline comparison and nothing else, because a
    graphical abstract that repeats the whole results section is read as none of it.
    """
    import matplotlib.image as mpimg

    tuning = rows("cycle_combined_tuning_scored_only_summary.csv")
    one = rows("cycle_combined_tuning_scored_only_one_cycle_summary.csv")
    base = float(pick(one, settings="nested tuned")["balanced_accuracy_mean"])
    base_sd = float(pick(one, settings="nested tuned")["balanced_accuracy_sd"])
    best = float(pick(tuning, settings="nested tuned")["balanced_accuracy_mean"])
    best_sd = float(pick(tuning, settings="nested tuned")["balanced_accuracy_sd"])

    fig = plt.figure(figsize=(WIDE, 2.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.1, 1.25],
                          left=0.015, right=0.985, top=0.88, bottom=0.17, wspace=0.30)

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(mpimg.imread(OUT / "fsr_placement.png"))
    ax.set_axis_off()
    ax.set_title("eight-channel thigh FMG band", fontsize=7.5)

    ax = fig.add_subplot(gs[0, 1])
    ax.set_axis_off()
    ax.set_title("six gait activities", fontsize=7.5)
    names = ["gait initiation", "short steps", "long steps",
             "short $\\rightarrow$ long", "long $\\rightarrow$ short", "gait termination"]
    shades = ["#123b63", "#36618e", "#5f82a6", "#8fa8bf", "#b9c6d4", "#7f8c99"]
    for i, (name, shade) in enumerate(zip(names, shades)):
        y = 0.93 - i * 0.142
        ax.add_patch(plt.Rectangle((0.03, y - 0.048), 0.10, 0.096, transform=ax.transAxes,
                                   facecolor=shade, lw=0))
        ax.text(0.19, y, name, transform=ax.transAxes, va="center", fontsize=7.2, color=INK)
    ax.text(0.03, 0.02, "insole labels only \u2014 never a model input", transform=ax.transAxes,
            fontsize=6.3, color="#a33", style="italic", va="center")

    ax = fig.add_subplot(gs[0, 2])
    bars = ax.bar([0, 1], [base, best], 0.52, yerr=[base_sd, best_sd],
                  color=["#b9c6d4", "#123b63"],
                  error_kw={"elinewidth": 0.7, "capsize": 2.5, "capthick": 0.7, "ecolor": "#555"})
    for b, v in zip(bars, (base, best)):
        ax.text(b.get_x() + b.get_width() / 2, v + 9.5, f"{v:.1f}%", ha="center",
                fontsize=8, color=INK, fontweight="bold")
    ax.axhline(100 / 6, ls=":", lw=0.8, color="#a33", zorder=0)
    ax.text(1.40, 100 / 6 + 2.0, "chance", color="#a33", fontsize=6.4, ha="right")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["one cycle", "+ calib. + history"], fontsize=7.2)
    ax.set_ylabel("balanced accuracy (%)", fontsize=7.5)
    ax.set_ylim(0, 100)
    ax.set_title("unseen participant (LOSO)", fontsize=7.5)

    fig.savefig(OUT / "fig_graphical_abstract.pdf"); plt.close(fig)


if __name__ == "__main__":
    for fn in (fig_ladder, fig_ablation, fig_limb, fig_confusion, fig_graphical_abstract):
        fn()
        print("wrote", fn.__name__)
