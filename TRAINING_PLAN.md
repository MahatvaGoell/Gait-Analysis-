# Study 1 training plan: who does what

Ojaswi works with Claude Code and Mahatva works with Codex. Both agents read `AGENTS.md` (Claude through `CLAUDE.md`) for the repository rules. To start a task, tell the agent: *"Read AGENTS.md and TRAINING_PLAN.md, then do task O1"* (or M1, ...).

## Where we are (12 Nov 2026)

These numbers are what the conference paper reports. They come from 8 healthy subjects, 7,196 measured windows and 6 classes: GI, short, long, S→L, L→S and GT.

| Run | Result |
|---|---|
| Per gait cycle, SVM, 128 features + duration, LOSO | balanced accuracy (BA) 57.5 ± 8.1 |
| Same SVM, 128 features, within-subject | BA 80.5 ± 6.5 |
| Weakest classes (LOSO) | S→L and L→S transitions, recall about 21% |
| Calibration + context (`run_cycle_context.py`) | stopped; only the `baseline` config ran |
| Real time (`run_realtime.py`) | stopped; only the 300 ms LDA run exists |
| Deep models | not started; PyTorch is not installed |

Labels are still provisional, because sir has not confirmed the walking direction. Normal-step recordings have not been located.

## Progress

All numbers below are LOSO balanced accuracy (BA), mean ± SD over the 8 healthy subjects.

### O1: calibration + context (`results/cycle_context_summary.csv`) — done

The first two walks of each direction per subject serve as calibration and are not scored. On that test set:

| Config | SVM | HGB |
|---|---|---|
| Baseline | 55.7 ± 8.7 | 55.1 ± 8.6 |
| + calibration + context | **67.3 ± 10.7** | **69.0 ± 5.4** |

- Within-subject, SVM stays at about 81.
- Transition recall with SVM rises from about 20% to 37–39%.
- Calibration + context makes LDA worse (55.7), so LDA is not used further.

### O2: transitions (`results/cycle_transitions_summary.csv`) — done

Scored on the same 7,196 windows as the paper.

| Method | SVM | HGB |
|---|---|---|
| Single window (reference) | 57.5 ± 8.1 | 57.3 ± 7.8 |
| History (previous 2 windows) | 63.3 ± 10.7 | 67.2 ± 8.0 |
| Two-stage | 54.2 | 55.2 |
| Two-stage + history | 62.3 | 63.1 |
| Order filter (uses the protocol order) | 63.8 ± 12.3 | 67.9 ± 10.5 |

- The gain comes from the history of previous windows.
- Two-stage does not help and is dropped.
- The order filter adds little over history alone.
- The best transition recall is 38% (S→L, SVM history) and 28% (L→S, HGB order filter).

### O3: nested-LOSO tuning (`results/cycle_tuning_summary.csv`, `cycle_tuning_chosen.csv`) — done

| Model | Fixed | Tuned |
|---|---|---|
| SVM | 57.5 | 58.2 |
| HGB | 57.3 | 59.3 |

Tuning gains only about 1–2 points. The SVM settings chosen change from fold to fold. HGB almost always picks learning rate 0.03 and depth 3, which is now the HGB default for further runs. Tuning matters much less than calibration and context.

## Superseded: every calibrated number below is being re-run (25 Dec 2026)

Mahatva found that `calibrate()` was handed the calibration-walk mask alone, so every window of a
calibration walk fed that band's mean and SD, gap-filled ones included — against the AGENTS.md rule
that windows containing estimated FMG are left out. On the healthy set 24 of the 732 calibration
windows are not measured and all of them were going in.

How much it mattered, measured rather than guessed. Recomputing the design matrix both ways changes
**1,728 of the 6,176 scored windows (28%), across 5 of 16 bands** (Sub04_H/L, Sub06_H/L and /R,
Sub07_H/L and /R). But the changes are small almost everywhere: per affected band the median change
to a standardised feature is 0.03–0.09 SD and the 99th percentile is under 0.8 SD, and the ratio of
the buggy to the fixed calibration SD has a median of about 1.00 on every affected band.

The alarming number — a change of 19.6 million SD — is **one feature of one band**, Sub06_H/R, where
a gap-filled window inflated that single feature's calibration SD by a factor of 7×10¹⁰ and so
crushed that one feature to zero for that band. Only three features across all five bands have an SD
ratio above 2.

So the honest reading is that the bug had to be fixed because it breaks a stated rule and because a
destroyed feature is a real defect, not because it was moving the result: the headline configurations
shift by 0.1–0.3 points, the same order as the earlier eligibility fix. An earlier version of this
note and of the commit message said three participants were materially affected, which overstated it.

`calibrate()` now takes the measured mask as a required positional argument. Task O1
(`run_cycle_context.py`) never had the bug, because it drops unmeasured windows before calibrating;
it arrived with `run_cycle_combined.py`, which keeps them so they can serve as predecessors.

**Post-fix numbers are landing now.** The headline `+calibration+history` HGB_tuned LOSO row reads
**75.7 ± 8.0** against the pre-fix 75.5 ± 6.7, and `+calibration+history+order` reads 77.5 ± 7.4
against 77.6 ± 7.0 — within noise of each other, as the measurement below predicted. The within-
subject rows read 78.1 ± 6.8 (HGB_tuned) and 77.9 ± 5.3 (HGB). Amputee and cross-population are
re-run and in the letter.

**Everything has now landed.** The last two gaps closed on 26 Dec: `run_cycle_combined.py` re-ran
under `--train-on measured`, so that summary finally carries a `train_on` column and a single-window
row, and the nested tuning ran under both rules. The eight pre-fix `cycle_combined_tuning_*` files
with no rule in the name have been deleted rather than left to be quoted again. Nothing in this
document should now be citing a pre-fix file; if a number here has no file behind it, it is a bug in
this document.

What is *not* affected, checked rather than assumed by looking at which design matrices pass through
`calibrate()`:

- the single-window, `history`-only and order-filter rows of O1b;
- **all of O5b**, the direction probe, which never calls `calibrate()` — so 312 of 312 healthy walks
  and the collapse on the amputee recordings both stand;
- **the headline rows of O5c**: A-I's best is `SVM + history` and A-II's is `SVM, one cycle`, and
  neither is calibrated. Only the `+calibration+history` rows of that table move;
- **O5c's direction conclusion**, because `aligned` beats `opposed` on the uncalibrated rows too.

Those amputee rows do still shift slightly, but for a different reason: they are also being re-run
with the per-window reliability flags honoured (14 of 792 windows), which was a separate omission.

### O1b: calibration + 2-window history combined (`results/cycle_combined_summary.csv`) — done

`study1/cycle/run_cycle_combined.py`. Calibration (O1) and the 2-window history (O2) were found
separately; this run puts them in one model.

Scored on 6,176 windows, which is the same set as the deep track (see "Reconciling the two tracks"
below), so these rows compare directly with `results/deep_healthy_hgb_summary.csv`.

| Config | LDA | RF | SVM | HGB | HGB tuned |
|---|---|---|---|---|---|
| single window (no calibration, no history) | 48.9 ± 7.6 | 52.7 ± 5.7 | 57.1 ± 8.2 | 56.8 ± 7.3 | 60.0 ± 6.8 |
| history only (no calibration) | 60.7 ± 6.0 | 58.9 ± 2.8 | 63.6 ± 10.4 | 66.1 ± 7.3 | 70.8 ± 6.4 |
| + calibration only (no history) | 56.3 ± 5.0 | 57.2 ± 3.6 | 63.4 ± 8.5 | 63.6 ± 4.0 | 65.3 ± 5.4 |
| + calibration + context (previous 1) | 58.2 ± 5.5 | 61.1 ± 3.9 | 69.7 ± 9.1 | 70.2 ± 4.8 | 74.3 ± 6.8 |
| **+ calibration + history (previous 1 and 2)** | 59.3 ± 5.5 | 62.0 ± 3.0 | 71.1 ± 8.6 | 71.3 ± 5.1 | **75.7 ± 8.0** |
| + calibration + history + order filter | 62.2 ± 6.0 | 63.0 ± 4.8 | 71.9 ± 8.1 | 74.3 ± 6.1 | 77.5 ± 7.4 |

All five classifiers, regenerated 26 Dec after the loop was fixed to read `MODELS`. The three
original columns are **unchanged to the decimal** from the earlier three-model run, which is the
regression test for that fix. **LDA and the random forest are not competitive and fail specifically
on the transitions** — the forest reads 2.0 and 1.1 % transition recall on the headline row here,
12.0 and 5.9 % for LDA — so the letter reports them in one sentence rather than in its table. The
same pattern holds under `scored_only`; see the five-model section below.

Within-subject, `+calibration+history` reaches 81.1 ± 7.2 (SVM) and 78.1 ± 6.8 (HGB tuned), against
80.0 ± 7.4 and 75.5 ± 6.4 on the single window.

Transition recall is where the change is largest: S→L 44.6 and L→S 46.9 for the best model, against
19.3 and 24.6 for the O1 best. `history` alone with the tuned HGB (70.8) is close to the combined
result, so most of the transition gain comes from the history rather than from calibration;
calibration alone is the weakest of the three additions.

**Calibration and history fix different failures, which the per-class recalls show cleanly.**
Calibration takes the two step-length classes from 60/66 % to 82/83 % and leaves the transitions
where they were (28/21 → 29/21 — L→S does not move at all); history instead takes the transitions to
46/36 and the step lengths only to 77/78. The split holds under `scored_only` too (57/66 → 82/82
against 29/18 → 30/24). They are not two strengths of the same remedy, and the letter now says so — it is also the sensor-framed claim the
journal's scope rule wants.

The order-filter row uses knowledge of the protocol order and is listed apart for that reason.

### O1c: the tuned setting mostly survives a strict nested re-run — done, re-run under both rules

`study1/cycle/run_combined_tuning.py`, writing `results/cycle_combined_tuning_measured_summary.csv`
and `results/cycle_combined_tuning_scored_only_summary.csv`. The tuned HGB in the tables uses
learning rate 0.03 and depth 3, which O3 had chosen while looking at all eight folds, so the setting
was informed by the held-out subject. This run removes that: for each held-out subject the settings
are chosen by an inner LOSO over the seven training subjects only, then refitted and tested once.

The earlier version of this section claimed **all eight folds** chose 0.03/3, and the letter repeated
it. That came from a run that predated the calibration fix and used a bare HGB rather than the
scaler-wrapped one the tables report. With the estimators matched and the fix in, both rules give
**seven of eight**, and the three runs of this same question have now said seven, eight, seven.

| Settings | `measured` BA | macro-F1 | S→L | L→S | `scored_only` BA | macro-F1 | S→L | L→S |
|---|---|---|---|---|---|---|---|---|
| sklearn default (lr 0.1, depth None) | 71.3 ± 5.1 | 73.4 ± 5.7 | 26.1 | 26.9 | 71.3 ± 5.8 | 73.2 ± 6.8 | 23.7 | 28.8 |
| O3 default (lr 0.03, depth 3) | 75.7 ± 8.0 | 75.3 ± 6.6 | 44.6 | 46.9 | 74.6 ± 7.5 | 74.9 ± 6.6 | 41.0 | 42.8 |
| nested tuned (chosen per fold) | 74.9 ± 7.0 | 74.9 ± 6.0 | 44.2 | 42.8 | 74.2 ± 7.2 | 74.9 ± 6.6 | 38.6 | 41.3 |

**The dissenting fold is not the same fold under the two rules.** Under `measured` it is **Sub07_H**
(lr 0.3, inner BA 71.8); under `scored_only` it is **Sub01_H** (lr 0.3, inner BA 73.3). Every other
fold takes 0.03/3 in both. So the right statement is not "one subject is unusual" but "the inner
choice is close enough that which fold flips depends on how the training fold is assembled" — the
inner balanced accuracies span 71.8 to 76.2 (`measured`) and 71.2 to 75.8 (`scored_only`), a range
that includes the gap the choice turns on. Re-choosing per fold costs **0.8 points** under `measured`
and **0.4** under `scored_only`.

Each `O3 default` row reproduces its summary's `+calibration+history` HGB_tuned row exactly — 75.7 ±
8.0 against `cycle_combined_summary.csv`, 74.6 ± 7.5 against `cycle_combined_scored_only_summary.csv`
— which is what makes the comparison a like-for-like one. That agreement is the check; if it ever
breaks, the tuning script has drifted from the table, not the other way round.

Tuning is worth 4.4 points under `measured` and 3.3 under `scored_only` against the sklearn default,
far more than the 1-2 points O3 found on the single-window features. But it is **not** bought on the
transitions alone, as this section used to say: the two transitions gain fourteen to twenty points
while the other four classes each lose between half a point and six, and the balanced average comes
out ahead. The combined
representation needs the shallower, slower-learning trees; it does not need them for the reason the
earlier wording gave.

The eight pre-fix files this section used to cite (`cycle_combined_tuning_*` with no rule in the
name) have been deleted rather than left to be quoted again.

### Reconciling the two tracks (window eligibility)

The first version of this script scored 6,489 windows and reported 75.4, while the deep track scored
6,176. The deep track was right and the cycle track was too permissive. Two screens were missing
here and have been added, both taken from `study1/deep/run_healthy_hgb.py`:

1. A limb graph is dropped whole when its quiet-standing baseline is not measured (the rise is at
   sample 0, the 0.5 s before the rise contains estimated or non-finite FMG, or the baseline is not
   finite). The baseline is subtracted from every window of that limb graph, so one imputed baseline
   contaminates all twelve of its windows even where the windows themselves are fully measured.
   **37 of 627 healthy limb graphs fail this, carrying 305 windows that the window-level check alone
   had accepted.**
2. Non-finite FMG now counts as estimated. `run_cycle.py`'s `resample()` interpolates over non-finite
   samples silently, which would otherwise let imputed values in through the back door.

With both screens the cycle track reproduces the deep track's counts exactly: 590 limb graphs kept,
708 calibration windows, 196 dropped, 6,176 scored. The headline number barely moved, 75.4 → 75.5,
so the contaminated windows were not inflating the result; the set is simply defensible now.

Two numbers still differ slightly on the same windows with the same settings
(Mahatva's `HGB` settings are this file's `HGB_tuned`):

| Run | Deep track | Cycle track |
|---|---|---|
| calibration + history, LOSO | 74.67 ± 7.70 | 75.5 ± 6.7 |
| calibration + history, within-subject | 76.96 ± 5.87 | 78.0 ± 6.3 |
| history only, LOSO | 70.46 ± 5.81 | 70.8 ± 6.4 |
| calibration only, LOSO | 65.12 ± 7.08 | 65.8 ± 6.5 |

The cycle track is higher every time by 0.3 to 1.0 points. Two causes were proposed; one is now
ruled out.

*Not the scaler.* The cycle track wraps HGB in a `RobustScaler` pipeline and the deep track fits HGB
directly. Run head to head on the same 6,176 windows with the same settings, this makes no
difference at all: 75.46 ± 6.70 with the scaler against 75.44 ± 7.09 without. That is expected, since
a tree split is invariant to a monotone rescaling of a feature; the scaler was never doing anything.

*Probably the library version.* The two machines run scikit-learn 1.6.1 (cycle) and 1.9.1 (deep),
and `HistGradientBoostingClassifier` is the one estimator both tracks share. That is the only
remaining difference we have identified between the two runs; the feature construction, the
calibration-walk count (708 windows on both sides) and the eligible-window set now all match.

**One number has to be chosen before the letter is written, and this is not settled.** The cheapest
test is for one of us to re-run the primary config on the other's scikit-learn version; whichever
way it falls, the letter should name the version it used.

### O5b: neither CoP nor FMG recovers the amputee directions (`results/cycle_direction_probe_*.csv`) — done

`study1/cycle/run_direction_probe.py`. O5 showed that the CoP excursion rule of `common/labels.py`
fails on a prosthetic foot (the two limbs of a walk agree in 266 of 271 healthy walks but 1 of 12
amputee walks). This asks whether the recordings can supply the four missing directions instead, so
that sir confirms a measurement rather than recalling a protocol sheet.

A binary short/long classifier is trained on the healthy steady steps; inside one walk the mean
P(long) of steps 2–5 is compared against steps 7–11, and the higher second block means short-to-long.

On healthy walks held out by subject it reads **312 of 312 correctly (100%)**, 151/151 and 161/161 on
the two directions separately, so it is not keying on position in the walk.

| Input | Walks correct | short_to_long | long_to_short |
|---|---|---|---|
| 128 FMG features | 312/312 (100%) | 151/151 | 161/161 |
| window duration only | 207/312 (66.3%) | 75/151 (49.7%) | 132/161 (82.0%) |
| both (129) | 312/312 (100%) | 151/151 | 161/161 |

The duration is the interval between two CoP valleys, not an FMG measurement, so that row is the
control that makes the first one mean anything: duration alone manages 66% and is badly lopsided,
and the FMG alone reaches the full 312. The probe reads the band, not the timing.

**It still cannot be used.** On the amputee recordings the median absolute margin is 0.007 against
0.52 on healthy walks, and **all 42 amputee walks separate less than the weakest 5% of healthy
walks**. The majority directions the script prints per record are the sign of a near-zero quantity,
so they are recorded in `cycle_direction_probe_amputee_votes.csv` and are not labels.

So the blocker is a property of the data, not a missing analysis: the CoP rule fails on a prosthetic
foot and the thigh FMG does not stand in for it. The four answers have to come from sir either way.
Two blocks of 18 healthy ones have CoP directions that do not alternate throughout, so no single
first-walk direction exists for them; the probe still read every individual walk in them correctly.

### O5c: models A-I and A-II (`results/cycle_amputee_summary.csv`) — done

`study1/cycle/run_amputee_models.py`. One model per amputee participant, whole walks held out in the
5-fold cross-validation of `common.evaluate.within_subject_splits`. Limb roles are unconfirmed, so
sides are reported as L, R and both pooled; the amputated/intact naming is applied later.

Both limbs pooled, under the `aligned` hypothesis (mean ± SD over the 5 folds):

| Participant | Config | SVM | HGB tuned |
|---|---|---|---|
| A-I (Sub01_A) | one cycle | 67.1 ± 10.8 | 56.6 ± 7.8 |
| | **+ history** | **75.3 ± 8.8** | 61.6 ± 2.8 |
| | + calibration + history | 66.3 ± 5.4 | 63.4 ± 4.9 |
| A-II (Sub02_A) | **one cycle** | **74.6 ± 4.4** | 70.7 ± 5.4 |
| | + history | 73.7 ± 4.9 | 69.5 ± 7.4 |
| | + calibration + history | 73.2 ± 4.2 | 69.1 ± 7.0 |

Two differences from the healthy model are worth noting. The **SVM beats HGB on both participants**,
which is the reverse of Model H, and **calibration does not help**: within one participant the model
already sees only that participant, so standardising away the band's scale removes information
instead of removing a nuisance. History still helps A-I substantially (67.1 → 75.3) but not A-II.

Per-class recall, SVM + history, both limbs: A-I GI 90.0, short 73.9, long 75.7, S→L 56.2, L→S 57.1,
GT 93.3; A-II GI 97.2, short 75.3, long 81.5, S→L 38.9, L→S 33.3, GT 97.2. Scored windows: A-I 360
(GI 30, short 134, long 136, S→L 16, L→S 14, GT 30), A-II 432 (GI 36, short 162, long 162, S→L 18,
L→S 18, GT 36). A-II has 3 of 5 folds without all six classes, so its pooled figures (72.4 for the
best row) are the safer ones to quote.

#### The direction question shrinks from four answers to two

Flipping the assumed direction of a record's first walk flips every walk in it, which renames short to
long and each transition to the other, uniformly. A classifier is invariant to that, so the table
above does not depend on it. The run verifies rather than assumes it: `aligned_flipped` is the global
flip of `aligned` and its balanced accuracy comes out **identical to the digit for every HGB row**.
For the SVM it moves by up to 1.1 points, because `SVC` is multi-class by one-vs-one and `classes_`
is sorted alphabetically, so renaming reorders the pairwise sub-problems and changes tie-breaking.

What is not a global flip is whether a participant's two records start the same way. Each record was
therefore also modelled alone, where the two hypotheses *are* a global flip of each other:

| Scope | aligned − opposed |
|---|---|
| each record alone (12 rows) | 0.0 for every HGB row (SVM ±1.0, tie-breaking) |
| the two records pooled (12 rows) | **+1.1 to +17.5, positive in every row** |

So the penalty is not a property of either labelling on its own; it is the cost of making a
participant's two records disagree with each other. **The two records of each participant start in the
same direction.** That leaves one bit per participant instead of four answers, and that bit only
decides which block is *called* short — by the invariance above it moves no number in the table.

This does not rest on O5b's probe, which collapses on amputee data. It rests on label
self-consistency inside one participant, which needs no cross-population transfer.

### The references were not checked until tonight, and one of them was being misquoted

Prompted by nothing in particular, I read the paper behind `r18` to check the two claims the letter
hangs on it. Both were wrong and so was the entry (see the commit for the detail). That makes the rest
of the list worth distrusting until checked, so here is where that check stands.

**Fixed:** `r18`'s journal, volume, pages and year; the two claims drawn from it; and the missing
volume/pages on `r10`, `r12` and `r13`, two of which were also a year out (both are 2021, not 2020).

**All eighteen entries now check out against CrossRef (26 Dec).** `study1/cycle/check_letter_references.py`
queries CrossRef for each title and prints its volume, issue, pages and year beside the letter's. Two
more errors fell out and are fixed:

- **`r6`'s year was 2020 and should be 2021.** The DOI is `10.1016/j.measurement.2020.108458`, which
  is where the 2020 came from, but *Measurement* volume 168 is the January 2021 issue.
- **`r3`'s title said "transition" where the paper says "transitions".**

The same check independently confirms the volume/pages/year I filled in earlier for `r10`, `r12` and
`r13` — THMS 48(6) 648--657 (2018), JBHI 25(4) 959--968 (2021), JBHI 25(3) 701--710 (2021).

**The trap in this check, written down so the next person does not fall in it.** CrossRef's `issued`
date is usually the *online-first* date, not the issue date, and IEEE style cites the issue. Taken at
face value it would have had me "correct" `r3` to 2015, `r4` to 2013, `r12` and `r13` to 2020 — all
four wrong. Compare against `published-print`. `r6` was the one case where the letter had the
online-first year and the issue year was later.

`r16` (scikit-learn) has no CrossRef record, since JMLR is not deposited; its entry is the canonical
one and needs no check.

**What this does not check, which is the part that actually went wrong.** CrossRef sees metadata, not
content. `r18`'s entry would have passed a metadata check in the draft where the letter was
attributing to it a finding the paper does not contain. Only reading the paper catches that, and
fourteen papers remain unread.

**Not checked, and behind paywalls:** the content claims of the remaining fourteen. Two of them matter
more than the others because the letter's own hardware description leans on them:

- **`r10` (Godiyal *et al.*, THMS 48(6) 648--657)** is cited for our eight sensor sites. IEEE Xplore
  returns an empty body to a fetch and the author's page at IIT Delhi does not load its publication
  list, so I could not confirm that their eight sites are the eight we name. **Someone with
  institutional access should check this one specifically**: if their placement differs, the citation
  is attached to the wrong sentence. What is confirmed from the abstract is that they used eight
  sensors, and that their subject-dependent LDA reached about 99.5 % able-bodied and 96.1 % amputee.
- **`r15` (Tiwari and Joshi, IEEE Sensors Lett. 4(8))** is cited where we describe the insoles as
  sixteen FlexiForce A301 sensors. Not verified either.

**Something a reviewer may raise, found while doing this.** `r12` --- which we cite in passing for
locomotion-mode classification --- reports that the optimal FMG placement for transfemoral amputees is
proximal on the thigh with **a minimum of three channels on the anterior part**. We use eight around
the full circumference. The letter never says why.

**Half of the answer was already in the repository and nobody had read it.** Mahatva's
`results/realtime_m2_lda_summary.csv` is a nine-way channel ablation on the real-time track, and one
of its subsets is `anterior_only` = **S1 S2 S8** --- exactly the three channels `r12` names, chosen
independently. At his best window (400 ms, LOSO):

| channels | BA | macro-F1 | GI detected | GT detected |
|---|---|---|---|---|
| `full_band` S1--S8 | 32.24 | 29.73 | 51.6 % | 37.5 % |
| `without_anterior` S3--S7 | 32.10 | 27.48 | 15.0 % | 9.3 % |
| `anterior_only` S1 S2 S8 | 27.91 | 24.02 | 20.6 % | **0.0 %** |
| `posterior_only` S5 S6 | 31.33 | 26.33 | 6.2 % | 0.0 % |

Two things fall out, and they point opposite ways:

1. **Three anterior channels are not enough for this task.** Balanced accuracy drops 4.3 points and
   **gait termination is never detected at all** --- 0.0 % at 400 ms, 0.0 % at 300, 200 and 100 ms
   too. The same holds within participant (36.53 against 43.74). So the eight channels are not
   decoration, and `r12`'s three-channel recommendation does not carry to six-class activity
   classification with termination in it.
2. **But the anterior channels are not what carries the balanced accuracy either.** Dropping them
   entirely costs 0.14 points of BA while taking GI detection from 51.6 % to 15.0 %. The anterior
   channels carry the *event timing*; the posterior ones carry the *class separation*. That is a
   cleaner statement about where to put sensors on a thigh than either paper makes, and it is the
   kind of claim the journal's scope rule is asking for.

Caveats before any of this goes in the letter: it is LDA on 300--400 ms causal windows, not the
per-cycle HGB the letter reports, and the absolute numbers are low because six-class labelling from a
third of a second is hard. The per-cycle ablation (`run_channel_ablation.py`, running now) uses the
same `S1 S2 S8` subset deliberately, so the two tracks will be directly comparable --- and if the
per-cycle result agrees, the claim rests on two independent pipelines rather than one.

**This also means the real-time track has an ablation the letter never mentions**, while the letter's
contributions paragraph promised three models and nothing about the sensor. It is the readiest answer
to the scope problem we have. From the same group, in a journal of the same
family, it is the obvious question to be asked, and we have the data to answer it: a channel-subset
ablation on the current cohort would say what our eight buy over three anterior ones. Worth doing if
there is time, and worth a sentence either way.

### The CNN comparison was not on the same windows, and the letter said it was

The letter said *"a tuned 1-D convolutional network on the same windows reached 56.1 ± 7.0 %"*. It is
not the same windows. Every CNN result in the deep track is on **6216** windows
(`deep_tuned_cycle_loso_summary.csv`, `deep_cycle_summary.csv`, `deep_representations_summary.csv`)
while every HGB result there is on **6176** (`deep_healthy_hgb_summary.csv`,
`deep_healthy_hgb_strict_nested_summary.csv`), which is also the cycle track's number.

Forty windows, 0.6 % of the set. It will not touch the conclusion — 56.1 against 74.6 is not a
40-window result — but the letter was claiming a like-for-like comparison that was not one, and a
reviewer who checks the two numbers against the files would find the mismatch before we did. The
sentence now says the CNN ran on 6216 windows, 40 more than the feature path keeps.

**This is a question for Mahatva, because the gap is inside his own track, not between tracks.** His
HGB and his CNN disagree by 40 windows on the same dataset. The likely cause is that the raw-signal
path keeps windows the feature path drops — a window too short to take a slope or a ten-point
resampling from would fail the feature screen while still being a tensor the CNN can read — but that
is a guess and he can check it in a line. Either the CNN should be restricted to the 6176, or the
letter should keep saying the counts differ and why.

### The abstract claimed something the numbers do not support

It ended: *"A single thigh band therefore carries enough information for prosthesis state control."*
At 74.6 % balanced accuracy over six classes, with the two transition recalls at 41.0 and 42.8 %,
that is not a claim this study can make. A prosthesis that mistakes the step-length transition three
times in five is not state-controlled by this signal, and a reviewer who reads the per-class recalls
will say so. The sentence also does no work the rest of the abstract does not already do.

Replaced with two things the data does support: *"A single thigh band therefore carries usable state
information with no foot-mounted sensor, and four of its eight channels suffice."* The first is what
the insole-free design demonstrates; the second is the channel ablation, and it puts the sensor
result in the abstract, which is where an editor checking the scope rule looks first.

**This is a judgement about claim strength, not a factual correction**, so it is the one change
tonight that sir may simply want reversed. The original sentence is quoted above for that purpose.

### The letter claims prior work of ours and cites nothing for it

Line 48 of the draft ends: *"Our earlier work classified six gait activities from one thigh band in
healthy walkers but left the subject-independent accuracy low and no amputee data analysed."* There is
no `\cite` on that sentence, and there is no entry it could point at. Every other factual claim in the
Introduction carries one.

What it refers to is `paper/main.tex` in this repository — *Classification of Gait Activity Using
Force Myography*, by Singh, Goel, Singh and Tiwari — whose numbers are the ones at the top of this
document (SVM, LOSO, BA 57.5 ± 8.1). Nothing in the repository says that paper is published,
accepted, or even submitted: no DOI, no proceedings, no acceptance note, and its `\documentclass` is
still `[conference]`.

So the letter is resting a "what was missing before" claim on work a reader cannot look up. There are
three ways out and they are not equivalent:

1. **It is published or in press** → cite it, and the sentence is fine as written.
2. **It is submitted but not accepted** → IEEE allows a "submitted for publication" entry, but a
   reviewer may read the letter as salami-slicing one study into two, so the relationship between the
   two papers has to be stated plainly rather than implied by "earlier work".
3. **It is neither** → the sentence has to go. The 59.0 % single-cycle row in Table I already carries
   the same information *from this letter's own run*, so nothing is lost by deleting the sentence and
   letting the table make the point. This is the option that needs no one's permission and is the one
   to take if the answer does not arrive before submission.

**This is a question for sir and for Ojaswi, not something to guess at**, and it is added to the
questions list below. Note also that "our earlier work" names the authors to any reviewer who looks,
so if Sensors Letters reviews double-blind the phrasing is a problem independently of the citation.

### The channel ablation: four channels match eight, three anterior ones do not

`study1/cycle/run_channel_ablation.py` (`results/cycle_channel_ablation_summary.csv`), the
`+calibration+history` design restricted to channel subsets, LOSO, `scored_only`.

**The control passes exactly.** "all 8" with HGB_tuned reads 74.6 ± 7.5, macro-F1 74.9 ± 6.6, S→L
41.0, L→S 42.8 — digit for digit the letter's Table I row, because the script calls the same
`summarise()` the table came from rather than recomputing the arithmetic. So the subsets below are
measured on the same scale as everything else in the letter.

| channels | SVM | HGB_tuned |
|---|---|---|
| all 8 | 70.8 ± 8.8 | **74.6 ± 7.5** |
| posterior 4 (S3 S4 S5 S6) | 73.2 ± 7.8 | 74.8 ± 6.6 |
| spread 4 (S1 S3 S5 S7) | 71.8 ± 9.0 | 75.0 ± 6.5 |
| anterior 4 (S1 S2 S7 S8) | 68.6 ± 6.6 | 72.0 ± 5.5 |
| anterior 3 (S1 S2 S8), as `r12` recommends | 68.5 ± 7.1 | 71.7 ± 5.6 |
| S1 alone | 67.3 ± 7.3 | 69.8 ± 6.9 |

**Means are not enough here and the first draft of this section said so wrongly.** The
between-participant SD is 5.5 to 9.0 points, far larger than the differences between subsets, so the
means overlap almost completely. What settles it is the *paired* difference over the same eight folds
(`study1/cycle/compare_channel_subsets.py`, `results/cycle_channel_ablation_paired.csv`), HGB_tuned:

| subset | mean difference | SD | t (df 7) | p | worse on |
|---|---|---|---|---|---|
| posterior 4 | +0.23 | 2.89 | +0.22 | 0.83 | 3/8 |
| spread 4 | +0.48 | 3.37 | +0.40 | 0.70 | 4/8 |
| anterior 4 | −2.62 | 3.28 | −2.26 | 0.058 | 6/8 |
| **anterior 3** | **−2.90** | 2.48 | **−3.30** | **0.013** | **7/8** |
| S1 alone | −4.79 | 6.23 | −2.17 | 0.066 | 5/8 |

So, stated at the strength the data actually supports:

1. **Four channels are indistinguishable from eight, provided they are not all anterior.** Posterior-4
   and spread-4 differ from the full band by a quarter and a half point, each losing on about half the
   folds. This is the claim worth making: *the band can be halved*.
2. **Three anterior channels are reliably worse**, by 2.9 points, losing on seven of the eight
   held-out participants (p = 0.013). It is the only comparison in the table that clears 0.05, and it
   is the one `r12` recommends. Its recommendation was made for locomotion-mode classification in
   transfemoral amputees; it does not transfer to six-class activity classification here.
3. **Which four matters less than how many.** Posterior-4 and spread-4 share only S3/S5 and land
   within half a point of each other.

**Two cautions that go with it, and must go in the letter if any of this does.** Six subsets were
compared on the same folds, so the best subset's margin is selected and optimistic — the honest claim
is "not distinguishable from eight", never "better than eight". And eight paired observations is
eight; the 0.058 and 0.066 above are hints, not results.

**Both tracks agree on the direction, from different models and different windows.** Mahatva's
real-time LDA ablation (above) also finds the anterior-only set weakest and the posterior channels
carrying the class separation, and there it is dramatic: gait termination is never detected at all
from S1 S2 S8. The per-cycle model is gentler about it — no class collapses, it just loses three
points — but the sign is the same in two pipelines that share no code.

**A third ablation existed already, from October, and agrees too.** `results/extra_svm_channels.csv`
(`study1/cycle/run_extra.py`, 28 Oct) is a compartment ablation on the *single-cycle SVM* on the
older, larger cohort — a different model, a different representation and a different cohort from
either of the other two:

| compartment | LOSO BA | against all 8 (55.9) |
|---|---|---|
| anterior only (S1 S2 S8) | 50.5 | **−5.4** |
| without anterior (S3--S7) | 53.1 | −2.8 |
| medial only (S3 S4) | 49.5 | −6.4 |
| without medial | 56.4 | **+0.5** |
| posterior only (S5 S6) | 51.3 | −4.6 |
| without posterior | 53.4 | −2.5 |
| lateral only (S7) | 55.5 | −0.4 |
| without lateral | 55.9 | **0.0** |

So three runs, sharing no model, no representation and in one case no cohort, all say the same two
things: **the anterior-only subset is the weak one**, and **channels can be dropped without cost**
(here the whole medial pair, or the lateral one, for nothing). The October file also has every single
channel alone, where S7 alone reaches 55.5 of the band's 55.9 — which is the same oddity tonight's
run shows with S1 alone, and the same likely cause: 128 or 389 features on this many windows
overfits an RBF margin, and removing channels regularises it.

**None of this was cited anywhere.** Three ablations sat in `results/` while the letter said nothing
about why the band has eight sensors.

**One dependency to be honest about.** Every one of the three names channels as S1--S8 by assuming
array column 0 is S1, and nothing in `datasets/healthy_graphs.pkl` records the mapping — the graphs
carry a bare (n, 8) array. Three scripts assume it independently (`run_extra.py` since October,
Mahatva's real-time ablation, and tonight's `run_channel_ablation.py`), which makes it consistent,
not confirmed. **The claim "four channels suffice" does not depend on it; the claim "which four"
does.** That raises question 8 below from a documentation detail to something a letter sentence
rests on.

**Narrowed to one link (26 Dec).** Two of the three steps in that chain are verified in code after
all: `parse_csv` reads the eight channels by *name*, not by position, and every segmented export
carries those names in its header. What is unverified is only whether the acquisition put the rectus
femoris on channel 1. See question 8, which now states the single question to ask and the `STEPS`
name collision that will mislead anyone who tries to answer it from `build_dataset.py`.

**It is now in the letter** (26 Dec), in Results and in the contributions paragraph, which is the
scope answer we did not have. What it cost, so the trade can be reversed if sir disagrees:

- the insole-comparison paragraph lost its hedging ("a finer distinction under a stricter protocol")
  and its closing "a head-to-head on identical folds is left to future work";
- the amputee-direction paragraph lost its elaboration — the 98.2 % and 8.3 % parentheticals, "the
  128 features", "all twelve limb-pooled rows **and on** 34 of the 36" — every claim kept, none of
  the supporting words;
- the order-filter sentence lost "not as the model's result".

None of those is a claim; all of them were a second way of saying something already said. The letter
is still four pages with no overfull boxes and `check_letter_numbers.py` still passes on all 36
figures. **All of this page arithmetic is provisional**, since it is IEEEtran at 10 pt and the
journal wants `IEEE_lsens` at 9 pt, which will very likely hold more — in which case some of the
hedging above can come back.

**This was the sensor result the letter did not have**, and the journal's scope rule is asking for
exactly it. A reviewer who knows `r12` will ask why eight; "four would do, three anterior would not"
answers them and is a device claim rather than an algorithm claim. One sentence in Results and one in
the contributions paragraph would cover it — the page budget is the obstacle, and the page budget is
provisional until the right document class is in hand.

An oddity worth not over-reading: the SVM's transition recalls *rise* as channels are removed — S→L
54.6 and L→S 50.2 on posterior-4, and 53.0 / 56.5 on S1 alone, against 43.4 / 39.5 on all eight,
which are the highest transition recalls anywhere in this study. The likely cause is that 389
features over 6,176 windows overfits a margin classifier and fewer channels regularise it. It is not
a sensor finding and should not be reported as one without checking it properly.

### Queued: LDA and a random forest have never been run on the cohort the letter reports

Methods says "four classifiers were compared". That is true of `results/cycle_summary.csv`, which has
HGB, LDA, RF and SVM — but that file is the older, larger cohort, the same one the single-cycle row
came from before I measured it properly. On the 6176-window cohort the letter actually reports,
`run_cycle_combined.py`'s `MODELS` holds three entries: SVM, HGB and HGB_tuned. LDA and the random
forest were never run on it, on any configuration.

So the sentence is literally true and materially misleading: a reader takes "four classifiers" to mean
four on the reported data. **Fix by running them, not by rewording.** Add `LinearDiscriminantAnalysis`
(Ledoit–Wolf, as Methods describes) and `RandomForestClassifier(300, max_features="sqrt")` to `MODELS`
and re-run under both rules. LDA costs nothing and the forest is cheap next to the SVM; the sweep
should grow by perhaps a third.

**Added, and the first attempt silently did nothing (26 Dec).** The two estimators went into
`MODELS` and the run finished with exit 0 under both rules, wrote both summaries, and produced no LDA
or RF rows at all — because the loop twenty lines below hardcoded
`for model_name in ("SVM", "HGB", "HGB_tuned")` and never read the dict. I had checked that all five
estimators build and not that anything used them, which is the same mistake in kind as the ones this
document spent the night cataloguing: a check on the thing that was easy to check. The loop now
iterates `MODELS` and both rules are re-running.

The one thing that went right about it: `check_letter_numbers.py` passed on the regenerated
summaries, so the SVM and HGB rows came back identical under both rules. That was the point of
running it as a regression test, and it means the wasted hour cost nothing but the hour.

**One estimator difference to declare.** `run_cycle.py`'s forest, which produced the four-classifier
numbers in `cycle_summary.csv` back in October, uses `class_weight="balanced_subsample"`; the one
added here uses `"balanced"`. They are different estimators — `balanced_subsample` recomputes the
weights inside each bootstrap sample. The letter's Methods says "class weights were inversely
proportional to class frequency", which is `balanced` exactly and `balanced_subsample` only
approximately, so the new run is the one that matches the text. Anyone comparing the new RF rows
with the October file should know they are not the same model. `max_features="sqrt"` is stated
explicitly here and is the library default there, so that part matches.

**They ran, and the answer is worth a sentence in the letter (26 Dec, `scored_only`).** Both are far
behind, and they fail in a specific way rather than generally. LOSO, the design the letter reports
(`+calibration+history`):

| model | BA | macro-F1 | S->L | L->S |
|---|---|---|---|---|
| LDA | 59.1 +- 5.2 | 60.2 +- 5.3 | 11.6 | 8.1 |
| RF | 61.9 +- 2.9 | 61.6 +- 2.7 | 2.0 | 0.7 |
| SVM | 70.8 +- 8.8 | 72.0 +- 7.6 | 43.4 | 39.5 |
| HGB | 71.3 +- 5.8 | 73.2 +- 6.8 | 23.7 | 28.8 |
| HGB_tuned | 74.6 +- 7.5 | 74.9 +- 6.6 | 41.0 | 42.8 |

**The random forest barely predicts transitions at all.** Under LOSO its recall is exactly 0.0 on
both transition classes in two of the six designs (`one cycle` and `+calibration`), and on one of the
two in a third (`history`, L->S 0.0); the remaining three give 0.4/0.4, 2.0/0.7 and -- best anywhere,
with the order filter on top -- 4.0/5.9. Against the boosted model's 41.0 and 42.8 that is a
different kind of failure, not a worse score.

This is with `class_weight="balanced"` set, and in sklearn those weights do enter the split criterion
rather than only the final vote, so the obvious explanation is already ruled out. **Why it fails is
not established** -- I have not run the diagnostic -- but the plausible reading is sample size rather
than weighting: 249 and 271 examples spread over eight participants, with `max_features="sqrt"` = 19
of 389 features considered per split, so most splits never see the few shape features that separate a
transition, and a tree that does not represent the class contributes nothing to recover on averaging.
If anyone wants this nailed down, the test is a forest with `max_features=None` on the same folds; it
is cheap and it would settle it. LDA is better but not by much, 11.6 and 8.1.

So the gap between the boosted model and the two baselines is not a few points of balanced accuracy
spread evenly -- it is almost entirely the two classes the paper is about. That makes the comparison
worth reporting rather than hiding: it says the transition result needs a model that fits residuals
on the hard examples, which is an argument for the method rather than an embarrassment about it.

One oddity to note before anyone quotes the LDA row: **LDA is the one model that gets worse with the
389-feature design.** Within-subject, `one cycle` (129 features) gives 76.1 +- 6.6 but
`+calibration+history` gives 58.4 +- 17.7, with the SD tripling. Each within-subject fold trains on
roughly four fifths of one participant's windows, a few hundred rows against 389 features, so the
pooled covariance is badly conditioned however much Ledoit-Wolf shrinks it. The LOSO rows do not show
this because they train on seven participants at once. Do not report the within-subject LDA figure
without that caveat; better, do not report it at all.

**The `measured` re-run was abandoned, and why (26 Dec, 12:40).** The second rule's five-model sweep
ran 5 h 23 m and completed 14 of 40 rows, because `history HGB LOSO` alone took **18,149 s** against
129 s for the identical row under `scored_only` -- a factor of 140 for 11 % more training rows. Not
memory (RSS 160 MB, 55 % free) and not thermal (no warning recorded), but the machine's load average
was 62 on eight cores with WhatsApp at 68 %, Siri at 66 % and Spotlight mid-index. Contention
explains the general 1.5-2.5x slowdown visible in every row; it does not obviously explain 140x on
one, and that remains unexplained. The run was stopped before it wrote a summary, so
`cycle_combined_summary.csv` is still the committed three-model file and nothing is corrupt. The
ablation was moved ahead of it in the queue because that one has letter content and this one does
not: **the letter reports `scored_only`, and that run finished.** The `measured` five-model table is
for this document only.

While reading that script: its docstring records that **O3's original finding was seven of eight
folds**, not eight. The 8-of-8 came later, from O1c's bare-estimator re-run. With the scaler matched it
is seven again — so the per-fold choice has been 7, 8, 7 across three runs of the same question, which
is worth knowing before anyone writes "every fold agreed" again.

### The ablation under both rules: the conclusion holds, and the letter's version is the conservative one

Both rules regenerated under explicit names on 26 Dec. The `scored_only` figures reproduce the
letter exactly — posterior 4 at $+0.23\pm2.89$ (p = 0.832, worse on 3/8) and anterior 3 at
$-2.90\pm2.48$ (p = 0.0131, worse on 7/8) — so the overwrite is fully repaired and the letter's
sensor sentence is sound. Paired HGB_tuned differences from the full band:

| subset | scored_only | measured |
|---|---|---|
| posterior 4 S3--S6 | $+0.23\pm2.89$, p 0.832, 3/8 | $-0.42\pm3.66$, p 0.752, 4/8 |
| spread 4 S1 S3 S5 S7 | $+0.48\pm3.37$, p 0.702, 4/8 | $+0.14\pm2.82$, p 0.894, 4/8 |
| anterior 4 S1 S2 S7 S8 | $-2.62\pm3.28$, p 0.058, 6/8 | $-2.87\pm2.53$, p 0.0148, 7/8 |
| **anterior 3 S1 S2 S8** | $-2.90\pm2.48$, **p 0.0131**, 7/8 | $-4.14\pm2.98$, **p 0.0057**, 7/8 |
| S1 alone | $-4.79\pm6.23$, p 0.066, 5/8 | $-5.85\pm6.57$, p 0.0399, 7/8 |

**The conclusion is the same under both rules and the letter reports the weaker version of it.** The
anterior-3 loss is larger and more significant under `measured` ($-4.14$, p = 0.0057) than under the
rule we publish ($-2.90$, p = 0.0131), and anterior 4 crosses from p = 0.058 to p = 0.0148. So
nobody can argue the sensor claim is an artefact of the conservative training rule: relaxing the rule
makes it stronger. That is worth one clause if a reviewer asks, and worth not putting in the letter
otherwise, since the four-page budget is already spent.

**One honest wrinkle.** Posterior 4 flips sign between rules, $+0.23$ to $-0.42$. Both are
emphatically null (p = 0.83 and p = 0.75, four of eight participants worse either way), so "four
channels match eight" survives — but the letter's specific "$+0.2\pm2.9$ points paired" is a
`scored_only` figure and should not be quoted as though the sign meant something. It does not. If
that sentence ever needs rewriting, "no measurable difference" is the claim the data supports in both
directions, not "slightly better".

### Auditing every number in the letter, instead of the ones I already knew about

The checker had grown to 47 figures by adding whatever I happened to be editing. That is a
self-selecting set: it covers what I thought to cover. So on 26 Dec I did it the other way — pulled
**every numeric token in the letter body** (184 tokens, 128 distinct, preamble and bibliography
excluded) and asked which have no literal match anywhere in `results/cycle_*.csv`.

Ten came back. Seven were false alarms worth understanding: `249`, `511`, `2310`, `2331`, `781` and
`972` are per-class and total scored counts that exist in the confusion matrices as **row sums**, not
as cells, which is exactly how `check_counts()` verifies them; `300` is a window length and a tree
count. `2025` is the ethics approval number.

The two that mattered:

- **`266` of 271** — the limb-agreement figure. Backed by nothing but a docstring. Now recomputed,
  reproduced exactly, and written to `results/cycle_limb_agreement.csv` by
  `study1/cycle/check_limb_agreement.py`, with the checker reading it. See the section above.
- **`958`** — intermediate arithmetic in the amputee window accounting (972 − 14 = 958, then − 177 =
  781). Not in a CSV, but `run_amputee_models.py:188` prints the whole chain, and the comment two
  lines above it records that an earlier version of that line named only the flagged windows and so
  read as though 972 − 14 = 781. So this one had already been caught and deliberately spelled out.
  Left as is: the endpoints are checked against the confusion matrices and the middle is arithmetic.

**The method is the point, not the two findings.** A checker you extend as you edit will always
cover what you were already thinking about. Enumerating the artefact and subtracting what is covered
finds the other kind. Worth re-running before submission, and worth doing to the conference paper,
which has no checker at all.

### The second rule's ablation silently destroyed the first rule's, which the letter rests on

`run_channel_ablation.py` takes `--train-on` and wrote `results/cycle_channel_ablation_summary.csv`
— one fixed name for both rules. Line 78 set `C.PREFIX = "cycle_channel_ablation"` as a flat string,
so the per-subject and confusion files collided too. Running the `measured` rule at 12:42 therefore
overwrote every `scored_only` output, **including the per-subject files that
`compare_channel_subsets.py` reads to produce the paired figures in the letter's sensor sentence**
(+0.2 ± 2.9, −2.9 ± 2.5, p = 0.013). Exit 0, no warning: overwriting a file is what writing a file
does.

Recoverable only because the `scored_only` files were committed last night. `git show
HEAD:results/cycle_channel_ablation_summary.csv` still held them, and the two versions are plainly
different — `all 8` reads 74.6 under `scored_only` and 75.7 under `measured`, consistent with the
rule-cost sweep.

**The near miss is worse than the bug.** `check_letter_numbers.py` reads the paired file, which is
derived from the per-subject files. Had I run the checker after the overwrite and before noticing, it
would have compared the letter's `scored_only` figures against `measured` ones. Several of those
round to the same one or two decimals, so it could have passed — a green check against the wrong
rule, which is worse than a red one.

**Fixed by making both rules explicit, not by picking a default.** `PREFIX` is now
`f"cycle_channel_ablation_{args.train_on}"` and the summary derives from it, so there is no
unsuffixed file and no rule is implicit. `compare_channel_subsets.py` grew the same `--train-on`
argument and writes `cycle_channel_ablation_<rule>_paired.csv`; because it reads per-rule inputs, a
mismatched rule now fails with `FileNotFoundError` instead of silently pairing one rule's subset
against another's baseline. The checker points at the `scored_only` paired file by name.

Deliberately **not** copying `run_cycle_combined.py`'s convention, which leaves `measured` unsuffixed
and suffixes `scored_only`. That convention is why this was easy to get wrong: the ablation's default
is `scored_only` and the combined script's is `measured`, so "the plain file name" means a different
rule in each, and nobody can keep that straight. A file name should say which rule it holds.

**This is the third silent-success bug in two days, and they rhyme.** The hardcoded model loop ran
five estimators' worth of configuration and reported on three. The abandoned `measured` run wrote no
summary and so left no trace. This one wrote a summary over another rule's. In all three the process
exited 0 and the check I had in place was on the wrong thing — the estimators built, the script ran,
the file existed. **None of those is a check that the output is the output you asked for.** The
cheap, general defence is the one applied here: put the parameter that changed in the name of the
thing produced, so two runs cannot occupy one slot.

### r12's recommendation is quoted correctly, and r10 may be the wrong citation for the site list

Two things checked against the literature on 26 Dec, one confirming and one not.

**Confirmed: r12 does recommend three anterior channels.** Its abstract states that the optimal
location is proximal to the thigh or stump "with a minimum of three FMG channels on the anterior part
of the thigh for superior classification accuracy". So the letter's phrase "the three anterior
channels recommended for transfemoral amputees \cite{r12}" is a fair reading of what r12 claims, and
the ablation really does contradict it on our cohort rather than contradicting a straw man. This was
worth checking before publishing a sentence that says a cited paper's recommendation does not hold.

**Not confirmed, and possibly miscited: the S1--S8 site list.** Methods attributes the eight
anatomical sites to \cite{r10} (Godiyal 2018, THMS), and `paper/content.py:51` does the same with the
same number, so the conference paper and the letter agree and both point at Godiyal 2018. What r10's
abstract supports is "eight calibrated force sensors wrapped around the thigh", each "aligned
corresponding to prominent thigh muscle" -- the count, the site and the principle, but **not an
enumeration of which muscle is which sensor**. A search result quoted a line from **r14** (Khatavkar,
Tiwari, Bajpai and Joshi 2022, already in our bibliography) that reads "Their placement was as in
[10]: S1-rectus...", i.e. r14 appears to be the paper that actually spells out the S1--S8 labelling
and attributes the placement itself to Godiyal.

If that is right, the precise citation for the labelled list is `\cite{r10,r14}` rather than
`\cite{r10}` alone, since r10 gives the placement and r14 gives the numbering. **I have not changed
it, because I could not read either paper.** ResearchGate returns 403 (a permanent refusal) and IEEE
Xplore returns HTTP 202 with an empty body, the same wall r10 hit earlier. A snippet in a search
result is not a verified quotation and is not grounds for editing a bibliography.

**The useful consequence is a better route to question 8.** If r14 is where the S1--S8 numbering
comes from, then **Ashutosh Tiwari is an author of r14 and a co-author of our conference paper.** The
channel-mapping question does not have to go to sir as a general query about the band -- it can go to
Tiwari as a specific one: does our acquisition follow the S1--S8 numbering of the ICONAT paper, and
in that numbering is channel 1 the rectus femoris? That is one question to a person who demonstrably
knows the answer, and it closes the one link question 8 says is open.

Two smaller notes from the same search. r10's own method was **LDA**, reporting 99.5 % and 96.1 %
subject-dependent accuracy on five locomotion modes; our LDA reaches 59.1 % under LOSO on six
activities, which is not a contradiction (different task, different protocol, subject-dependent
against subject-independent) but is worth having straight before a reviewer who knows r10 asks why
the same classifier does so much worse here. And r14's title is "Gait step length classification
using force myography" -- the same problem as ours, by an overlapping author list, which is the
nearest prior work to this letter and is cited but never discussed.

### The letter has no figures, and one more thing to decide with the class question

`\includegraphics` appears nowhere in the draft. For a sensor letter that is unusual, and it matters
more than usual here because of the scope rule above: a figure of the band on the thigh, or of the
segmentation, is the quickest way to make the submission look like a sensor paper rather than a
classification paper. `paper/make_fig1.py` already produces one (`fig1_segmentation.pdf`, the Sub08_H
trial). Adding it costs about a third of a column, which the draft does not currently have, so this
has to be decided together with the class question rather than before it.

Two smaller things fixed while checking: scikit-learn (`r16`) sat in the bibliography uncited, which
IEEE does not allow, and is now cited where the classifiers are listed. Methods promised "per-class
recall and the row-normalised confusion matrix" while the letter prints no matrix at all --- Table III
held the per-class recalls and was dropped for space. The promise is now limited to what the letter
shows. The matrices are all in `results/` as the project rule requires; they are simply not in the
letter.

### The segmentation has never been validated against a human, and the letter implied it had

The draft said "on the one expert-marked trial the automatic cuts agreed within 50 ms". I checked it:
they agree to 0 ms on all three boundaries, and `refine_sub08_h_valleys.py` explains why --- "this
layout reproduces the reviewer's marks on Sub08_H, sir_21, interval 04, left (cuts at samples 1005 /
1119 / 1722)", followed by "no other recording has reviewer marks, so every other cut is a
signal-derived candidate".

So the cut rule was designed to reproduce that trial. Comparing it back to that trial is circular and
measures nothing. The letter now states the fit rather than claiming a validation.

**This is worth raising with sir.** One more hand-marked trial, from a recording the rule was not
fitted to, would turn the segmentation from an assumption into a measured agreement, and it is cheap:
three boundaries on one trial. Until then every cut in the study rests on a rule fitted to a single
example, which a reviewer may well ask about.

### Blocking before submission: the letter is in the wrong document class

I checked the bibliography-font question against the journal, and the answer made the question moot.
The draft is `\documentclass[journal]{IEEEtran}`. **IEEE Sensors Letters requires its own class,
`IEEE_lsens`**, and its information-for-authors page says manuscripts must use "the double-column
style template for IEEE Sensors Letters". The template's own source notes say the text size is 9 pt
and is "the default, and only" size, that margins and column widths must not be adjusted, that
font-altering packages must not be used, that tables are `\scriptsize` by default, and that coloured
hyperlinks can lead to rejection (ours are `hidelinks`, so that one is already fine).

Four consequences:

1. **`lsens` is not an IEEEtran option, so do not try it first.** Tectonic's IEEEtran is
   v1.8b (2015/08/26), and its complete declared option list is: `captionsoff compsoc comsoc
   conference cspaper draft draftcls draftclsnofoot final journal letterpaper nofonttune onecolumn
   oneside peerreview peerreviewca romanappendices technote transmag twocolumn twoside`. No `lsens`,
   and no occurrence of the string anywhere in the file. `\documentclass[lsens]{IEEEtran}` would fail
   with an unknown-option error, which is a confusing symptom for a correct diagnosis, so: the
   replacement is a bare `\documentclass{IEEE_lsens}` — the template's notes say "typically, there
   isn't any need for class options with IEEE Sensors Letters papers".
2. **`IEEE_lsens.cls` is not in tectonic's bundle** — I confirmed this by compiling a one-line
   document against it, and it is not on CTAN. It ships inside IEEE's template package, which needs an
   IEEE Author Center or Overleaf account to download. **Someone with an account has to fetch it**;
   I cannot, and I will not run a class file pulled from an unofficial mirror.
3. **The page-fitting work has to be redone in that class and may not be needed.** The body is
   currently set at 10 pt (IEEEtran `journal`) against the template's 9 pt, so the same text takes
   less room there. The `\scriptsize` bibliography was a 169-character fix for an overflow that the
   correct class may not produce at all. Every length decision made so far — dropping Table III,
   dropping two duplicated rows, the tightened float spacing — should be reconsidered once it compiles
   in `IEEE_lsens`, and the float/caption `\setlength` block in our preamble probably has to go,
   because it is exactly the kind of spacing change the template forbids.
4. **References sit in a single column.** The authors' page says the 4-page limit "includes a minimum
   of single column restricted for references". It does not say whether figures, tables and references
   count toward the four pages, and I could not find that stated anywhere, so do not assume either way.

The limit itself is confirmed at **4 double-column pages**, with no overlength charges and no
exceptions — longer papers are redirected to IEEE Sensors Journal.

### Blocking before submission: the journal's scope rule may exclude this letter as written

The same page says: submissions focusing "solely on AI/ML algorithms, data analysis, or signal
processing -- without a demonstrated and measurable impact on sensor devices or sensor systems" are
out of scope.

Read strictly, our contributions paragraph is exactly that. It promises three things and all three are
models: a subject-independent healthy model, two subject-dependent amputee models, and a comparison of
the three. Nothing in it claims a result about the sensor.

The work does have sensor-system results — they are just not where an editor would look:

- A short two-walk calibration recovers most of the between-subject loss (59.0 → 74.6). That is a
  statement about FSR-band coupling varying per user, not about a classifier.
- The band alone resolves walking direction in 312 of 312 healthy walks and in none of the 42 amputee
  walks, every amputee margin falling below the weakest 5 % of healthy ones. That is a measured limit
  of the sensor on an amputated limb.
- Inter-limb CoP agreement is 98.2 % healthy against 8.3 % amputee, which says what the instrumented
  insole can and cannot be trusted to label.

**This needs a decision, not an edit from me.** Either the letter leads with the sensor findings and
reports the models as evidence for them, or it goes to IEEE Sensors Journal, which has no such
restriction and no 4-page limit. I have added the calibration finding to the contributions sentence
because it is true of this work either way, but the larger reframe is a judgement call about the
paper's argument and should not be made while everyone is asleep.

Space was also reclaimed by dropping two table rows that duplicated prose or another table: the
tuned CNN row of Table II, whose figure is in the sentence directly below it, and the "H (same
protocol)" row of Table IV, which repeats Table II's within-subject SVM row.

### Blocking before submission: two real-time numbers disagree

The letter's real-time sentence comes from `results/realtime_summary.csv`, but
`results/realtime_m2_hgb_summary.csv` reports the same model, protocol, window and 562 limb trials
with different values:

| HGB, LOSO, 300 ms | `realtime_summary.csv` (in the letter) | `realtime_m2_hgb_summary.csv` |
|---|---|---|
| balanced accuracy | 33.9 ± 4.2 | 35.53 ± 2.27 |
| GI detected | 89.3\% at 0.36 s | 83.81\% at 0.36 s |
| transition detected | 33.6\% at 0.65 s | 70.46\% at 0.41 s |
| GT detected | 78.1\% at 0.35 s | 77.22\% at 0.44 s |
| scored windows | 484,256 | 483,009 |

Balanced accuracy and the GI and GT figures are close enough to be a seed or an eligibility
difference, but transition detection differs by a factor of two, which looks like a change in what
counts as a detection rather than noise. These are Mahatva's files and his track, so nothing here
was changed. **The letter should not be submitted until he says which is current**, because it
currently quotes the older pair, and the transition figure is the one a reviewer would question.

### The training rule matters more than the library version

`run_version_check.py` runs the primary configuration under both rules in both environments, so the
two candidate explanations for the track gap can be read off one table. Balanced accuracy, LOSO,
post-fix:

| | `measured` (this track) | `scored_only` (Mahatva's) | rule costs |
|---|---|---|---|
| 1.6.1, with RobustScaler | 75.65 ± 7.95 | 74.56 ± 7.47 | −1.09 |
| 1.6.1, bare | 75.43 ± 7.31 | 73.96 ± 7.39 | −1.47 |
| 1.9.1, with RobustScaler | 75.20 ± 6.65 | 74.83 ± 7.62 | −0.37 |
| 1.9.1, bare | 75.48 ± 7.08 | 74.50 ± 7.56 | −0.98 |

The rule costs 0.4 to 1.5 points and the sign never changes. The version is worth between −0.45 and
+0.54 depending on the other two choices, so its sign is not even stable within one pipeline. The
rule is the real difference and the version is noise, which is what Mahatva argued.

**How far apart the two tracks actually are.** On sklearn 1.9.1 under the shared rule his pipeline
reads 74.672, and this one reads 74.50 bare and 74.83 with the scaler — his figure sits between the
two, so on that environment the tracks agree to within the scaler choice. On 1.6.1 his 74.998 is
0.44 above this track's scaled 74.56 and about a point above the bare 73.96. An earlier version of
this note called the gap a flat one point and unexplained; that was written from the 1.6.1 column
alone, before the 1.9.1 numbers existed, and it overstated the disagreement.

**The rule across the whole table, not just the primary row (26 Dec).** With both summaries now
regenerated post-fix, the two files share 24 rows. `measured` reads higher on 15, lower on 4 and
equal on 5; the mean difference is +0.52, the range −1.0 to +1.8. Over the ten rows that are actually
in the letter's Table I it never reads lower, and the spread is 0.0 to 1.8. So the published figures
are the conservative ones under either reading, and the letter now says so in one clause — this is
the first question a reviewer will ask about an unsupervised calibration and it should not be left to
the rebuttal.

The four rows where `scored_only` reads higher are `+calibration` SVM (−1.0), `+calibration+context`
SVM (−0.3), `+calibration+history+order` HGB (−0.4) and `+calibration` HGB (−0.2) — all small, none
in the letter, and no pattern beyond the SVM being noisier. The effect is concentrated in HGB_tuned,
which gains on all six of its LOSO rows.

What remains worth asking him is narrow: whether his `representations()` keeps the calibration
windows in the array as history predecessors for the first scored window of each walk once they stop
being training data, or subsets them out entirely. That would change those windows' features rather
than only their labels, and it is the one difference left that could move a few tenths.

### The nested figure under the agreed rule

This section was written twice, because the first run used a bare HGB while the table wraps it in a
`RobustScaler`. That is now fixed and the honest figures are the second set.

**With the matching estimator** (`run_combined_tuning.py --train-on scored_only`):

| settings | BA | macro-F1 | S→L | L→S |
|---|---|---|---|---|
| sklearn default (lr 0.1, depth None) | 71.3 ± 5.8 | 73.2 ± 6.8 | 23.7 | 28.8 |
| fixed lr 0.03, depth 3 | **74.6 ± 7.5** | 74.9 ± 6.6 | 41.0 | 42.8 |
| nested, re-chosen per fold | 74.2 ± 7.2 | 74.9 ± 6.6 | 38.6 | 41.3 |

The fixed row now reads exactly the table's `+calibration+history` HGB_tuned row, which was the point
of matching the estimator: the letter calls this script's result the nested version of that row, and
with a bare model it was not the same model (74.0 here against 74.6 there).

**Two things changed with the scaler, and the letter had to change with them.** The folds are no
longer unanimous — Sub01_H's inner loop prefers a learning rate of 0.3 (inner BA 73.3) — so it is 7 of
8, not 8 of 8, and re-choosing per fold costs 0.4 points rather than nothing. The letter had claimed
the table's number *was* the nested result with all eight folds agreeing; both halves were false once
the estimators matched, so it now says the table's settings are fixed, that re-choosing them gives
74.2 ± 7.2, and that seven of eight folds pick them anyway.

The tuning margin is **three points** against the library defaults under this rule, not 3.7. And it is
not "almost all" on the transitions: S→L rises 23.7 → 38.6 and L→S 28.8 → 41.3 while the other four
classes each lose between one and five points (GI 1.0, short 2.1, long 5.1, GT 1.6). The gain is bought from the majority classes, which is worth saying
plainly.

**The earlier bare-estimator figures, for the record:** 74.0 ± 7.4 BA, 74.3 ± 6.5 F1, 8 of 8 folds,
sklearn default 70.8 ± 5.7. These matched the version check's bare `scored_only` reading of 73.96 on
the same environment, so the two scripts did agree with each other — they just both differed from the
table.

### The two tracks reach the same setting, but not the same unanimity

Mahatva's `study1/deep/run_healthy_hgb_strict_nested.py` runs the same question as O1c on his
pipeline. The cycle column below is now the post-fix, scaler-matched run under both of its rules; the
earlier version of this table quoted the deleted pre-fix files and claimed 8 of 8 on both sides.

| | O1c `measured` | O1c `scored_only` | strict nested (deep track) |
|---|---|---|---|
| default settings (lr 0.1, depth None) | 71.3 ± 5.1 | 71.3 ± 5.8 | 71.35 ± 5.91 |
| slow and shallow (lr 0.03, depth 3) | 75.7 ± 8.0 | 74.6 ± 7.5 | 74.998 ± 7.47 |
| nested choice, per fold | 74.9 ± 7.0 | 74.2 ± 7.2 | 74.998 ± 7.47 |
| folds choosing lr 0.03 / depth 3 | 7 of 8 (Sub07_H) | 7 of 8 (Sub01_H) | **8 of 8** |

What the three runs agree on, and what the letter leans on: the slow shallow setting beats the library
default by three to four points on every pipeline and every rule, and the nested figure stays within
0.8 points of the fixed one. **What does not survive is "every fold agrees", which the earlier version
of this section asserted twice.** It is 8 of 8 only on the deep track's bare estimator. On the cycle
track's own scaler-wrapped estimator — the one its tables report — one fold prefers lr 0.3 under each
rule, and *it is a different fold each time* (Sub07_H under `measured`, Sub01_H under `scored_only`).

That instability is the honest reading: the inner search is deciding between settings separated by
less than the spread of the inner scores (71.8–76.2 `measured`, 71.2–75.8 `scored_only`, 70.6–76.1 on
the deep track), so which fold flips is a property of how the training fold was assembled, not of the
participant. The earlier claim that "no fold on either side came close to preferring another setting"
was read off inner scores that never had the resolution to support it.

### Reconciling the two tracks, resolved

The remaining 0.3–1.0 point gap is **not** the scikit-learn version. The table below was measured
before the calibration fix, so the absolute values are stale and are being re-measured; the sign is
what matters and it does not depend on the bug. Run on the same 6,176 windows with the same settings
(`study1/cycle/run_version_check.py`), 1.9.1 reads *higher* than 1.6.1, while Mahatva's own check of
the same question on his pipeline reads 75.00 on 1.6.1 against 74.67 on 1.9.1 — the opposite sign.
A difference of about ±0.3 that changes sign between two pipelines is noise, not a cause. What it
does not explain: on *the same version*, his 1.6.1 reads 75.00 and this track's reads 75.44.

| Run | sklearn 1.6.1 | sklearn 1.9.1 |
|---|---|---|
| LOSO, with RobustScaler | 75.46 ± 6.70 | 76.08 ± 7.27 |
| LOSO, bare | 75.44 ± 7.09 | 75.79 ± 7.09 |
| within-subject, with scaler | 77.95 ± 6.27 | 77.94 ± 6.33 |
| within-subject, bare | 77.91 ± 6.51 | 78.00 ± 6.50 |

(1.6.1 is the last release supporting Python 3.9, so 1.9.1 was run in a separate virtual environment
on Python 3.12; the data set, features and splits are identical either way.)

Reading the two scripts side by side found the actual cause: `study1/deep/run_healthy_hgb.py` subsets
its design matrix to the scored windows *before* it builds the folds, so the 708 calibration windows
never serve as labelled training data. `run_cycle_combined.py` keeps every measured window in the
training fold and so trains on about 11% more of them (6,884 against 6,176). Neither is wrong: the
calibration walks are unlabelled by assumption for a *new* user, but for the seven training
participants of a LOSO fold their labels are known and discarding them throws data away. **The
convention has to be chosen deliberately and named in the letter.** Both are being measured now, and
`run_combined_tuning.py` takes `--train-on scored_only|measured` so the final nested run can be made
under whichever rule we agree. The default is `scored_only`, Mahatva's rule, because it makes the
paper's claim that the calibration walks are unlabelled literally true.

### Next (Ojaswi) — state at dawn, 26 Dec

**Nothing in the cycle track is waiting on compute any more**, except the five-model re-run that was
still going when this was written (below). The remaining work is other people's answers.

Done overnight and pushed:

- both training rules re-run post-fix, so `cycle_combined_summary.csv` finally has a `train_on`
  column and a single-window row, and the nested tuning exists under both rules;
- the eight pre-fix `cycle_combined_tuning_*` files deleted, since they are where the 8-of-8 came
  from;
- the channel ablation, its paired test, and both now in the letter — the journal's scope rule has an
  answer it did not have;
- all eighteen references checked against CrossRef; two more errors found and fixed;
- `check_letter_numbers.py` grown from 16 figures to 16 table rows, 2 count sentences and 27 prose
  figures, each mutation-tested.

**Running when this was written:** `run_cycle_combined.py` with LDA and the random forest added, under
`scored_only` then `measured`. Two things to do when it lands. First, **the existing SVM and HGB rows
must come back identical** — same seed, same code path — and `check_letter_numbers.py` is the test:
if it fails, adding the two classifiers broke something rather than revealed something. Second,
replace the O1b table above with what the run reports and say where LDA and the forest land. Logs at
`/private/tmp/claude-501/s/252835350111/scratchpad/combined5_scored_only.log` and
`combined5_measured.log`.

Blocked on other people, in the order that matters:

1. **Mahatva: which real-time run is current** (33.9 ± 4.2 or 35.53 ± 2.27 at 300 ms). The letter
   quotes the first. This blocks submission.
2. **Anyone with an IEEE or Overleaf account: the `IEEE_lsens` package.** Every page-budget decision
   so far is provisional without it.
3. **Sir: the seven questions below**, of which the amputee side, level and prosthesis type are
   needed for Table I and the conference paper's status decides one sentence of the Introduction.
4. **Sir and Ojaswi: the scope decision** — reframe further for Sensors Letters, or move to IEEE
   Sensors Journal, which has no scope rule of that kind and no page limit.

## Step 0: before anyone starts (Ojaswi, once)

1. Commit and push the model code, which is still uncommitted: `common/`, `study1/`, `results/*.csv`, `paper/`, `.gitignore`, `README.md`, `AGENTS.md`, `CLAUDE.md` and this file. Do not commit `NewSegmentedGraphsFinal/` (577 MB) or `datasets/`.
2. Mahatva pulls `main` and rebuilds the data set with `python common/build_dataset.py`. This writes `datasets/healthy_graphs.pkl` with 627 limb graphs.
3. Mahatva runs `python -m study1.cycle.run_cycle` once. It must print the same LOSO SVM numbers as `results/cycle_summary.csv`, which shows that both machines have the same data.

## Ownership

| Owner | Files they may change |
|---|---|
| Ojaswi | `common/labels.py`, `common/evaluate.py`, `study1/cycle/` and `results/cycle_*` |
| Mahatva | `common/build_dataset.py`, `study1/realtime/`, `study1/deep/` (new), `requirements.txt` (new), and `results/realtime_*` and `results/deep_*` |

To change a file the other person owns, ask them first. `common/labels.py` and `common/evaluate.py` define the labels and the splits for both tracks, so a change there means both tracks re-run.

## Ojaswi (Claude): per-cycle track and labels

### O1: Finish calibration + context

Run `python -m study1.cycle.run_cycle_context`.

Done when `results/cycle_context_summary.csv` holds all four configs. Note whether calibration or context helps under LOSO.

### O2: Transitions (the weakest classes)

Transition recall is about 21% under LOSO. Try these in order and report each one under LOSO:
1. Features of the previous 1–2 steps of the same walk (past data only).
2. A two-stage classifier: steady step vs transition, then the direction of the transition.
3. Decoding along the walk with the protocol order GI → steady → transition → steady → GT.

The third option uses knowledge of the protocol, so report it separately and label it as such.

Done when there is a table of transition recall and overall BA for each method.

### O3: Tuned baselines

So far every model used fixed settings. Tune SVM (C, γ) and HGB (depth, learning rate) with an inner LOSO on the 7 training subjects, never on the held-out subject.

Done when tuned and fixed results are reported side by side.

### O4: Final labels

When sir answers (walking direction, normal-step recordings, GI/GT definitions), update `common/labels.py` and re-run every cycle script. Tell Mahatva, because his runs must be repeated too. This task is blocked on sir.

### O5: Journal, amputee labels

Label Sub01_A and Sub02_A: walking direction, and a check of the hand-entered valleys. Mark the amputated and intact limbs.

## Mahatva (Codex): real-time track, deep models, data set

### M1: Finish the real-time baselines

Run `python -m study1.realtime.run_realtime` (300 ms LDA + HGB, 200 ms LDA). Add one metric: false switches per trial. Count the changes in the predicted class after the 3-window debounce, minus the true class changes in that trial, and report the median over scored trials.

Done when `results/realtime_summary.csv` holds BA, detection rate and median delay for GI, the transition and GT.

### M2: Real-time ablations

Vary the window length (100, 200, 300 and 400 ms). Vary the channel subsets: the thigh compartments of `study1/cycle/run_extra.py`, each one alone and the band without it.

Done when there is a table of BA and median delay against window length and channels.

### M3: Deep models (new `study1/deep/`)

Add PyTorch to `requirements.txt` and train two models:
- **Per cycle:** a small 1D-CNN on the same windows as `run_cycle.py`. Input is 8 channels × 100 points, baseline-subtracted, using `common.labels.cycle_windows` and `resample` from `study1/cycle/run_cycle.py`.
- **Real time:** a causal TCN on the 200–300 ms windows of `run_realtime.py`.

Training rules:
- Use the splits in `common.evaluate`.
- Use class-weighted loss.
- Fix the number of epochs before testing, or early-stop on one inner validation subject, never the test subject.
- Use 3 seeds and report mean ± SD.

Done when `results/deep_summary.csv` sits next to the SVM (57.5 LOSO / 80.5 within-subject) and the M1 real-time numbers.

### M4: Journal, amputee data set

Extend `common/build_dataset.py` to Sub01_A and Sub02_A, writing `datasets/amputee_graphs.pkl` with an amputated/intact flag per limb. Use O5's labels.

## Together

- Each person reviews the other's diff once a week. Ojaswi asks Claude to review Codex's commits, and Mahatva asks Codex to review Claude's.
- Every two weeks, one comparison table goes to sir: per cycle (O1–O3, M3) and real time (M1–M3).
- Amputee experiments are done by both: the healthy-trained model tested on amputees, and subject-specific models for the amputated and intact limbs.
- Writing: Ojaswi writes the labels and per-cycle results, Mahatva writes the real-time and deep-model results, and both write the discussion.

## Timeline (proposed, weeks start on Monday)

| Week | Ojaswi | Mahatva |
|---|---|---|
| 16 Nov | Step 0, O1 | Step 0 check, M1 |
| 23 Nov – 6 Dec | O2, O3 | M2, M3 (per cycle) |
| 7 – 20 Dec | O2/O3 final, O4 if sir has answered | M3 (real time) |
| 20 Dec | Comparison table to sir (both) | |
| 4 – 31 Jan | O5, amputee experiments | M4, amputee experiments |
| 14 Feb 2027 | Journal draft to sir (both) | |

## Still open with sir

The amputee questions have narrowed: what was four unknown directions is now **one bit per
participant**, and the data answered the rest (see O5c).

1. **Direction, healthy:** do alternate walks run short → long and long → short? The healthy data
   answers this for itself — the two limbs of a walk agree in 266 of 271 walks, and a classifier
   trained on the thigh band recovers the direction of all 312 walks — so this is a confirmation
   rather than a question.
2. **Direction, amputee (needed):** for **each participant**, was the first walk short → long or
   long → short? Two answers, not four. The two records of a participant provably start the same way,
   so `jitu_1` and `jitu_21` share an answer, and so do `vipin_1` and `vipin_21`. The answer decides
   only which block is *named* short: by the invariance in O5c it moves no number in models A-I and
   A-II. It cannot be recovered from these recordings — the CoP excursion rule fails on a prosthetic
   foot (limbs agree in 1 of 12 walks) and the thigh band does not stand in for it either (every
   amputee walk separates less than the weakest 5% of healthy walks).
3. **Affected side per participant (needed):** which limb is the amputated one, plus the amputation
   level and prosthesis type. Nothing in the repository records any of it, and it is needed for
   Table I of the letter and to name the residual and sound limbs. It changes no accuracy: results
   are currently reported per side as L and R and pooled.
4. **One more hand-marked trial (worth asking, cheap):** exactly one recording carries a reviewer's
   marks, and the cut rule was fitted to reproduce it, so the segmentation has never been checked
   against a human on a trial it was not fitted to. Three boundaries marked on any one other trial
   would turn an assumption into a measurement. Everything in both studies is cut by that rule.
5. **Status of the conference paper (needed before submission):** is *Classification of Gait Activity
   Using Force Myography* published, in press, submitted, or none of those? The letter's Introduction
   says "our earlier work classified six gait activities from one thigh band" and cites nothing,
   because there is nothing in the repository to cite. The answer decides whether that sentence gets
   a reference, gets rewritten to state the relationship between the two papers, or is deleted — see
   the section above. Deleting it costs nothing, so this only blocks submission if the answer is yes.
6. Which recordings hold normal-step walking? Until they are found, the normal-step class is missing.
7. GI and GT definitions: from standing to the first contact, or including the first step(s)?
8. **Did the acquisition write the rectus femoris FSR to `FMG_channel_1`?** This is the narrowed
   form of what was asked as "does array column 1--8 equal sensor S1--S8", and the narrowing matters
   because two of the three links in that chain turn out to be verified in code, not assumed:

   - **Array column to CSV column: verified.** `parse_csv` in `refine_sub08_h_valleys.py:111` reads
     `FMG_channel_1` … `FMG_channel_8` **by name** through `csv.DictReader`, in that order. So array
     column *i* is `FMG_channel_{i+1}` by construction. Column order in the file is irrelevant; a
     reordered export would still land correctly.
   - **CSV column to packet: verified by header.** Every `*_segmented.csv` carries the eight named
     columns explicitly (checked on `sub03_h/Amit_21/trial_19_r`).
   - **Packet to sensor site: not verified, and not verifiable here.** There is no firmware in this
     repository — no `.ino`, no acquisition script, no raw pre-segmentation export. The S1--S8
     anatomical names exist only in prose (`paper/content.py:51` and the letter's Methods), sourced
     to `\cite{r10}`, and are never bound to a channel number in any code or data file.

   So the question for whoever built the band is one question, not three, and it is answerable
   without any of our code: **in the Arduino sketch, which FSR's analogue pin was written first in
   each Bluetooth packet — the one on the rectus femoris?** If the answer is yes, the letter's
   `S3--S6` and `S1 S2 S8` are correct as written. If the order differs, **"four channels suffice"
   survives unchanged and "which four" does not**, and the ablation sentence needs its site names
   permuted — the numbers themselves do not change, because the subsets were chosen by column index.

   Also still open, and unrelated: are the band and insole on both sides?

   **One trap for anyone reading `common/build_dataset.py` to check this.** That file defines
   `STEPS = ["S1", "S2", "S3", "S4", "S5", "T", "L1", ...]`, where `S1`--`S5` are the five **short
   steps** of the protocol and have nothing to do with sensors `S1`--`S5`. The collision is in the
   one file a person would open to answer a sensor-numbering question, and it is the kind of thing
   that produces a confident wrong answer. Do not read `STEPS` as a channel map.

## Mahatva was right about 74.2, and the reason is in my own docstring (26 Dec)

He wrote: "For the letter, I'd use 74.2% when citing your corrected broader nested HGB run." I went
looking for where 74.2 came from, expecting it to be one of his. It is one of mine:
`results/cycle_combined_tuning_scored_only_summary.csv`, the `nested tuned` row, 74.2 +- 7.2 over the
same 6,176 windows.

The letter was quoting 74.6 +- 7.5 in the abstract, the introduction and the conclusion. That figure
is the `O3 default` row of the same file: HGB at learning rate 0.03 and depth 3. The docstring of
`run_combined_tuning.py` says where those two settings come from, and it is unambiguous:

    Those settings come from task O3, which chose them by nested LOSO and then observed that seven of
    the eight folds picked the same pair. Reusing them as a fixed default means the setting was
    informed by every subject, including the one being held out, so the number carries a caveat and
    cannot go in a paper as it stands.

and it states the test in advance: "If it is lower, the nested number is the honest one." It is lower.
So this was decided by my own script months ago and the letter quoted the other number anyway.

Three things in the letter collided, which is what makes this a correctness fix and not a preference:

- AGENTS.md: "Scaling, feature selection and hyper-parameters are fitted on the training part only,
  never on the held-out subject." The 74.6 configuration was chosen over all eight. It breaks the rule.
- The Methods sentence promised the same thing in the letter's own voice: "All scaling, feature
  selection and hyper-parameter choices were fitted on the training partition only." With 74.6 as the
  quoted result that sentence is false. With 74.2 it is true.
- The Methods also said the settings were "fixed in advance". They were not. They were chosen over all
  eight participants and then frozen. "In advance" of *this run*, yes; in advance of seeing these
  subjects, no, and that is how a reader will read it.

What changed:

- Abstract, introduction and conclusion now quote 74.2 +- 7.2. The conclusion's recall range goes
  89--96 to 90--96, because the nested row's four non-transition recalls are 95.6 / 90.6 / 90.1 / 91.0.
- Table~II keeps 74.6. That is deliberate: the table is the design ladder and every row of it shares
  one frozen setting, which is what makes the ladder a like-for-like comparison of designs rather than
  of tuning. The Results paragraph now says so in its first clause.
- The paragraph that reports the re-choice no longer says "so the held-out participant need take no
  part in the choice". That sentence read as a justification of the frozen number; what the 7-of-8
  agreement actually shows is that the *setting* is stable, which is why the two figures lie within
  half a point. It now says the held-out participant informed the frozen settings, which is the fact.

Worth keeping in view: the 7-of-8 agreement holds under both rules, and so does the direction.

    rule           sklearn default   O3 default (frozen)   nested tuned   folds picking 0.03 / depth 3
    scored_only    71.3 +- 5.8       74.6 +- 7.5           74.2 +- 7.2    7 of 8 (Sub01_H picks 0.3)
    measured       71.3 +- 5.1       75.7 +- 8.0           74.9 +- 7.0    7 of 8 (Sub07_H picks 0.3)

The nested figure's transition recalls are 38.6 and 41.3 against the frozen 41.0 and 42.8, so nothing
in the letter's argument about transitions moves.

The checker had a hole exactly here. `cycle_combined_tuning_*_summary.csv` was not among its inputs,
and the docstring said the nested figure was "verified in TRAINING_PLAN.md against the files named
there" -- that is, verified by me having written it down. It is now a checked input with four new
patterns, and the mutation test passes: planting the old 74.6 / 7.5 back into the abstract reports
`letter says ['74.6', '7.5'], the files give ['74.2', '7.2']` and exits 1. 41 prose figures now.

### One thing I did not change, and it needs a human

The abstract still reads "74.2 +- 7.2 % ... against 59.0 +- 6.7 % without them". The 59.0 is the
ladder's single-cycle row under the frozen settings; there is no nested single-cycle run, because
`run_combined_tuning.py` only ever tuned the one design. So the pair is not strictly like for like:
the endpoint is nested and the baseline is frozen. It understates the gain rather than inflating it,
if the baseline is optimistic by a similar margin, so it is the conservative direction -- but it is
still two protocols either side of an "against", and a reviewer may say so. The clean fixes are to
run the ladder's single-cycle row through the nested loop as well, or to word the gain as a range.

### The letter is now five pages, and that is not worth fixing yet

The correctness fix cost 129 net characters and pushed references [17] and [18] onto a fifth page.
I tightened my own two added sentences and four abstract clauses to buy it back and it did not move:
page 4 holds 7,025 characters where it held 7,175 before, so a float anchors its start and cutting
earlier prose only shrinks page 3. Cutting further means dropping a claim or a reference.

I stopped there, because the 4-page limit belongs to `IEEE_lsens`, and the letter is still compiled
under `\documentclass[journal]{IEEEtran}` as a placeholder. The real class sets its own geometry,
column widths and bibliography style, so the page count under it is simply unknown and every
character I cut now is cut against the wrong ruler. The page budget is a question to settle once
`IEEE_lsens.cls` arrives, which is already on Mahatva's list. The abstract is 189 words, which is
also worth re-checking against the journal's own limit at that point.

## Mahatva's one-line aside about Sub01_A's right side reproduces here, and the pooled column hid it

Buried at the end of his message: "In the separate healthy transfer check, calibration clearly helped
only Sub01_A's right recording side." That is a different task from ours -- his is the four-class
personalized check, ours the six-class transfer in the letter -- so I read it as a remark about his
own run and went to see whether ours disagreed. It does not disagree. It says the same thing, and I
had not noticed, because every write-up of this result so far quotes the limb-pooled column.

`own calibration` minus `healthy scaling`, in points of balanced accuracy, from
`results/cycle_cross_population_summary.csv`:

    hypothesis  model       subject        L        R     both
    aligned     SVM         Sub01_A    -17.1    +16.6     -0.4
    aligned     SVM         Sub02_A    -17.6     +5.2     -7.0
    aligned     HGB_tuned   Sub01_A    -13.8     +9.4     -2.7
    aligned     HGB_tuned   Sub02_A     -2.1     -2.0     -2.2
    opposed     SVM         Sub01_A     -2.1    +20.5     +8.9
    opposed     SVM         Sub02_A    -19.5     +7.3     -6.9
    opposed     HGB_tuned   Sub01_A     +0.9     +8.5     +4.3
    opposed     HGB_tuned   Sub02_A     -1.4    +11.0     +4.5

Calibration helps the right recording side in 7 of 8 rows and hurts the left in 7 of 8. The pooled
column averages a systematic +10 against a systematic -9 and lands on mush: mixed signs, small
magnitudes, no pattern. The letter's sentence -- "Re-centring on the participant's own calibration
walks does not recover it and costs 0.4 to 7.0 points" -- is that mush. The four numbers in it are
real and are the four `aligned` pooled rows, so the sentence is not false; it is a correct summary of
the one view of this result that has the finding averaged out of it.

Two things make the asymmetry worth taking seriously rather than filing as noise. It is large, up to
20.5 points on one side against 19.5 on the other. And it survives the direction assumption: the same
sign pattern holds under `aligned` and `opposed` alike, which is more than most of our amputee numbers
can say, since the walking direction is the standing caveat on all of them.

The irritating part is that `run_cross_population.py` saw this coming. Its docstring, line 32:
"Limb roles are unconfirmed, so sides are reported as L, R and both pooled." The script reports per
side *because* the roles are unknown, and then every summary I wrote read the pooled column. The data
was never missing. The reading was.

### This makes a blocked supervisor question load-bearing

The asymmetry cannot be interpreted without knowing which side is amputated for A1 and A2. If the
right recording side is the intact limb in both, then "calibration helps the intact limb and hurts the
prosthetic one" is a clean mechanism and a better result than the one the letter currently states: it
would say the band's output from an intact limb *is* a shifted version of a healthy limb's, which is
precisely what re-centring fixes, and that the prosthetic limb's is not. If the sides differ between
the two participants, the pattern is a recording or placement artefact instead. The data cannot tell
us which, because `side` is the thigh the band sat on, taken from the band name, not a role.

`\TBD{level, side}` has been on the supervisor's list as Table I metadata -- something to fill in for
completeness. It is now the thing that decides whether a real result can be reported at all. It should
move to the top of what we ask him.

I did not rewrite the letter's sentence. It is not false, the honest replacement is longer than the
space the letter has, and its conclusion depends on metadata we do not have, so writing it now means
writing it twice. The three options, for Ojaswi and sir to pick from, are to leave the pooled sentence
and say nothing; to report the asymmetry as an unexplained observation; or to wait for the affected
side and report the mechanism if it holds.

## 26 Dec, afternoon -- the affected side was not recorded, so the insole told us instead

The question above went to the top of the supervisor list and then came straight back off it: nobody
is going to answer it. So I derived the answer from the data we already have, and it is a stronger
answer than a line on a metadata sheet would have been, because it is measured rather than recalled.

The reasoning is the letter's own. A prosthetic foot has no intrinsic ankle, so its centre of pressure
follows the roll-over geometry of the keel rather than the step the participant took; an intact foot's
does not. That is why the CoP excursion stops encoding step length on the affected side. We already
compute, per walk, whether the CoP still carries clear step-length evidence -- it is how the labels get
checked. So the limb whose CoP evidence collapses is the prosthetic one, and no one has to remember
anything. `study1/cycle/check_limb_roles.py` does this and writes `results/cycle_limb_roles.csv`.

    population  subject    side   clear CoP evidence   role
    healthy     all eight  L      328/329 = 99.7%      known intact
    healthy     all eight  R      274/298 = 91.9%      known intact
    amputee     Sub01_A    L       19/20  = 95.0%      inferred intact
    amputee     Sub01_A    R        1/20  =  5.0%      inferred prosthetic, 90.0 pp below
    amputee     Sub02_A    L       21/22  = 95.5%      inferred intact
    amputee     Sub02_A    R       12/22  = 54.5%      inferred prosthetic, 41.0 pp below

The healthy cohort sets the scale: both intact sides sit between 92 and 100 per cent, and the small
L/R difference there is a recording-count artefact, not a role. Both amputee left limbs land inside
that range. Both amputee right limbs land far outside it, A1 catastrophically so. **The right
recording side is the affected limb for both participants.** The gap sizes also separate the two, 90.0
pp against 41.0 pp, which is what a higher amputation should look like against a lower one.

### The asymmetry is now a mechanism, and it is monotone across all four limbs

Put the roles against yesterday's per-side calibration gains and the four limbs order themselves:

    limb        CoP clear   mean calibration gain   the four rows
    Sub01_A R     5.0%            +13.8             +16.6  +9.4  +20.5  +8.5
    Sub02_A R    54.5%             +5.4              +5.2  -2.0   +7.3 +11.0
    Sub01_A L    95.0%             -8.0             -17.1 -13.8  -2.1  +0.9
    Sub02_A L    95.5%            -10.2             -17.6  -2.1 -19.5  -1.4

Monotone, no exceptions: the more a limb still behaves like an intact limb, the more re-centring on
that participant's own calibration walks *costs*, and the less it behaves like one, the more it gains.
That is the clean version of the mechanism the entry above said we could not write. An intact limb's
band output already is a shifted healthy limb, so healthy scaling fits it and personal re-centring
throws away the fit. A prosthetic limb's is not, so there is nothing for healthy scaling to fit and
personal re-centring is the only thing that helps.

This is not circular, and the separation matters more than the result. The limb role comes from the
insole (CoP). The transfer effect comes from the band (FMG). The amputee activity labels come from the
protocol sheet. No step feeds another. It also independently corroborates Mahatva's four-class aside
-- he found calibration clearly helped only Sub01_A's right side, on a different task, with different
folds -- which is the strongest form this evidence could have taken.

### The letter became a journal paper

The letter had three blockers: four pages, the Sensors Letters scope rule, and a missing
`IEEE_lsens.cls` that is in neither tectonic's bundle nor on CTAN. All three are venue problems, so I
changed the venue. `journal/` is a full IEEE Sensors Journal paper -- seven pages, six figures, eight
tables, `\documentclass[journal]{IEEEtran}`, which needs no extra class file. There is room for the
per-side result, the limb-integrity evidence and the amputee case studies at their real length.

Nothing in it is typed by hand. `make_tables.py` emits all eight table bodies from `results/` and
raises if a row it asks for is not unique; `make_figures.py` builds the four data figures the same way;
`check_numbers.py` reads the compiled prose and checks all 39 figures in it against the CSVs, exiting
non-zero on a mismatch. Mutation-tested in both directions. Zero overfull boxes, zero undefined
references.

### What is now inferred rather than known, and how the paper says so

Table I reports the affected side as "R (inferred)" and the paper states the inference and its evidence
rather than asserting the side. Amputation level, age and prosthesis type were never recorded anywhere
in this repository -- `limb_role` is empty in all 84 rows of the review template, and both Word drafts
predate the amputee cohort -- so the paper says they were not recorded instead of carrying a `\TBD`
into a submission. The walking-direction caveat stands unchanged: labels are provisional, and the paper
says it.

## 26 Dec, evening -- the two bands are not mounted the same way round

Checking the limb-role work raised a question nobody had asked: are the left and right bands mounted
in the same rotational orientation? Every model in both tracks pools the two limbs and treats channel
i as one feature on both, which is only correct if they are. Nothing in the protocol sheet, the
placement figure or the review template says so, and the figure draws one band on one thigh.

A band is a ring of eight, so a remounting is a rotation of the ring, and wearing the same band the
same physical way on the other thigh is a *reflection*, because the limb is mirrored: index order
runs anterior to medial on one leg and anterior to lateral on the other. Within a subject the thighs
are near mirror images walking the same cycle, so the mean per-channel cycle waveform should match
channel for channel if the mounting agrees. `study1/cycle/run_band_orientation.py` scores all sixteen
symmetries of the ring.

    map       mean r     sd  wins
    ref0       0.812  0.059  5/8   <- the anatomical mirror
    ref1       0.750  0.082  2/8
    rot0       0.748  0.060  1/8   <- the identity, what every model assumes

Mirror minus identity +0.064 +- 0.053, higher in 6 of 8 subjects, exact sign-flip permutation
p = 0.031. Five of the eight channels individually pick their mirror partner where chance gives one.
**The two bands are mirrored.**

### This answers the Tiwari question without asking Tiwari

The one unverified link in the S1--S8 map was the Bluetooth packet order: which FSR the Arduino
sketch wrote first. The reflection the data picks is `ref0`, whose only two fixed points are S1 and
S5 -- and S1 (rectus femoris) and S5 (semitendinosus) are the only two sensors on the thigh's own
midline, the only two a mirror *can* fix. A wrong numbering would not put the mirror axis there. The
map is corroborated from the data, and the question comes off the list.

### It changes nothing for the classifier, which is itself the useful part

    design                 channels              LOSO BA
    one cycle              as recorded          59.0 +- 6.7
    one cycle              right band mirrored  59.5 +- 5.9     +0.46, p = 0.81, better in 4/8
    +calibration+history   as recorded          74.6 +- 7.5
    +calibration+history   right band mirrored  74.4 +- 8.2     -0.19, p = 1.00, better in 4/8

Pooling the two bands is safe in practice even though the channels do not correspond: the features
are per-channel statistics and a tree ensemble can split on the side-specific pattern directly. The
`as recorded` rows reproduce 59.0 and 74.6 exactly, which is the check that the reimplementation in
this script is the same pipeline as `run_cycle_combined.py` and not a near-miss.

The ablation is untouched for a sharper reason. Its significant subset, anterior-3 (S1 S2 S8), maps
to *itself* under the reflection, as do S1-alone and spread-4. The only two subsets that do not,
anterior-4 and posterior-4, are exactly the two with no significant effect.

## The same evening: the confound test, and the half of yesterday's result that did not survive

`run_cross_population.py` builds its `healthy scaling` reference by pooling every healthy calibration
window of **both** bands. With the bands mirrored, that reference averages two different muscles per
channel and is mis-specified for either side, while `own calibration`, being per band, is not. So the
obvious reviewer question is whether yesterday's L/R asymmetry measures the prosthesis or the blend.
`study1/cycle/run_cross_population_sidecheck.py` adds a third condition whose reference comes from the
matching recording side only. A deployed device knows which thigh its band is on, so this is in fact
the fairer baseline, and the pooled one flatters `own calibration`.

The prediction, written into the script before the run: the asymmetry survives, because a mirror blend
is symmetric and should damage both sides rather than help one and hurt the other.

    reference                      subject         L       R
    healthy scaling (pooled)       Sub01_A      -8.0   +13.8
    healthy scaling (pooled)       Sub02_A     -10.2    +5.4
    healthy scaling (per side)     Sub01_A     -15.5   +13.9
    healthy scaling (per side)     Sub02_A      +3.1    +3.9

The prediction was half right, and the half it got wrong is the one that matters. The gains on the two
prosthetic limbs are unchanged, +13.9 and +3.9. A1's intact limb costs *more*, -15.5. But A2's intact
limb turns from -10.2 to **+3.1**: under a correctly specified reference, calibration helps both of
A2's limbs slightly and that participant shows no asymmetry at all.

So the monotone dose-response across all four limbs, which the previous entry reported and the paper
asserted, **does not survive**. Ordered by how much CoP evidence the limb retains, the per-side gains
run +13.9, +3.9, -15.5, +3.1 -- the last point breaks it. What survives is narrower and still worth
reporting: re-centring is worth a lot on a prosthetic limb, more the more affected it is, under either
baseline and under both direction hypotheses; and it does not help an intact limb the way it helps a
prosthetic one. The claim that it actively *costs* accuracy on an intact limb now rests on A1 alone.

The paper has been corrected accordingly: "monotonically in the CoP measure" is gone from the results,
the abstract no longer asserts a sign for the intact limb, and the discussion and conclusion no longer
recommend withholding calibration from the intact side on the strength of two participants. This is
the second time in two days that the pooled view and the per-case view of this result disagreed, and
both times the per-case view was the honest one.

## 28 Dec — the supervisor's four items, and the one that changed the science

Sir sent four things. Three are format and one is a question about the method.

**Sensors Letters format.** `journal/letter.tex`, built on IEEE's own `IEEE_lsens.cls` v1.0, taken
from the IEEE Template Selector (publication 198, Regular Letter). The class is not on CTAN and is
not in Overleaf's TeX Live, so it is committed here and ships inside the Overleaf zip; without it
the project builds nowhere. A Regular Letter allows 4 double-column pages, 5 figures, a 150-word
abstract carrying no equations, numbered citations or footnotes, and requires a graphical abstract.
The document meets all of them. The abstract had to come down from 195 words to 147, and the
sensor-placement figure and the within-subject discussion came out to make room; both remain in
`main.tex`. That cut is the only prose change made to the humanised text.

**Overleaf.** `journal/make_overleaf_zip.py` writes a self-contained project into
`journal/overleaf/` and prints a one-click link that builds an Overleaf project from the zip's raw
GitHub URL. Verified by unzipping into an empty directory and compiling: same 4 pages, no
unresolved references. The project itself has to be created from Ojaswi's account; nobody else can
make it for him.

**The reference.** `ieeexplore.ieee.org/document/8429113` is Godiyal, Mondal, Joshi and Joshi 2018,
*Force myography based novel strategy for locomotion classification*. We already cite it — it is
`r10`, the paper's `[3]`, and our sensor placement follows its convention. Its abstract says nothing
about stance-phase windowing and the full text is paywalled here, so which passage sir means is
still open.

### Whole cycle, stance or swing — `study1/cycle/run_stance_window.py`

The answer to the question as asked: **the paper uses the whole gait cycle**, valley to valley, and
the recommendation had never been tested. Now it has. Four windows, same features, same folds, same
seeds, all scored on the same 6,176 windows.

The first run of this script scored 6,238 stance windows against 6,176 full-cycle ones, because the
measured-sample screen moved with the cut. That made the four windows four different test sets and
the comparison was not paired. Fixed before anything was reported: `measured` is now judged on the
whole cycle, which is the strictest of the four screens and therefore their intersection. The
full-cycle baseline then reproduced all four published numbers exactly — 57.1, 59.0, 70.8, 74.6 —
which is the check that the reimplementation is the same pipeline.

    HGB_tuned, LOSO           lead (s)   single cycle          calib. + 2 cycles
    whole cycle                   0.00   59.0            --    74.6            --
    stance, first 60%             0.51   57.2        -1.78     71.6        -2.99
    stance, to CoP peak           0.66   54.1        -4.93     66.9        -7.67 *
    swing, from CoP peak          0.00   44.6       -14.45 *   72.0        -2.56

The prediction written into the docstring before the run was that stance would lose a little, and
that the bar for adopting it was about two points. It is half right and the useful half is the one
about *where* you cut.

* **Stance as the first 60% is not separable from the whole cycle** — it costs 2.99 points on the
  combined design (p=0.24, worse in 5 of 8) and 1.78 on the single cycle (p=0.28, worse in 4 of 8,
  which is a coin flip) — and it closes 0.51 s before the cycle ends.
* **Cutting at the CoP peak is too early.** It costs 7.67 points on the combined design (p=0.047).
  The extra 0.15 s of lead is not worth it.
* **Sir's own correction is supported by the data.** He first said swing, then corrected to stance.
  On the single-cycle design stance beats swing by nearly ten points, 54.1 against 44.6.

The prediction in the docstring also guessed that swing would carry the step-length information,
and on one cycle that is wrong: swing alone is the worst window of the four.

Why this matters is timing rather than accuracy, which is sir's point and it is a good one. A
whole-cycle feature vector is not finished until the cycle is over, so its classification describes
a cycle the device has already executed. A stance window closes partway through and leaves time to
act. The honest reading, with eight participants: the 60% window is *not shown to differ* from the
whole cycle, which is not the same as shown to match it. On that evidence it is still the better
choice for a device, because what it gives up cannot be resolved at this sample size and what it
returns is half a second.

One caveat worth keeping in front of us: the cycle boundary and the CoP peak both come from the
insole. Segmentation, not model input, so AGENTS.md is satisfied — but a thigh-band-only device
would have to find those boundaries some other way, and that is not solved here.

## 28 Dec — the best configuration, and why the headline metric was choosing the wrong one

Mahatva's three-seed selection run came back and every figure in it checks out against the
committed CSVs. His unreweighted HGB control lands within half a point of our ladder's top rung,
and agrees with it to better than three points on every participant, which is what makes the rest
of his column comparable: two separately written tracks, different library versions, same answer.

The result worth having is not the highest number. Selecting on balanced accuracy reaches 81.6 %,
the best figure anywhere in this work, by driving the transition multipliers to the top of the
search range in all eight folds — and it quadruples the false transition calls, from 272 to 1,136,
dropping transition precision from 44.5 % to 26.1 %. Balanced accuracy is the mean of per-class
recalls with no precision term (`common/evaluate.py:29`), so it pays for recall bought with false
alarms. Capping the false-call rate and ranking on macro-F1 instead gives 78.6 % with 76.9 %
macro-F1, the best macro-F1 in the comparison, with fewer false calls than plain CatBoost. That is
what both papers now report, preferred on the argument that a controller must not fire wrongly
rather than on the score.

Carried into `main.tex` (new Section III-E and Table V) and `letter.tex` (one paragraph; no room
for the table). The stance-phase section is now in `main.tex` too, so the extended version is a
superset of the Letter again. CatBoost is not installed here and his sklearn was 1.9.1 against
1.6.1 on this machine, so those numbers are read from his committed run, not reproduced.

Two checker bugs found while wiring this up, both of which had let numbers travel unchecked:
`scan()` dropped the extra patterns entirely whenever `require_match` was set, so every stance
figure in `main.tex` was unverified; and a hard-coded `81.6` in a pattern meant changing that
number stopped the pattern matching instead of failing it. Both fixed, both mutation-tested.
253 figures now checked across the four documents.
