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

### O1b: calibration + 2-window history combined (`results/cycle_combined_summary.csv`) — done

`study1/cycle/run_cycle_combined.py`. Calibration (O1) and the 2-window history (O2) were found
separately; this run puts them in one model.

Scored on 6,176 windows, which is the same set as the deep track (see "Reconciling the two tracks"
below), so these rows compare directly with `results/deep_healthy_hgb_summary.csv`.

| Config | SVM | HGB | HGB tuned |
|---|---|---|---|
| history only (no calibration) | 63.6 ± 10.4 | 66.1 ± 7.3 | 70.8 ± 6.4 |
| + calibration only (no history) | 63.4 ± 8.9 | 64.0 ± 4.0 | 65.8 ± 6.5 |
| + calibration + context (previous 1) | 70.1 ± 9.0 | 69.2 ± 4.7 | 74.4 ± 6.9 |
| **+ calibration + history (previous 1 and 2)** | 71.4 ± 8.6 | 71.9 ± 5.4 | **75.5 ± 6.7** |
| + calibration + history + order filter | 72.2 ± 8.5 | 75.1 ± 6.8 | 77.6 ± 7.0 |

Within-subject, `+calibration+history` reaches 81.2 ± 7.2 (SVM) and 78.0 ± 6.3 (HGB tuned).

Transition recall is where the change is largest: S→L 43.0 and L→S 46.1 for the best model, against
19.3 and 24.6 for the O1 best. `history` alone with the tuned HGB (70.8) is close to the combined
result, so most of the transition gain comes from the history rather than from calibration;
calibration alone is the weakest of the three additions.

The order-filter row uses knowledge of the protocol order and is listed apart for that reason.

### O1c: the tuned setting survives a strict nested re-run (`results/cycle_combined_tuning_summary.csv`) — done

`study1/cycle/run_combined_tuning.py`. The 75.5 above used HGB at learning rate 0.03 and depth 3,
which O3 had chosen while looking at all eight folds, so the setting was informed by the held-out
subject and the number carried a caveat. This run removes it: for each held-out subject the settings
are chosen by an inner LOSO over the seven training subjects only, then refitted and tested once.

**All eight folds chose learning rate 0.03 and depth 3**, so the nested result and the O3 default are
the same model and the same number.

| Settings | LOSO BA | macro-F1 | S→L | L→S |
|---|---|---|---|---|
| sklearn default (lr 0.1, depth None) | 71.7 ± 5.4 | 73.7 ± 6.0 | 25.7 | 30.6 |
| O3 default (lr 0.03, depth 3) | 75.4 ± 7.1 | 74.9 ± 6.2 | 42.6 | 47.2 |
| nested tuned (chosen per fold) | 75.4 ± 7.1 | 74.9 ± 6.2 | 42.6 | 47.2 |

Inner balanced accuracies ranged from 72.0 to 76.6, so no fold was close to preferring another
setting. The caveat is gone and the number can go in the paper as a nested-LOSO result.

Tuning is worth 3.7 points here against the sklearn default, far more than the 1-2 points O3 found on
the single-window features, and most of it lands on the transitions (25.7/30.6 → 42.6/47.2). The
combined representation needs the shallower, slower-learning trees that O3 picked.

Why 75.4 here and 75.5 in `cycle_combined_summary.csv`: this script fits HGB directly while
`run_cycle_combined.py` wraps it in a `RobustScaler` pipeline. The head-to-head below measured that
difference at 75.46 against 75.44, so the two numbers are the same result rounded either side of
75.45, not a disagreement.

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

### Next (Ojaswi)

- O4 is waiting for sir's answers.
- O5 (amputee labels) is next.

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

1. Walking direction per trial: are alternate walks short → long and long → short?
2. Which recordings hold normal-step walking? Until they are found, the normal-step class is missing.
3. GI and GT definitions: from standing to the first contact, or including the first step(s)?
4. Are the band and insole on both sides, and does channel 1–8 equal S1–S8?
