# M3: FMG-only deep models

## Status under the three-model plan

The primary work is the calibrated, per-cycle HGB comparison for the healthy
participants and the two existing amputee participants. The CNN and TCN runs
below are reproducible benchmarks. The TCN measures event detection separately
from the per-cycle classifiers.

### Healthy HGB reference

With `datasets/healthy_graphs.pkl` available, run
`python -m study1.deep.run_healthy_hgb`. The runner reuses the cycle track's
labels and FMG features and compares current-cycle features, calibration,
two-cycle history, and calibration with history on the same LOSO cohort.
It also evaluates the combined setup with whole trials held out within each
participant. Calibration walks are reserved separately in every setup, and
only measured calibration windows supply each band’s mean and scale.

`results/deep_healthy_hgb_*.csv` contains the evaluation metrics, class recall,
confusion counts and paired LOSO confidence intervals. After scoring, the runner
refits the combined HGB on all eight healthy participants' eligible non-calibration
walks and saves it in `datasets/healthy_hgb.joblib`. That estimator expects the
calibrated plus history feature array from `representations`. Its recorded scores
come from separate out-of-fold models. Cycle boundaries are provided by the
reference annotations, so this measures per-cycle classification.

For the current healthy dataset, the strict reference scores 6,176 windows and
has 74.67% balanced accuracy under LOSO. An audit against
`cycle_combined_summary.csv` found the same class labels for every shared
window. The earlier cycle cohort had 313 extra windows: 266 from limb recordings with
an unmeasured standing baseline, 7 with non-finite scored FMG, and 40 assigned
to calibration after baseline screening in the strict reference. The current
cycle runner applies the same screening and scores the same 6,176 windows.

### Reproducing the scikit-learn version comparison

Run `python -m study1.deep.run_healthy_hgb_version_check --expected-sklearn VERSION`
in each environment. This reruns only calibrated history HGB with the same fixed
settings, data, and LOSO splits. The results record a hash of the ordered feature
matrix, labels and grouping arrays, along with the Python and dependency versions.
For an isolated scikit-learn 1.6.1 run, install it from a
[compatible wheel](https://pypi.org/project/scikit-learn/1.6.1/) with
`python -m pip install --only-binary=:all: --no-deps --target tmp/sklearn_161 scikit-learn==1.6.1`
and set `PYTHONPATH` to that directory only for the 1.6.1 process.
The runner writes version-specific CSVs and leaves the original result files
and saved transfer estimator in place.

The input hashes matched. With NumPy, SciPy and Python held fixed, scikit-learn
1.6.1 scored 75.00% balanced accuracy (SD 7.47) and 1.9.1 scored 74.67% (SD 7.70).
The version change explains 0.33 percentage points on this pipeline. An audit of
the nested cycle script also found that it fits on measured calibration walks
from training participants and includes 24 unmeasured calibration windows in
the calibration statistics. The deep reference fits on non-calibration walks
and computes those statistics from measured windows only.

The cycle track's calibration fix is in `d45a0f6b`. Rechecking the design
matrix confirms that 2,088 of 7,080 rows changed across five bands. All
bands had at least 12 measured calibration windows after the fix, so none
needed the cycle runner's fallback. The previously quoted cycle numbers
predating that fix are superseded by the `scored_only` results. The version
comparison above is an observed change for one pipeline, not a constant
correction to apply to other implementations. To hold the environment fixed
and repeat the check with the corrected cycle layout, add `--cycle-layout`.
The corrected cycle layout reproduced 73.96% on 1.6.1 and 74.50% on 1.9.1,
the opposite direction from the deep layout. The paired bootstrap intervals
for the version effects both include zero. Both feature layouts use the same
windows. After aligning the columns, 10 rows differ by more than 1e-7 in the
standing-duration history features for early GI and its following cycle.

To compare the earlier HGB setting with the baseline learning rate and depth
under this stricter policy, run
`python -m study1.deep.run_healthy_hgb_strict_nested` in the scikit-learn 1.6.1
environment above. It compares only rate 0.1 with unrestricted depth and
rate 0.03 with depth 3, using inner LOSO on the seven training participants
in each outer fold. The 708 measured calibration windows provide band
statistics and are reserved from classifier fitting and scoring. The
`deep_healthy_hgb_strict_nested_*.csv` outputs record each fold's choice and
the paired comparison on the same 6,176 held-out windows.
All eight folds chose rate 0.03 and depth 3. That measured-only result is
75.00% balanced accuracy (SD 7.47) and 75.30% macro F1, with transition recall
of 40.96% for short-to-long and 43.54% for long-to-short. The baseline rate
and depth reached 71.35% balanced accuracy, a paired gain of 3.65 percentage
points (95% bootstrap interval: 2.14 to 4.90). The alarm-guarded CatBoost
experiments use the same scored cohort and calibration policy, with a
separate two-participant inner validation design.

### Healthy transition and activity experiments

Run `python -m study1.deep.tune_healthy_transition_decisions` to compare the
default HGB decision with a common probability multiplier for the two
transition classes. For each held-out participant, two training participants
serve as inner validation, and the multiplier is chosen by balanced accuracy
on those two participants. The final fold model uses all eligible outer
training participants. Both decisions use the same model probabilities and
test windows. The separate `deep_healthy_hgb_transition_decisions_*.csv` files
record the chosen settings, transition precision, per-class recall and
paired confidence intervals. On the same 6,176 windows, the adjusted decision
reached 79.22% balanced accuracy versus 74.67% for the default decision.
Transition precision fell from 44.49% to 29.14%, so this stays a separate
experiment from the transfer reference.

Run `python -m study1.deep.run_healthy_hgb_sequence` to test whether a
causal filter improves that decision. It learns gait-class transition
frequencies from adjacent measured cycles in training walks. For each new
cycle it combines the current FMG prediction with the previous posterior
from the same limb. It resets on recording boundaries and missing cycles.
The filter uses neither future windows nor a fixed number of steps.
Its strength and transition decision weight are selected on inner
validation participants. The `deep_healthy_hgb_sequence_*.csv` files
compare it with both previous decision rules on the same held-out windows.
The filter reached 79.69% balanced accuracy versus 79.22% for the adjusted
pointwise decision. Its paired gain was 0.46 percentage points (95% bootstrap
interval: -1.09 to 2.06). Macro F1 and transition precision both fell, so the
filter remains an experiment and the reference estimator stays unchanged.

Run `python -m study1.deep.run_healthy_hgb_activity` to evaluate additional
FMG descriptors. They measure the difference in activation between the two
halves of the current cycle, when activation changes within the cycle, and how
its shape, amplitude and duration differ from the preceding two eligible
cycles. All follow the existing measured-window and calibration rules.
Two training participants are used for inner validation to choose
separate weights for each transition direction. The guarded comparison only
accepts settings within one macro F1 point of the default and at least 90%
of its transition precision on inner validation. The held-out results go to
`deep_healthy_hgb_activity_*.csv`.
Use `--separate-boundaries` to train one HGB for initiation, termination
and walking, and a second HGB for the four walking classes. The latter uses
the compact statistical, cadence and activity feature set. Class scores
combine the boundary probability with the walking-conditional probability,
and use the same inner tuning and evaluation folds. This variant writes
`deep_healthy_hgb_separate_gait_*.csv`.
The activity model peaked at 77.69% balanced accuracy. The separate
classifiers reached 78.62% and restored initiation recall to 95.83% at
that decision setting. Both fall below the 79.69% causal-filter experiment
on the same cohort.

### Alternative healthy classifiers

Install the optional [CatBoost 1.2.10 wheel](https://pypi.org/project/catboost/1.2.10/)
with `python -m pip install --only-binary=:all: catboost==1.2.10`, then run
`python -m study1.deep.run_healthy_alternative_models`. CatBoost, Extra Trees and
their equal probability average use the same 6,176 windows, calibration,
and LOSO folds as the healthy HGB experiments. Each model has a standard
decision and separate training-selected pointwise and causal decisions.
The paired intervals in `results/deep_healthy_alternative_models_summary.csv`
compare each with the HGB causal result. This experiment uses one fixed seed,
and the reported score spread is across the eight held-out participants.
The highest balanced accuracy was 81.15% for the equal vote with training-tuned
pointwise decisions, versus 79.69% for the HGB causal result. CatBoost alone
reached 81.07% with tuned pointwise decisions. Standard CatBoost had the
strongest macro F1 at 75.87%, with 78.36% balanced accuracy.

Run `python -m study1.deep.tune_healthy_alternative_models` to tune CatBoost
depth and class weighting, the CatBoost share in the Extra Trees vote, and
the transition decision. For each outer fold, two training participants
define the prior tuned false alarm count and the tighter standard CatBoost
count. Candidate settings are screened on those participants. The
held-out report counts all incorrect transition calls and separately counts
calls on non-transition windows. It compares against the reproduced previous
tuned results. The guard is selected on validation participants, so its
success still has to be checked on the held-out participants.
On the 6,176 held-out windows, the guarded CatBoost scored 80.98% balanced
accuracy and reduced false transition calls from 1,116 to 898, with a reduction
for each participant. The guarded vote scored 81.03% and reduced calls from
1,033 to 862 overall, though one participant had six more calls. The stricter
settings cut calls below standard CatBoost's 416 at roughly 77.5% balanced
accuracy. Neither guard improved balanced accuracy over the prior tuned model.

### Full inner model selection

The earlier alternative-model run chose the transition decision inside
each outer fold using two inner validation participants. The reported
81.15% vote was highlighted after comparing the separate outer results.
To evaluate a single selection procedure, run
`python -m study1.deep.run_healthy_nested_selection --seed 0`,
then repeat with seeds 11 and 29. It uses all seven inner participants
in LOSO, selecting the model family, CatBoost setup, voting weight,
causal prior and transition weights before any predictions for the outer
participant are evaluated. It reports both a balanced-accuracy policy
and a policy capped at standard CatBoost's inner false-call counts.
Standard HGB and standard CatBoost are controls. Run
`python -m study1.deep.summarize_healthy_nested_seeds` after all three
jobs complete. The summary averages across seeds per participant and
stores the variation across participants and across seeds separately.
At seed 0, the fully nested accuracy policy reached 81.76% balanced
accuracy and made 1,123 false transition calls. The alarm-guarded policy
reached 78.69% balanced accuracy and 77.02% macro F1, with 396 false calls
versus 416 for standard CatBoost. Two participants had more false calls
under the guard even though the overall count fell. Across seeds 0, 11 and
29, the accuracy policy averaged 81.56% balanced accuracy and 1,136 false
calls per run. The guard averaged 78.59% balanced accuracy, 76.87% macro F1
and 394.7 false calls, compared with standard CatBoost's 78.25%, 75.83%
and 415.7. The paired gain in balanced accuracy for the guard was 0.34
points (participant bootstrap interval: -0.53 to 1.38), and false calls
increased in 8 of 24 participant-and-seed comparisons. These are repeats
on the same eight participants.

### Amputee label handoff and preflight

1. Run `python -m common.amputee_labels` to generate Ojaswi's segmentation
   review in `datasets/amputee_review_template.csv`. Segmentation approvals
   still need confirmed walking directions and limb roles. Preserve the
   generated table and fill a separate copy when the mentor provides them.
2. Run `python -m common.build_dataset --amputee-labels path/to/reviewed.csv`
   with confirmed row-level directions and limb roles. If the mentor confirms
   the first walk and alternation in each recording block, use the original
   template and add `--confirmed-protocol path/to/confirmed.json` instead.
   The JSON is keyed by participant ID. Each participant has an
   `amputated_side` of `L`, `R` or `both`, and a `records` object keyed
   by the original recording names. Each record has a `trial_1_direction`
   of `short_to_long` or `long_to_short` and `alternation_confirmed: true`.
   The builder uses the original trial numbers, including gaps left by
   excluded trials. Participant fields `amputation_level` and `prosthesis_type`
   are recorded when supplied. Keep confirmed label data under `datasets/`.
   The command checks the cuts against the source exports and writes
   `datasets/amputee_graphs.pkl`.
3. Run `python -m study1.deep.run_amputee_hgb --preflight` to check calibration
   coverage, available trials and class support in the training folds.
4. With the calibrated healthy estimator available, run
   `python -m study1.deep.run_healthy_hgb --export-uncalibrated-reference`
   to prepare the history-only healthy estimator for the direct-transfer control.
   Run `python -m study1.deep.run_amputee_hgb` to compare direct healthy transfer,
   healthy transfer with each person's calibration, and personalized HGB on
   the same held-out whole walks.
   Results include each participant's combined score and scores by limb role.
   The personalized estimators are local files under `datasets/`.

The amputee evaluator leaves out a GT window when the recorded rest is at or
before the final boundary. When that boundary was inferred from the other
limb's rhythm, it also leaves out the final walking cycle, which shares the
uncertain boundary. The earlier supported windows stay eligible. The results
count terminal exclusions separately from missing or estimated FMG.

### Four-class amputee case studies

The separate four-class analysis uses the reviewed segmentation and reports
GI, steady walking, transition and GT. It groups short and long as steady
walking and groups both transition directions. Use:

```text
python -m common.amputee_labels
python -m common.build_dataset --amputee-phases datasets/amputee_review_template.csv
python -m study1.deep.run_amputee_four_class
```

No direction or affected side is assigned. A trial standing baseline and
history from the same side supply the features. There is no separate amputee
calibration walk selection. Each physical walk, including both sides when
available, goes into one of five test folds for that participant. The same
windows are scored by a four-class HGB trained on healthy participants and by
the participant's personalized HGB. Left and right scores refer to recording
side. Unmeasured FMG and uncertain terminal windows are excluded, and eligible
GT windows end at the recorded rest point.

`results/deep_amputee_four_class_*.csv` holds metrics, class support,
confusion matrices, exclusion counts and the test walk manifest. The
personalized estimators refitted on all eligible walks are saved under
`datasets/` for later experiments. Held-out metrics come from the fold
models. The recorded segmentation supplies phase boundaries, so these are
per-cycle case studies on these two participants.

Run `python -m study1.deep.run_amputee_four_class_transfer` to compare
direct healthy transfer with unlabelled target calibration. Four physical
walks are chosen from each fold's training walks for calibration; the two
transfer methods score the same held-out walks. A paired whole-walk
bootstrap describes the change within each participant and recording side.
These four-class figures answer a different question from the provisional
six-class transfer results in the letter. Calibration raised balanced
accuracy by 17.13 points on the right recording side of Sub01_A, with a
paired walk interval of 8.79 to 25.67 points. The other three side intervals
include zero. Run
`python -m study1.deep.tune_amputee_four_class` to compare personalized HGB
with CatBoost and inner-selected transition weights using only training
walks for selection. On the same held-out walks, optimizing balanced
accuracy lifted Sub01_A to 76.71% and Sub02_A to 80.71%, with substantially
more false transition calls. The alarm-guarded results were 72.92% with
eight false calls for Sub01_A, and 76.55% with eight for Sub02_A. The
original HGB had eight and six false calls, respectively. Neither policy
establishes reliable transition detection. Both scripts write their own
result CSVs, including the scores by recording side.

### Completed CNN input comparison

The healthy CNN input comparison is complete:
`python -m study1.deep.run_representations` compares raw FMG, separate thigh
compartment streams and time-frequency inputs on the same held-out participants.
Its outputs are `results/deep_representations_*.csv`. Neither new representation
improved balanced accuracy over the matched raw CNN. The current priority is
amputee label review and dataset preparation for the HGB models.

## Reproducing the earlier deep benchmarks

From the repository root, install `requirements.txt` (PyTorch is required). The
reference runs used Python 3.12, PyTorch 2.15.0 CPU, NumPy 2.3.5, and scikit-learn 1.9.1.

```text
python -m common.build_dataset
python -m unittest study1.deep.test_deep study1.realtime.test_run_realtime
python -m study1.deep.run_deep --track cycle
python -m study1.deep.run_deep --track tcn
python -m study1.deep.run_deep --track combine
```

## Design and comparisons

- **Cycle CNN:** three 1D convolutions, four-bin temporal pooling, dropout and a
  six-class head. The input is the same shared cycle/event segmentation,
  baseline subtraction and 100-point resampling as the cycle track. Calibration
  walks and cycles with non-finite or imputed inputs are excluded, including
  affected pre-rise baselines. Both LOSO and whole-trial within-subject folds are
  evaluated. A matched-cohort rerun of the SVM uses the project's published
  feature configuration (128 + duration under LOSO; 128 within subject). The
  original published SVM table has a different cohort and is not the head-to-head
  comparison. The CNN itself does not receive duration.
- **Endpoint causal TCN:** six two-tap dilated convolution layers (lags 32, 16,
  8, 4, 2, 1) and a seven-class head. Each input includes only FMG at and before
  the scoring timestamp. Short histories are left-padded to the architecture's
  receptive field; the unused future is never supplied. The 200, 300 and 400 ms
  full-band LOSO runs and the secondary 400 ms within-subject run use the same
  eligible measured endpoints and scoring cadence as M2. The TCN trains every
  240 ms on the training folds and scores every 20 ms; baseline training strides
  differ.
- **Training:** per-channel mean and SD use training windows only. Weighted
  cross-entropy uses inverse square-root frequencies from the training fold.
  AdamW (learning rate 0.002), batch size 512 and fixed epochs (15 CNN, 8 TCN)
  are used for seeds 11, 29 and 47. Neither the held-out participant nor
  held-out trials are used for model selection. Calibration walks are not
  fitted or scored.

## Reading the outputs

`deep_summary.csv` includes CNN, matched SVM and TCN. The per-track files contain
seed metrics, subject metrics and confusion matrices. Balanced accuracy and macro-F1
average over subjects and seeds; the main SD is across subject means over seeds.
`*_seed_sd` instead describes variation of overall scores between runs. Recalls
are pooled across out-of-fold predictions and seeds. SVM has a single deterministic
run. TCN event metrics are means across seeds of the corresponding detection
rates, detected-only medians and net excess switches. Transition precision is
the fraction of transition-predicted windows with the correct direction and
label, not event-level precision.

TCN results are offline replay on provisional walking-direction labels. The
scored region is selected using reference annotations, and recognition delay
does not include hardware or computation latency. Per-cycle event inputs assume
reference boundaries and are not compared directly with the real-time task.

## First benchmark

On 6,216 matched cycles, CNN versus SVM balanced accuracy was 53.31% versus
57.03% under LOSO and 39.61% versus 79.06% within subject. Short-to-long and
long-to-short LOSO recall were 6.32% and 2.46% for the CNN versus 20.16% and
21.03% for the SVM. These compare complete model recipes; the LOSO SVM
uses duration while the CNN does not.

On the 483,009 shared real-time endpoints, TCN LOSO balanced accuracy was
24.71%, 27.72% and 28.09% at 200, 300 and 400 ms. At 400 ms, M2's full-band
LDA scored 32.24% and compact HGB scored 36.29%. The TCN did not detect any
transition events at any length or seed. Its 400 ms within-subject score
was 17.86%, compared with 43.74% for M2 LDA. These results support keeping
the current baselines, not a conclusion that deep models cannot improve.
Further training choices should be compared on inner training folds,
with transition precision and delay reported together with detection.

## Training-only transition investigation

`python -m study1.deep.tune_transitions --track cycle` and the same command
with `--track tcn` tune LOSO models. Add `--protocol within-subject` for the
secondary whole-trial protocol. These runs write new `deep_tuned_*` files;
the original M3 benchmark is preserved.

For the secondary TCN run, `python -m study1.deep.run_within_parallel` evaluates
independent participants in four worker processes, with the fixed batch size
512 and one compute thread per worker. It caches held-out predictions under
the ignored `datasets/deep_tuning_cache/` directory, checks their label and
experiment signatures, and reassembles all 40 folds before summarizing. The
per-participant CSVs are intermediate records, not whole-cohort results.
Run `python -m study1.deep.verify_tuning` after all four protocols finish to
verify splits, inner selections, cohort support and seed aggregates and to
write the consolidated summary and baseline comparison. The diagnosis script
`python -m study1.deep.diagnose_transitions` separately records original
transition confusion and effective optimizer-update counts.
`python -m study1.deep.compare_cycle_svm` adds a fixed-setting matched LOSO
SVM without duration, so the CNN comparison is not limited to the stronger
SVM recipe that receives duration. Run it before the final verification.

Within each outer LOSO fold, the first alphabetically eligible training
participant is held out for inner validation using `common.evaluate.loso_splits`.
Within-subject models use the first trial-grouped inner fold from the shared
splitter with all outer-training classes represented on both sides. This
eligibility check uses only outer-training labels, not scores. This is a single
inner holdout, not full inner LOSO. Scaling, class
frequencies, model choice and stopping use only the corresponding training
and validation examples, never outer test labels.

Three predeclared recipes compare the original architecture with full inverse
class-frequency loss, a wider residual network with full inverse-frequency
loss, and the residual network with square-root weighting. Learning rates are
0.002, 0.001 and 0.002 respectively. Validation macro-F1 selects the recipe and
epoch (up to 35, with patience 8 after at least 12 explored epochs). Batch size
is 128 for primary LOSO and cycle runs, versus 512 in the first benchmark.
The secondary TCN trial-held-out sweep uses `--batch-size 512 --threads 1`
to keep the CPU experiment budget practical; its first partial batch-128
attempt was stopped before final results were aggregated. The chosen recipe is retrained from
scratch on the entire eligible outer training fold for the chosen epoch count,
separately for seeds 11, 29 and 47.

The cycle cohort remains 6,216 measured cycles, without duration as a CNN input.
The 400 ms full-band TCN retains the 483,009 shared measured M2 endpoints,
240 ms training subsampling, past-only windows, and no calibration walks.
No order filter or forced 5-1-5 decoding is used. The residual TCN propagates
the more recent half of each dilated convolution through a skip connection;
its classification output still uses only past FMG.

CSV histories record validation scores and training loss per epoch. Candidate
tables and selected-fold records expose sample counts, validation/test
participant identities and index hashes. New subject, seed and confusion
tables are written only after every outer test example has a prediction.
Because earlier experiments have already been inspected on this collection,
the new comparison remains exploratory; independent-data confirmation is
needed before claiming final model superiority.

### Verified follow-up findings

All four protocols completed with three seeds and the same baseline cohorts.
Balanced accuracy (mean over subjects and seeds) changed as follows:

| Track / protocol | Original | Inner-validation tuned | Matched baseline |
|---|---:|---:|---:|
| Cycle CNN / LOSO | 53.31% | 56.09% | SVM with duration 57.03% |
| Cycle CNN / within subject | 39.61% | 70.41% | SVM 79.06% |
| 400 ms TCN / LOSO | 28.09% | 30.46% | LDA 32.24%; compact HGB 36.29% |
| 400 ms TCN / within subject | 17.86% | 48.92% | LDA 43.74% |

The duration-free LOSO SVM scored 55.62% BA and 51.78% macro-F1, versus
56.09% and 48.09% for the tuned CNN. The CNN therefore does not establish an
overall win despite slightly higher BA on that comparison. LOSO transition
recall improved from 6.32%/2.46% to 38.08%/28.29% for short-to-long/long-to-short.
Other class errors increased, and aggregate macro-F1 fell from 49.77% to 48.09%.

The original 400 ms TCN never predicted either transition class. The tuned
model detected 30.90% of reference transitions under LOSO, with mean
detected-only median delay 283.33 ms, but directional transition-window
precision was only 5.35%. Its median excess switches averaged 51.67 across
seeds. The secondary TCN reached 22.42% transition detection and 15.22%
window precision, with mean detected-only median delay 528.33 ms. These
results do not demonstrate a reliable live transition detector.

The training audit found only 15–30 optimizer updates for the original
within-subject CNN and 48–88 for the original within-subject TCN. Sparse
updates, rare transition classes and the narrow original TCN bottleneck
motivated the candidate grid. Because architecture, loss and training
budgets changed together, the results do not isolate a single causal
explanation. No test-label-based changes were made after the grid ran.

`deep_tuned_comparison.csv` contains the original, tuned and baseline
comparisons; `deep_tuned_summary.csv` contains the four tuned results.
Per-seed, per-subject and confusion records accompany inner-validation
histories, choices and index-hash audits. Direction labels remain provisional.
