# M3: FMG-only deep models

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
