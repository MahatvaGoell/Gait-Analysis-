# Study 1 research manuscript - working draft

This dedicated LaTeX project drafts Study 1 from the supplied study plan: recognizing gait initiation, termination, step-length conditions and transitions from one eight-channel thigh FMG band. It does not draft Study 2 (CoP/vGRF waveform estimation).

## Open and compile

Open this folder in the Codex LaTeX editor. The main document is `main.tex`; bibliography entries are in `references.tex`, so BibTeX is not required. The manuscript uses `IEEEtran` conference/A4/10pt with the supplied Word template's main-body dimensions. Venue-specific approval is separate from template matching. The editor's built-in compiler does not require a local TeX installation. With a separate TeX installation, run `pdflatex main.tex` twice.

Compilation was confirmed successful by the built-in editor on 22 October 2026 after the initial compiler setup timed out. Open the project for its live PDF preview. That tool confirms compilation without exporting a standalone PDF file, so this folder does not claim to contain a separately exported PDF. Static checks also passed for citation keys, nested environments, brace counts, source-figure identity and inventory totals.

The four-page revision expands trial-level quality checks, robust scaling, reference-event uncertainty, the weighted objective and controlled robustness comparisons. Normal template dimensions are retained, with no forced page breaks or vertical padding. A shipped-page counter makes compilation fail if the manuscript is not exactly four pages; the revised source passed that check with the built-in compiler. Ragged-bottom text avoids stretching paragraph gaps. A separate visual audit is not implied by this compilation check.

## Scientific status

- Implemented data preparation, missing-data provenance, CoP-informed segmentation, and existing inventory are described in the present/past tense.
- Classification models, training settings, subject-held-out testing and continuous prediction are proposed, not implemented by this writing task.
- The publication-oriented revision removes the hand-chosen score examples entirely. No numerical model-performance results are reported without saved experimental evidence.
- Editorial status notices are kept out of the visible manuscript. Study facts and definitions requiring verification are tracked in `REVIEW_CHECKLIST.md`; removing notices does not establish that an experiment has been run.
- No original graphs, numerical exports, raw datasets, segmentation code or model code were changed. The illustrative graph is copied unchanged into this project.

## Files

- `main.tex`: the manuscript, including model specifications, reference validation and reproducibility criteria. Internal numbered-study labels and hypothetical score tables are excluded; final columns use automatic balancing.
- Figure 2 is a native LaTeX vector workflow diagram separating FMG-only predictor inputs from CoP-derived reference labels, training-only scaling and held-out evaluation. It adds no bitmap or external drawing dependency. Repeated wording was tightened and the exact four-page compilation check passed with both figures retained.
- `references.tex`: initial verified sources; replace the author-website step-length summary with the full publication after bibliographic/full-text verification.
- `images/example_sub08_sir1_trial01_left.png`: user-selected Sub08_H / sir_1 / Trial 01 / left, inserted unchanged as full-width Figure 1. The caption distinguishes display scaling, estimated samples and signal-derived cuts from model predictions or independently validated events.
- `images/example_sub08_interval03_right.png`: earlier unused asset, retained unchanged and excluded from the paper.
- `REVIEW_CHECKLIST.md`: facts and experiments needed before submission.
- `SOURCE_NOTES.md`: provenance and limitations for claims, data counts, figure and references.

The author block contains only Ojaswi Singh and Mahatva Goel, with the user-supplied affiliations and emails. The current title is "A CoP-Informed Framework for FMG-Based Gait Activity Recognition." Verified experimental results, cohort and ethics information, reference validation and venue requirements remain necessary before an empirical submission. The user selected Sub08_H / sir_1 / left Trial 01, now Figure 1. Repeated wording was condensed to accommodate the figure; the built-in compiler passed the exact four-page check. Original graphs are unchanged.
