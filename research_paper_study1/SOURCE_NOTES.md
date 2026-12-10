# Source and claim provenance

Draft date: 22 October 2026. Existing waveforms and segmentation were not regenerated.

## User-provided sources

1. `C:/Users/MAHATVA GOEL/Downloads/Planning two studies from the FMG data collected (1).pdf` (both pages read and rendered). Page 1 explicitly defines Study 1's seven activities and separates Study 2. Page 2 describes the participant groups, overground collection, bilateral channel layout and trial-block file structure. Approximate protocol counts are not treated as final model-eligible counts.
2. `C:/Users/MAHATVA GOEL/Downloads/Identification_of_Gait_Phases_from_Wireless_Surface_Electromyography_features_with_a_Hybrid_CNN-LSTM_Architecture.pdf` (four pages read and rendered in the preceding review). Supports the sEMG comparison and its bibliography entry. Its results, ethics approval, participants and acquisition setup are not our study facts.
3. `C:/Users/MAHATVA GOEL/Downloads/Model_Development_Plan_v3.pdf` and the agreed three-page model proposal in `output/pdf/`: sources for the proposed cycle/continuous tracks, not evidence that models were trained.

## Project evidence

- Root `README.md`, `refine_sub08_h_valleys.py`, subject-specific README files and each `tempgraphs/<subject>/cop_verification.json`: implemented conventions, uncertainty and inventory.
- Verification totals: healthy 672 graphs / 627 cut / 45 unresolved / 112 cut with review / 6,897 saved stances. All sets: 756 / 708 / 48 / 165 / 7,788. These are pipeline counts, not accuracy or independent training-example counts.
- `complete_reconstruction.py` and `missing_value_refinement.py`: reconstruction versus conservative interpolation; estimates retain flags. Some existing completion is noncausal.
- Figure source: `tempgraphs/Sub08_H/sir_1/trial_03_r_complete.png`, copied byte-for-byte to `images/example_sub08_interval03_right.png`. Display normalization is not physical measurement calibration. This recording is not the one example with reviewer-marked reference cuts.

## External sources read

- https://www.mdpi.com/1424-8220/18/4/1279 - full primary FMG gait-phase article read. Used for the existence of FMG/LDA gait-phase detection, not a numerical performance comparison.
- https://www.sciencedirect.com/science/article/abs/pii/S0263224119303069 - primary abstract/introduction and section snippets read; full paywalled article not retrieved. Metadata reports Measurement 140, 497-503 (2019), DOI 10.1016/j.measurement.2019.04.009. Supports prior thigh-FMG locomotion analysis only.
- https://www.rishabh-bajpai.com/research/past-projects - author-maintained summary read. It describes prior thigh-FMG short/long classification. IEEE document 9726014 was located but blocked/unreachable; the article's detailed methods and bibliographic record remain to verify. The manuscript cites the read summary, not an unread full paper.
- The three scikit-learn grouped-validation, leakage and nested-selection documentation pages in `references.tex` were read in the preceding proposal task (21 October 2026); these support evaluation principles, not the proposed network's effectiveness.

The reference search was focused, not exhaustive. No claim of being first, superior, clinically validated or ready for deployment is made.

## Hypothetical-example revision

At the user's request, project-specific cohort and processing totals are omitted from main.tex. The classification and duration-metric tables contain hand-chosen illustrative values, explicitly identified in the abstract, section text and captions as hypothetical rather than measured or simulated findings. They do not establish achievable future performance or model rankings. Original data and processing outputs remain unchanged. The manuscript uses flushend for automatic final-column balancing; successful compilation alone does not establish a visual whitespace audit.

## Publication-oriented revision (supersedes the hypothetical-example revision)

The internal numbered-study labels and all hypothetical score tables are removed from the current manuscript. The title and author-block line breaks are tightened; validation, reference-error analysis and experiment-record provenance replace mock results. The four-page shipped-page check passes with the built-in compiler. No separate PDF was exported or new editor tab opened. Complete rendered-page visual inspection is not established by that compiler check. The user was shown existing left-leg Trials 01, 03 and 07 of Sub08_H / sir_1 and asked to select the illustration. All Trials 01–21 are available. These cuts are signal-derived candidates, not independently reviewed ground truth or model predictions; originals remain unchanged. Figure insertion and its final placement await the user's choice.

## Selected figure insertion

The user selected Trial 01. Source `tempgraphs/Sub08_H/sir_1/trial_01_l_complete.png` is copied unchanged to `research_paper_study1/images/example_sub08_sir1_trial01_left.png` and included as full-width Figure 1 with a caption and in-text reference. Both images have SHA256 `D7581D82227C573C5C22CDE3DE0DB1C1A1B1CF2B6E34BBEDE7B820C2E1E52E72`. No signal values, boundaries or original graph files were altered. The caption preserves source/estimated distinctions and does not claim validated events or model predictions. Repeated text was condensed to retain exactly four compiled pages at the existing template dimensions. The built-in compilation succeeded; no separate PDF was exported and no other editor tab opened. This supersedes the pending-selection note above.

## Workflow diagram

At the user's suggestion, Figure 2 adds a native LaTeX picture/vector schematic of the existing methodological specification: alignment and quality control, participant grouping, FMG-only representations, CoP reference labels, training-only scaling/classifiers, and held-out comparison. The dashed supervision link is explicitly training-label-only; CoP/vGRF are not classifier inputs. The diagram describes the framework, not evidence that models were trained. Figure 1 and the source graphs are unchanged. Repeated prose was condensed rather than changing template dimensions or shrinking body text. The built-in compiler passed the four-page guard; no standalone PDF was exported. Complete rendered-page visual inspection is not claimed.

## Revision following the mentor/template message

- Retained template: `C:/Users/MAHATVA GOEL/Downloads/conference-template-a4.docx`, SHA256 `57e2125b0a04860e103fd634c2b5fd19a7ea571fa59ac577bd97afc73ad99482`. Its strict OOXML establishes A4, a two-column article body, Times typography and IEEE hierarchy. Main-body measurements are translated into the current main.tex. This is not a pixel-identical Word reproduction; the bundled Word renderer lacks LibreOffice and cannot render the strict package.
- Visible draft banners, editorial prompts, unknown-affiliation placeholder and status-only model table are removed. The paper uses neutral framework language; it does not assert completed model training, manufacture performance values or fill ethics information from assumptions. Outstanding scientific facts remain in REVIEW_CHECKLIST.md.
- The existing example graph is no longer included. Its image file is preserved until the user chooses figures.
- Primary metric example read: B. L. Scheltinga, H. Usta, J. Reenalda and J. H. Buurke, *Estimating Vertical Ground Reaction Force during Running with 3 Inertial Measurement Units*, JBEB 9, 31-38 (2022), DOI 10.11159/jbeb.2022.006, https://jbeb.avestia.com/2022/006.html. It compares force waveforms using RMSE and Pearson correlation; its participants and numerical results are not ours. The revised manuscript defines RMSE/CC only for paired numerical endpoints, using matched section duration as a conditional Study 1 example, and not for numeric encodings of class labels. The guide's intended endpoint still requires clarification.
