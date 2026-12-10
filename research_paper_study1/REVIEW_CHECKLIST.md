# Mentor review before submission

## Study information

- [ ] Confirm author names/order, affiliations, corresponding author and contributors.
- [ ] Provide participant demographics, inclusion/exclusion criteria and amputation characteristics.
- [ ] Provide ethics approval, consent and institutional permission for data use/publication; do not reuse another paper's approval.
- [ ] Confirm sensor hardware, channel placement, calibration and original acquisition rates.
- [ ] Confirm full acquisition protocol, walking instructions, block/trial identities and rest conditions.

## Labels and data eligibility

- [ ] Confirm seven activity classes versus ipsilateral/contralateral protocol variants.
- [ ] Locate actual normal-walking recordings; otherwise report a six-activity pilot.
- [ ] Confirm transition direction from protocol or independent evidence, not a CoP excursion threshold alone.
- [ ] Agree GI extent and whether it includes the first complete cycle; avoid duplicate labels for that cycle.
- [ ] Agree GT onset and endpoint separately from the whole post-walking graph tail.
- [ ] Confirm same-limb cycle/stride terminology and distinction from an alternating footstep.
- [ ] Review signal-derived labels and determine independent-reference validation coverage.
- [ ] Freeze one model-label version separately from existing graph labels.
- [ ] Publish measured/estimated/uncertain exclusions and final participant/trial/class counts.

## Model experiments - not run in this task

- [ ] Construct full valley-to-next-valley cycle inputs and chronological past-only windows.
- [ ] Verify no participant/physical-trial/session leakage, including both limbs and overlapping windows.
- [ ] Fit scaling, completion, class weights and model selection inside training folds only.
- [ ] Run feature baselines and selected neural models with saved seeds/configurations.
- [ ] Evaluate unseen participants/trials, rare classes, background, event timing and runtime.
- [ ] Save per-subject predictions, confusion matrices, error examples and data coverage.
- [ ] Predeclare event-matching tolerance and optional stabilization/rejection settings.
- [ ] Keep amputee adaptation data separate from final testing; frame two-participant results as exploratory.

## Writing and references

- [ ] Verify the full 2022 `Gait Step Length Classification Using Force Myography` publication (IEEE document 9726014) and replace the provisional author-website citation. Publisher access was blocked during drafting; no full-paper details were inferred.
- [ ] Complete a focused related-work review before any novelty or superiority claim.
- [ ] Confirm all bibliographic author spellings and final venue style.
- [ ] Add measured classifier results only from saved predictions and evaluation records. The visible status-only table has been removed; results must not be assumed or invented.
- [ ] Rewrite abstract and conclusion to match the completed experiments.
- [ ] Confirm funding, conflicts, data/code availability and publication permissions.

## Metric clarification and template alignment

- [ ] Ask whether the guide's RMSE/CC request concerns numerical timing/duration endpoints in Study 1 or continuous waveform regression in Study 2. Never compute RMSE/CC from arbitrary class IDs.
- [ ] For numerical comparisons, approve the quantity, units, per-class analysis and matching tolerance; account for missed/unmatched events separately. The manuscript defines metrics but reports no unmeasured scores.
- [x] Select an illustrative graph: user chose Sub08_H / sir_1 / Trial 01 / left, inserted as Figure 1. The earlier right-limb image remains unused. Final venue-resolution and rendered-layout checks remain separate from selection.
- [ ] Confirm affiliations and other author information. Visible editorial prompts were removed; missing facts were not filled with invented details.
- [ ] Check IEEE A4 formatting against the retained template. Main-body geometry comes from strict OOXML; pixel-identical Word rendering could not be checked because bundled LibreOffice is unavailable.
- [ ] The paper uses neutral framework/design language with no visible Pending/Working Draft/Not Evaluated notices. This wording change is not evidence that training or experiments have occurred.
