# Results log — `EMG NinaPro`, `T2`

**Track:** `emg_ninapro` · **Split unit:** subject for new-subject evaluation, repetition within subject for within-subject evaluation · **Primary metric:** macro-F1 · **Evaluation modes:** new-subject and within-subject

## Hold-out protocol

The historical baseline included S23–S27 in training and cross-validation before their hold-out designation on 2026-10-21. The replacement run on 2026-10-22 used the same pipeline on **S1–S22** with new folds. Under the corrected protocol, **S23–S27 are reserved for final new-subject inference**. Their earlier exposure remains part of the record. [Historical baseline metadata](Baseline/baseline_20261010_REDACTED_NOHELDOUT/README.md) · [Replacement baseline](Baseline/baseline_20261022_holdout_separated/README.md)

Development used Ninapro DB1 exercise E1, 12 gestures (g01–g12), rest excluded, and 60,182 windows per mode. New-subject evaluation held out subjects in five folds. Within-subject evaluation held out repetitions in five folds per subject (110 folds). Each development subject contributed one out-of-fold score to the subject mean.

### Final CSV provenance and submission history

- **4 December 2026.** The team registered the expected score and identified `a6adbbf` as the frozen revision of pipeline #31. The team later dated the original `predictions.csv` to that day's final run on S23–S27, after training on S1–S22. [Registration](https://github.com/pietroveneri/SP_CM2013_Capstone-T2-EMG-Ninapro/commit/86768190d88ae6926b03f1c41528f733cf93f82f) · [Team's account of the export](https://github.com/pietroveneri/SP_CM2013_Capstone-T2-EMG-Ninapro/commit/56b278f46f875b4e3a10ebf1f9bb5f2814e2e3fb)
- **5 December 2026.** The team committed the scores from the original CSV's 15,015 predictions and added `*.csv` to `.gitignore`. The original file stayed outside Git. [Results commit](https://github.com/pietroveneri/SP_CM2013_Capstone-T2-EMG-Ninapro/commit/e415063b03be5255775acf41e7f52a814c985054)
- **5 December 2026.** The team recorded its plan to submit that same CSV as a separate file alongside the report. The repository contains no upload receipt or checksum for a submitted copy. Whether the upload took place remains unverified. [Submission note](https://github.com/pietroveneri/SP_CM2013_Capstone-T2-EMG-Ninapro/commit/56b278f46f875b4e3a10ebf1f9bb5f2814e2e3fb)

## Iteration log

**Reading the scores.** NS = new-subject · **No calibration**, except where marked **Whole session**. WS = within-subject with held-out repetitions. Each score is mean macro-F1 ± sample standard deviation (SD) across 22 equally weighted development subjects. Parentheses give the subject range where the original log reports it. “Yes” means a higher mean than the named reference in that mode. The numbers in parentheses refer to the [original iteration log](RESULTS.md).

RF = random forest, LDA = linear discriminant analysis, SVM = support vector machine (radial basis function kernel), k-NN = k-nearest neighbours, MLP = multilayer perceptron. A model suffix gives the feature count (e.g. RF-50). MAV = mean absolute value, RMS = root mean square, WL = waveform length, VAR = variance.

In 2a–2b-2c the signal normalization used each subject's entire unlabelled recording, including future windows. That defines the historical NS **Whole session** setting. In WS the same fit included test repetitions, so those WS estimates have leakage. 
The historical results have been retained for traceability. Within-subject scores used normalization statistics from held-out repetitions and are excluded from valid performance comparisons. 
Revision 2 reports the two documented WS corrections.

| # | Date | What changed & why (one line) | Primary metric **with spread** | Better than previous? | If not — why it was kept | Commit |
|---|---|---|---|---|---|---|
| 1a (#1) | 2026-10-08 | Establish the supplied RF-50 baseline on all 27 subjects, verified on 2026-10-10. | Historical only. No valid development score. | NS N/A (historical baseline)<br>WS N/A (historical baseline) | not kept for development. The 27-subject run is retained for provenance. | `379f1e6` |
| 1b (#2) · Revision 1 | 2026-10-22 | Rerun the unchanged RF-50 baseline on S1–S22 after the hold-out designation. | NS 0.177 ± 0.055 (0.064–0.276)<br>WS 0.794 ± 0.048 (0.706–0.880) | NS N/A (new cohort and folds)<br>WS N/A (new cohort and folds) | kept as the development reference for both modes under the corrected split. | `8ed9ab8` |
| 2a (#3) | 2026-10-24 | Test per-subject z-score without filtering on RF-50 (1b). | NS · Whole session 0.242 ± 0.063 (0.058–0.368)<br>WS · leakage 0.773 ± 0.053 (0.675–0.875) | NS N/A (Whole session vs No calibration)<br>WS N/A (test repetitions in fit) | not kept for the No calibration pipeline. The z-score fit was revisited in 2R. | `ce1db46` |
| 2b (#4) | 2026-10-24 | Test per-subject peak scaling (guard 0.05) on RF-50 (1b), without centering or filtering. | NS · Whole session 0.195 ± 0.056 (0.068–0.316)<br>WS · leakage 0.795 ± 0.051 (0.697–0.879) | NS N/A (Whole session vs No calibration)<br>WS N/A (test repetitions in fit) | not kept for the No calibration pipeline. The fit required the test recording. | `ce1db46` |
| 2c (#5) | 2026-10-24 | Test median (3) and Savitzky–Golay (5, order 2) smoothing with z-score on RF-50 (1b). | NS · Whole session 0.244 ± 0.064 (0.065–0.388)<br>WS · leakage 0.763 ± 0.054 (0.663–0.866) | NS N/A (Whole session vs No calibration)<br>WS N/A (test repetitions in fit) | not kept with whole-session z-score. The filters alone were later tested in 9a and 10a. | `ce1db46` |
| 2R · Revision 2 | 2026-10-28 | Revisit the WS fits in 2a and 2c using training repetitions only. | WS z-score 0.771 ± 0.052 (0.678–0.865)<br>WS smoothing + z-score 0.761 ± 0.053 (0.664–0.862) | NS N/A (WS correction)<br>WS N/A (earlier fits leaked test repetitions) | kept the fold-fitted WS estimates for these two recipes. The historical NS scores retain their Whole session setting. | `40be07b` |
| 3a (#6) | 2026-10-25 | Remove RMS from each baseline channel to test its contribution. | NS 0.178 ± 0.054 (0.079–0.271)<br>WS 0.788 ± 0.051 (0.692–0.877) | vs RF-50 (1b)<br>NS yes (+0.001654), WS no (−0.006736) | not kept as a standalone pipeline. The RMS ablation informed the feature-set comparison. | `9d3dcd9` |
| 3b (#7) | 2026-10-25 | Remove the frequency centroid (rFFT mean frequency) from each baseline channel. | NS 0.178 ± 0.052 (0.065–0.261)<br>WS 0.797 ± 0.048 (0.703–0.881) | vs RF-50 (1b)<br>NS yes (+0.000990), WS yes (+0.002661) | not kept as a standalone pipeline. The small gains informed which descriptor sets to examine. | `9d3dcd9` |
| 4a (#8) | 2026-10-31 | Remove RMS from the expanded 70-feature input to test RF-60. | NS 0.1776 ± 0.0533<br>WS unevaluated | vs RF-70 (full set)<br>NS yes (+0.0021, 16/22 improved)<br>WS N/A (unevaluated) | kept provisionally. RF-60 had the highest NS mean of these four sets and supplied the matched input for MLP-60. | `b23e079` |
| 4b (#9) | 2026-10-31 | Test RF-40 with the time-domain set (MAV, WL, VAR and relative MAV). | NS 0.1722 ± 0.0522<br>WS unevaluated | vs RF-70 (full set)<br>NS no (−0.0033, 6/22 improved)<br>WS N/A (unevaluated) | not kept as the MLP reference input. The NS mean fell below RF-60. The 40-feature set reappears in 5b and 8a. | `b23e079` |
| 4c (#10) | 2026-10-31 | Test RF-20 with the amplitude set (MAV and relative MAV). | NS 0.1696 ± 0.0482<br>WS unevaluated | vs RF-70 (full set)<br>NS no (−0.0059, 9/22 improved)<br>WS N/A (unevaluated) | not kept as the MLP reference input. The amplitude set had the lowest NS mean and was tested again in 5c and 8b. | `b23e079` |
| 5a (#11) | 2026-11-01 | Test RF-70 with all expanded descriptors in the planned grid. | NS 0.176 ± 0.051 (0.075–0.273)<br>WS 0.809 ± 0.047 (0.727–0.888) | vs RF-50 (1b)<br>NS no, WS yes | not kept. RF-40 scored higher in WS (0.812 vs 0.809), and RF-70 fell below RF-50 in NS. | `fa65e4f` |
| 5b (#12) | 2026-11-01 | Test RF-40 with time-domain descriptors in the planned grid. | NS 0.172 ± 0.052 (0.071–0.270)<br>WS 0.812 ± 0.046 (0.727–0.885) | vs RF-50 (1b)<br>NS no, WS yes | kept for the ensemble. RF-40 had the highest WS mean in the grid (0.812). | `fa65e4f` |
| 5c (#13) | 2026-11-01 | Test RF-20 with amplitude descriptors in the planned grid. | NS 0.170 ± 0.048 (0.075–0.241)<br>WS 0.807 ± 0.044 (0.728–0.878) | vs RF-50 (1b)<br>NS no, WS yes | not kept. RF-40 scored higher in both modes. | `fa65e4f` |
| 5d (#14) | 2026-11-01 | Test LDA-50 with the baseline descriptors in the planned grid. | NS 0.190 ± 0.053 (0.109–0.274)<br>WS 0.716 ± 0.047 (0.595–0.783) | vs RF-50 (1b)<br>NS yes, WS no | kept for the ensemble. LDA-50 had the highest NS mean in the grid (0.190). | `fa65e4f` |
| 5e (#15) | 2026-11-01 | Test LDA-70 with all expanded descriptors in the planned grid. | NS 0.180 ± 0.063 (0.075–0.315)<br>WS 0.742 ± 0.051 (0.607–0.806) | vs RF-50 (1b)<br>NS yes, WS no | not kept. Its NS mean (0.180) fell below LDA-50, and its WS mean fell below RF-50. | `fa65e4f` |
| 5f (#16) | 2026-11-01 | Test LDA-40 with time-domain descriptors in the planned grid. | NS 0.179 ± 0.065 (0.071–0.315)<br>WS 0.739 ± 0.051 (0.593–0.802) | vs RF-50 (1b)<br>NS yes, WS no | not kept. Its NS mean (0.179) fell below LDA-50, and its WS mean fell below RF-50. | `fa65e4f` |
| 5g (#17) | 2026-11-01 | Test LDA-20 with amplitude descriptors in the planned grid. | NS 0.169 ± 0.066 (0.060–0.278)<br>WS 0.720 ± 0.052 (0.573–0.780) | vs RF-50 (1b)<br>NS no, WS no | not kept. Both means fell below RF-50. | `fa65e4f` |
| 5h (#18) | 2026-11-01 | Test SVM-50 with the baseline descriptors in the planned grid. | NS 0.181 ± 0.060 (0.060–0.285)<br>WS 0.757 ± 0.053 (0.639–0.836) | vs RF-50 (1b)<br>NS yes, WS no | not kept. Its NS mean (0.181) fell below LDA-50, and its WS mean fell below RF-50. | `fa65e4f` |
| 5i (#19) | 2026-11-01 | Test SVM-70 with all expanded descriptors in the planned grid. | NS 0.179 ± 0.061 (0.067–0.306)<br>WS 0.777 ± 0.050 (0.670–0.851) | vs RF-50 (1b)<br>NS yes, WS no | not kept. Its NS mean (0.179) fell below LDA-50, and its WS mean fell below RF-50. | `fa65e4f` |
| 5j (#20) | 2026-11-01 | Test SVM-40 with time-domain descriptors in the planned grid. | NS 0.175 ± 0.060 (0.069–0.309)<br>WS 0.792 ± 0.047 (0.696–0.872) | vs RF-50 (1b)<br>NS no, WS no | not kept. Both means fell below RF-50. | `fa65e4f` |
| 5k (#21) | 2026-11-01 | Test SVM-20 with amplitude descriptors in the planned grid. | NS 0.162 ± 0.058 (0.067–0.294)<br>WS 0.798 ± 0.046 (0.704–0.875) | vs RF-50 (1b)<br>NS no, WS yes | not kept. The WS gain over RF-50 left it below RF-40 (0.798 vs 0.812), and its NS mean fell to 0.162. | `fa65e4f` |
| 5l (#22) | 2026-11-01 | Test 5-NN with the 50 baseline features in the planned grid. | NS 0.150 ± 0.039 (0.077–0.219)<br>WS 0.675 ± 0.062 (0.543–0.754) | vs RF-50 (1b)<br>NS no, WS no | not kept. Both means fell below RF-50. | `fa65e4f` |
| 5m (#23) | 2026-11-01 | Test 5-NN with all 70 expanded features in the planned grid. | NS 0.148 ± 0.036 (0.082–0.208)<br>WS 0.688 ± 0.055 (0.561–0.780) | vs RF-50 (1b)<br>NS no, WS no | not kept. Both means fell below RF-50. | `fa65e4f` |
| 5n (#24) | 2026-11-01 | Test 5-NN with the 40 time-domain features in the planned grid. | NS 0.149 ± 0.043 (0.071–0.224)<br>WS 0.763 ± 0.050 (0.673–0.859) | vs RF-50 (1b)<br>NS no, WS no | not kept. Both means fell below RF-50. | `fa65e4f` |
| 5o (#25) | 2026-11-01 | Test 5-NN with the 20 amplitude features in the planned grid. | NS 0.142 ± 0.043 (0.077–0.216)<br>WS 0.775 ± 0.051 (0.686–0.867) | vs RF-50 (1b)<br>NS no, WS no | not kept. Both means fell below RF-50, with the lowest NS mean in the grid (0.142). | `fa65e4f` |
| 6a (#26) | 2026-11-08 | Combine RF-40 (5b) and LDA-50 (5d) with fixed 50/50 probability weights. | NS 0.191 ± 0.058 (0.064–0.289)<br>WS 0.764 ± 0.040 (0.658–0.819) | NS yes (+0.001 vs LDA-50, 5d)<br>WS no (−0.048 vs RF-40, 5b) | kept as the unfiltered ensemble reference for 10a, with both weights fixed. | `f5b35a3` |
| 7a (#27) | 2026-11-08 | Test MLP-60 on the same input as RF-60 (4a). | NS 0.1842 ± 0.0683 (0.0579–0.3386)<br>WS 0.7185 ± 0.0521 (0.6025–0.8019) | vs RF-60 (4a)<br>NS yes (+0.0066)<br>WS N/A (no matched RF-60 result) | kept as the MLP reference for the 40- and 20-feature inputs. | `32f03fd` |
| 8a (#28) | 2026-11-08 | Test whether 40 time-domain features suffice for the MLP. | NS 0.1818 ± 0.0669 (0.0628–0.3427)<br>WS 0.7303 ± 0.0530 (0.6040–0.8132) | vs MLP-60 (7a)<br>NS no (−0.0024), WS yes (+0.0117) | not kept for the final pipeline. MLP-40 led the three MLP inputs in WS but scored below MLP-60 in NS. | `32f03fd` |
| 8b (#29) | 2026-11-08 | Test the smaller 20-feature amplitude input for the MLP. | NS 0.1825 ± 0.0727 (0.0477–0.3772)<br>WS 0.7136 ± 0.0522 (0.5930–0.8059) | vs MLP-60 (7a)<br>NS no (−0.0018), WS no (−0.0049) | not kept. Both means fell below MLP-60. The team closed the MLP branch after comparing all three inputs. | `32f03fd` |
| 8R · Revision 3 | 2026-11-19 | Audit the folds used in 7a, 8a and 8b and make the MLP runner read both modes from the archived assignments. | Full-run change in macro-F1 unmeasured. Published scores use the original MLP folds. | NS N/A (all five folds matched)<br>WS N/A (no full corrected rerun) | kept the archived-fold reader for reproducibility. Six of 110 historical WS folds differed in repetition assignment. | `12d09b7` |
| 9a (#30) | 2026-11-24 | Apply median (3) then Savitzky–Golay (5, order 2) to RF-40 without signal normalization. | NS 0.174 ± 0.052 (0.068–0.265)<br>WS 0.810 ± 0.047 (0.720–0.884) | vs unfiltered RF-40 (5b)<br>NS yes (+0.002), WS no (−0.002) | kept for the ensemble test. The team prioritized the small NS gain and accepted the small WS loss. | `bb8ab0f` |
| 10a (#31) | 2026-11-24 | Apply the same window smoothing to the fixed 50/50 RF-40 + LDA-50 ensemble. | NS 0.193 ± 0.059 (0.059–0.290)<br>WS 0.762 ± 0.041 (0.653–0.817) | vs unfiltered ensemble (6a)<br>NS yes (+0.002), WS no (−0.002) | kept as the development pipeline. The team prioritized the small NS gain and accepted the small WS loss. | `9f7c992` |

### MLP predictions: Cohen's κ

For 7a and 8a–8b, subject means, sample SDs and ranges use the 22 development subjects. Pooled κ uses all 60,182 out-of-fold predictions in each mode. New-subject used No calibration. The predictions retain the original MLP folds (see 8R).

| Features | Mode | Subject κ mean ± SD | Subject range | Pooled κ |
|---|---|---:|---:|---:|
| 20 | within-subject | 0.6880 ± 0.0578 | 0.5541–0.7874 | 0.6882 |
| 20 | new-subject | 0.1440 ± 0.0753 | −0.0165–0.3375 | 0.1431 |
| 40 | within-subject | 0.7068 ± 0.0584 | 0.5702–0.7940 | 0.7063 |
| 40 | new-subject | 0.1456 ± 0.0682 | 0.0074–0.2955 | 0.1430 |
| 60 | within-subject | 0.6935 ± 0.0573 | 0.5661–0.7821 | 0.6938 |
| 60 | new-subject | 0.1472 ± 0.0703 | −0.0123–0.2914 | 0.1449 |

The historical MLP had 64 hidden units, dropout 0.2, balanced cross-entropy, Adam at learning rate 0.001, seed 0, 20 epochs and batch size 256. For 7a, the unrounded NS subject means give 0.1842233 − 0.1776465 = 0.0065768, reported here as +0.0066. The original log gives +0.0065. [MLP figure and prediction provenance](MLP_verified/README.md) · [Development evidence and fold audit](audit_20261119/README.md)

### Current preprocessing without signal normalization

The archived RF-50 run isolates smoothing on the baseline features. Both filters act within each completed window. Only the feature scaler is fitted, using the training fold. [Preprocessing specification](FOLD_SAFE_PREPROCESSING.md)

| Recipe | Within-subject macro-F1, mean ± SD across subjects | New-subject macro-F1, mean ± SD across subjects | New-subject macro-F1, mean ± SD across 5 folds | Archive |
|---|---:|---:|---:|---|
| RF-50, median 3 + Savitzky–Golay 5, order 2, no signal normalization | 0.793 ± 0.049 | 0.177 ± 0.053 | 0.191 ± 0.012 | [Development replay](Preprocessing/no_normalization_audit_20261119/) |

The subject columns cover 22 people. The new-subject setting was No calibration. The archive reports one out-of-fold prediction per development window and checks on split assignments and source hashes. The run did not evaluate the hold-out or instrument hold-out reads.

### Feature-set results

The RF comparisons in 4a–4c use the same five new-subject · No calibration folds. Each of the 22 development subjects has equal weight. The differences are paired against RF-70.

| Feature set | Count | New subjects: mean subject macro-F1 ± SD | Difference vs 70 features |
|---|---:|---:|---:|
| Full including RMS: MAV, RMS, WL, VAR, relative MAV, mean/median frequency | 70 | 0.1755 ± 0.0507 | — |
| Full excluding RMS | 60 | 0.1776 ± 0.0533 | +0.0021 |
| Time-domain: MAV, WL, VAR, relative MAV | 40 | 0.1722 ± 0.0522 | −0.0033 |
| Amplitude: MAV and relative MAV | 20 | 0.1696 ± 0.0482 | −0.0059 |

RF-60 exceeded RF-70 for 16 of 22 subjects and in all five pooled test-fold scores. It exceeded RF-40 in four of five pooled test-fold scores. A separate feature-selection report gives 14 of 22 for RF-60 vs RF-70. This table uses the audited CSVs, whose subject and fold scores the RF replays reproduced. [Audited feature-set CSVs](audit_20261119/feature_selection/) · [Feature-selection report](feature_selection/feature_selection/RESULTS_feature_selection.md)

### Baseline provenance

The corrected RF-50 baseline (1b) evaluated one configuration on S1–S22. Its archive records 115 fits, eight passing hold-out guard tests, zero reserved MAT reads, and complete fold and prediction checks. The historical registration and verification commits are `379f1e6` and `0b85ef5`. [Baseline decisions](Baseline/BASELINE.md) · [Pinned baseline runner](https://github.com/pietroveneri/SP_CM2013_Capstone-T2-EMG-Ninapro/blob/a534402e790e014265de3837accf4b97b6d45f28/src/run_baseline.py) · [Baseline command](../README.md#classical-experiments)

The replacement archive preserves the execution record and the checks on the change of cohort. [Run metadata](Baseline/baseline_20261022_holdout_separated/run.json) · [Validation](Baseline/baseline_20261022_holdout_separated/validation.json) · [Environment](Baseline/baseline_20261022_holdout_separated/environment.json) · [Cleanup audit](Baseline/baseline_20261022_holdout_separated/cleanup_audit.json)

### Review checklist

- **Synthetic track smoke test - VERIFIED** on `cbff749dd64e91eea3d450bdcc170f54354498c8`. From the repository root, `.\.venv\Scripts\python.exe -B src/emg_ninapro.py` (Python 3.13.2). Both modes used only the five synthetic subjects generated by `EMGNinaproTrack.smoke()`.
  - Within-subject, with repetitions held out, pooled macro-F1 was 0.834 and pooled Cohen’s κ was 0.818. Mean subject macro-F1 was 0.833 ± 0.102 (sample SD).
  - New-subject · No calibration, with subjects held out, pooled macro-F1 was 0.330 and pooled κ was 0.271. Mean subject macro-F1 was 0.299 ± 0.112 (sample SD).

The earlier run on `b5f57e2` returned the same results in both modes.
Pipeline #31 CSV verification (`3939fe6`): ```python src/smoke_pipeline_31.py --all-folds``` matched all 60,182 CSV labels to the archived predictions across the five S1–S22 new-subject folds.
## ⚠️ Before you fill in many rows — the garden of forking paths

| approach | what you do | what it costs |
|---|---|---|
| 1 November grid | The team confirms it fixed **15 alternatives plus the RF-50 reference** before seeing the grid results. Each alternative in 5a–5o was compared with 1b in both modes. | The earliest Git entry identified (`46ba9c6`) describes classifier results in its commit message and lists all 15 with blank metric cells. The first populated table is at `3a0b051`. The team confirms when it chose the list. |
| Numbered development runs | **28 distinct configurations**, including RF-50, appear in the 31 original rows. Excluding historical 1a leaves 30 development rows. RF-40 (4b/5b) and RF-20 (4c/5c) each appear twice. | The team used the same S1–S22 development folds to compare options and estimate performance. Choosing among them can favor configurations suited to these subjects. |
| Retrospective archive count | At least 41 distinct development configurations are documented across the log and supporting archives. The 13 additional configurations are itemized in Final numbers. Each configuration counts once across modes, folds, replays and smoke tests. | The archives establish a lower bound. Advance planning is confirmed for the 15 grid alternatives. The role of each additional run in the final choice is only partially documented. |

The smoothed ensemble gained about 0.002 in mean NS subject macro-F1 over the unfiltered ensemble. This margin is small relative to the subject SD of 0.059. The team accepted a WS drop of about 0.002 because it prioritized NS performance.

## Decision log — the choices behind the numbers

| Pipeline module | Option chosen | Alternative(s) considered | Why this one (one sentence) | Iteration | Revised later? |
|---|---|---|---|---|---|
| 1. Data loading | DB1 E1, S1–S22 for development, S23–S27 for final NS inference. Use corrected gesture and repetition labels (`restimulus`, `rerepetition`) and exclude rest to retain 12 gestures. | Historical all-27-subject training and CV. | Reserving five subjects separates final inference from development under the revised protocol. | 1a → 1b | Yes, 1b corrected the cohort and regenerated the folds. |
| 2. Preprocessing | For 10a, apply a 3-sample median filter followed by a 5-sample, order-2 Savitzky–Golay filter per channel inside each 200 ms window. Use no signal normalization. Fit the feature scaler on the training fold. | Unfiltered input, whole-session z-score or peak scaling, and smoothing with z-score. | The centered filters require a complete window and gave a small NS gain that the team prioritized over the small WS loss. | 2a–2c, 2R, 9a, 10a | Yes, 2R corrected the WS normalization fit and 9a–10a tested smoothing alone. |
| 3. Feature extraction | Per channel, RF-40 uses MAV, WL, VAR and relative MAV. LDA-50 uses MAV, RMS, WL, VAR and frequency centroid. | Baseline ablations, the full 70, the 60 without RMS and the 20 amplitude features. | RF-40 led the grid in WS and LDA-50 led in NS, while RF-60 supplied the provisional input for the MLP comparison. | 3a–4c, 5b, 5d, 6a, 7a–8b | Yes, 5b and 5d supplied different inputs to the ensemble. |
| 4. Feature selection | Use fixed descriptor subsets with `select="none"` in the classical pipelines. | The 70-, 60-, 50-, 40- and 20-feature inputs and the baseline descriptor ablations. | Fixed columns make the descriptor change explicit in each comparison. | 1b, 3a–5o, 6a, 9a–10a | Feature subsets changed. The classical selector stayed at `"none"`. |
| 5. Classification, incl. `imbalance` | RF with 200 trees, seed 0 and balanced class weights. LDA with solver `lsqr`, automatic shrinkage and no class reweighting. | Other RF and LDA inputs, radial basis function SVM, 5-NN and MLP. | The two components had the strongest grid means in their respective modes under these class-weight settings. | 1b, 5a–5o, 6a, 7a–8b | Yes, 6a paired RF-40 with LDA-50. |
| 6. Inference | Average RF-40 and LDA-50 class probabilities with fixed 50/50 weights, then select the class with the highest mean probability. | Either component alone, then the same ensemble without smoothing. | Keeping the weights fixed allowed 10a to test the effect of smoothing on the same ensemble. | 5b, 5d → 6a → 10a | 10a added window smoothing and retained the decision rule. |
| 7. Reporting | Use mean macro-F1 and sample SD across subjects for development comparisons. Report balanced accuracy, accuracy, Cohen's κ and pooled recall by gesture. For expected-score registration use mean macro-F1 and sample SD across the five NS · No calibration folds. | Pooled window scores and individual fold scores answer different aggregation questions. | Subject spread shows between-person variability, while the five-fold summary supplies the statistic required for registration. | 1b–10a | 1b disclosed the historical exposure, 2R qualified the normalization results and 8R identified the MLP fold difference. Registration was still a draft at `b5045d2`. |

## Revisions — the ones that went **backwards** (Criterion 9's actual evidence)

| # | The downstream result that triggered it | Which earlier decision it indicted | What you changed | What happened to the metric |
|---|---|---|---|---|
| 1b (#2) · Revision 1 | After the hold-out designation, the baseline audit found that S23–S27 had contributed to training and CV. | 1a used all 27 subjects for development. | Reran the same RF-50 pipeline on S1–S22 and regenerated the folds. | Mean subject macro-F1 ± sample SD across 22 subjects was 0.177 ± 0.055 for NS · No calibration and 0.794 ± 0.048 for WS. The cohort and folds changed, precluding a direct comparison. [Corrected baseline](Baseline/baseline_20261022_holdout_separated/README.md) |
| 2R · Revision 2 | Test repetitions contributed to the WS normalization statistics in 2a–2c. | The original fit used each subject's whole recording before splitting repetitions. | For the two documented corrections, fit normalization using only that subject's training repetitions. The historical NS results retain their Whole session interpretation. | Corrected WS macro-F1 across 22 subjects (mean ± sample SD) was 0.771 ± 0.052 for z-score and 0.761 ± 0.053 for smoothing plus z-score. [Z-score report](Preprocessing/fold_safe_20261028/zscore/within_subject/report.md) · [Smoothing plus z-score report](Preprocessing/smooth_20261028/median_savgol_zscore/within_subject/report.md) |
| 8R · Revision 3 | The MLP fold audit matched all five NS folds but found different repetition assignments in 6 of 110 WS folds. | The historical MLP runner generated its own splits for 7a and 8a–8b. | Changed the runner to read the archived folds in both modes. | Published NS and WS macro-F1 describe the original folds. The effect of the correction on full-run macro-F1 remains unmeasured. [MLP fold audit](audit_20261119/README.md#mlp-folds-and-figures) |

## Who did what

| Iteration | Who | Modules / tasks owned | Reviewed by |
|---|---|---|---|
| 1a (#1) | Pietro | Ran the supplied baseline and recorded the historical results. | Full team |
| 1b (#2) · Revision 1 | Pietro | Reran RF-50 on S1–S22, checked hold-out guards and prediction artifacts, and documented the corrected baseline. | Full team |
| 2a (#3) | Hannah | Evaluated per-subject z-score without filtering. | Full team |
| 2b (#4) | Hannah | Evaluated guarded peak scaling. | Full team |
| 2c (#5) | Hannah | Evaluated median and Savitzky–Golay smoothing with z-score. | Full team |
| 2R · Revision 2 | Pietro | Corrected the WS normalization fit and archived the two training-repetition-only results. | Full team |
| 3a (#6) | Pietro | Tested the baseline without RMS. | Full team |
| 3b (#7) | Pietro | Tested the baseline without the frequency centroid. | Full team |
| 4a (#8) | Thomas | Compared the 60-feature input without RMS against RF-70. | Full team |
| 4b (#9) | Thomas | Compared the 40 time-domain features against RF-70. | Full team |
| 4c (#10) | Thomas | Compared the 20 amplitude features against RF-70. | Full team |
| 4a–4c (#8–10) | Pietro | Corrected the order of the feature names to match the values emitted by the shared extractor (`b23e079`). | Full team |
| 5a–5o (#11–25) | Pietro | Compared all 15 classical alternatives with RF-50 in both modes. | Full team |
| 6a (#26) | Pietro | Built and evaluated the fixed 50/50 RF-40 + LDA-50 ensemble against the strongest component in each mode. | Full team |
| 7a (#27) | Thomas | Implemented and evaluated MLP-60, using RF-60 as the matched NS reference. | Full team |
| 8a (#28) | Thomas | Evaluated MLP-40 against MLP-60. | Full team |
| 8b (#29) | Thomas | Evaluated MLP-20 against MLP-60, completing the input comparison. | Full team |
| 8R · Revision 3 | Pietro | Audited the original MLP splits and corrected the runner to read the archived folds in both modes. | Full team |
| 9a (#30) | Hannah | Evaluated smoothed RF-40 against the unfiltered RF-40 component. | Full team |
| 10a (#31) | Hannah | Implemented the smoothed ensemble runner and recorded the comparison with 6a. The team decided to retain smoothing. | Full team |

## Final numbers (fill in once, at the end)

| | Value | Under what split |
|---|---|---|
| Primary metric, development (mean + spread) | Across 22 subjects, pipeline #31 achieved a mean macro-F1 of **0.19301 ± 0.05895** new-subject (NS) and **0.76155 ± 0.04109** within-subject (WS). Across the five NS folds, the registered mean was **0.21255 ± 0.01784**. Both spreads use sample SD. [Expected score](../EXPECTED_SCORE.md) | S1–S22. NS used five folds grouped by subject, with each subject held out once and no calibration. WS held out repetitions in five folds per subject. |
| Secondary metrics (macro-F1 / balanced accuracy / per-class recall) | **NS** - pooled macro-F1 0.21868, balanced accuracy 0.22366, accuracy 0.22410, Cohen’s κ 0.15339. Recall for g01–g12 in order was 0.223, 0.485, 0.188, 0.281, 0.222, 0.199, 0.183, 0.271, 0.090, 0.230, 0.222, 0.088.<br>**WS** - pooled macro-F1 0.75819, balanced accuracy 0.75698, accuracy 0.75808, Cohen’s κ 0.73594. Recall in the same order was 0.800, 0.825, 0.767, 0.726, 0.773, 0.730, 0.769, 0.750, 0.660, 0.773, 0.736, 0.774. | All 60,182 out-of-fold development windows in each mode, using the splits above. [NS predictions](classifiers/rf_lda_sv/new_subject_predictions.npz) · [WS predictions](classifiers/rf_lda_sv/within_subject_predictions.npz) |
| Held-out set — **scored once, never tuned against** | **Pooled macro-F1 0.27021** across 15,015 windows. Across five subjects, mean ± sample SD was **0.26163 ± 0.11639** (range 0.13170–0.41905).<br>Scores were 0.26815 (S23), 0.16747 (S24), 0.41905 (S25), 0.32177 (S26) and 0.13170 (S27). | Frozen pipeline #31 trained on S1–S22 and tested on S23–S27, NS with no calibration. Each prediction was matched to its true gesture by subject and epoch. We calculated these scores from `predictions.csv`, which frozen pipeline #31 produced during the final run on 04-Dec-2026. We will submit that same CSV as a separate file alongside this report. |
| Supplied baseline, same harness | RF-50 achieved a mean macro-F1 of **0.17675 ± 0.05520** NS and **0.79446 ± 0.04802** WS (mean ± sample SD across 22 subjects). [Baseline results](Baseline/baseline_20261022_holdout_separated/summary.json) | Same S1–S22 development folds as pipeline #31 in each mode. |
| Yardstick from the dataset card (human ceiling / benchmark / chance) | The card reports RF baseline macro-F1 of **0.19 NS** and **0.78 WS**. Its published within-subject accuracy benchmark is approximately **0.75–0.90**. [Dataset card](emg_ninapro_card.md) | The card’s RF benchmark used five DB1 E1 subjects (13,875 windows), holding out one subject at a time for NS and repetitions for WS. |
| **Configurations compared** before settling (a number) | **28** distinct configurations in the numbered development runs, including RF-50. The 13 additional configurations listed below bring the documented total to **at least 41**. | S1–S22 development folds. The November grid fixed 15 alternatives plus the RF-50 reference in advance. |
| How option comparison was kept separate from final reporting | The team reused the same development folds for model selection and development estimates. It froze pipeline #31 and registered its expected score before scoring the final CSV once. | Development and selection used S1–S22 under the revised protocol. Final NS scoring used S23–S27. The historical baseline had used all 27 subjects before the hold-out designation. |

The supporting archives document the following 13 additional configurations.

- Two fold-fitted normalization recipes on RF-50, documented in 2R. [Z-score](Preprocessing/fold_safe_20261028/zscore/) · [Smoothing plus z-score](Preprocessing/smooth_20261028/median_savgol_zscore/)
- Two preprocessing options (02 and 03) tested on the expanded extractor. [Archived option comparison](feature_selection/compare_options.txt)
- Four 3-NN variants using the baseline, full, time-domain and amplitude inputs. [3-NN run log](classifiers/knn/knn_20261031_base_code_3nn)
- Four joint MAV/RMS ablations, one each for RF, LDA, SVM and 5-NN. [Ablation results](feature_selection/baseline_remove_abs/results_remove_abs.md)
- One RF-50 run with window smoothing and no signal normalization. [RF-50 smoothing archive](Preprocessing/no_normalization_audit_20261119/)

*Grading: `CAPSTONE_REPORT_RUBRIC.md` (team, 30 pts) and `INDIVIDUAL_ASSESSMENT.md` (individual, 10 pts).*
> **2026-12-05** — Across the 22 development subjects, filtering raised mean new-subject macro-F1 from 0.191 (#26) to 0.193 (#31), a negligible gain of about 0.002 relative to the between-subject SD of 0.059.
