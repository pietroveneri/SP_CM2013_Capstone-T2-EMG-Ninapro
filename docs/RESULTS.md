# Results log — `EMG NinaPro`, `T2`

## Hold-out correction — 2026-10-21; replacement run — 2026-10-22

**Previously registered 27-subject results had no separate hold-out test:** S23–S27 were included in training and CV before their hold-out designation was published. They are invalid under the current protocol and retained only as [historical metadata](Baseline/baseline_20261010_REDACTED_NOHELDOUT/README.md). Earlier exposure is not undone by the correction.

The replacement baseline (and all further results) uses **S1–S22 only**. **S23–S27 remain reserved for final new-subject evaluation** and were neither read nor scored in this run. The existing loader and adapter guards were verified; no source code was changed.

**Track:** `emg_ninapro` · **Subjects:** 22 · **Classes:** g01–g12; rest excluded · **Windows:** 60,182 per mode.

**Evaluation modes:** within-subject + new-subject · **Split unit:** repetition within each subject; subject for new-subject · **CV:** 5 repetition folds per subject (110 total); 5 subject folds for new-subject, not LOSO.

**Primary metric:** macro-F1 · **Secondary metrics:** Cohen's κ, balanced accuracy, accuracy · **Headline spread:** mean, sample SD and min–max across 22 subjects. New-subject · No calibration macro-F1 across the 5 folds is **0.190 ± 0.016**; this is a separate development reference for the future expected-score registration.

**Detailed results and decision log:** [BASELINE.md](Baseline/BASELINE.md) · **Complete outputs:** [2026-10-22 baseline](Baseline/baseline_20261022_holdout_separated/README.md).

```python
cfg = {
    "seed": 0,
    "select": "none",
    "imbalance": "balanced",
    "cv_max_splits": 5,
    "loso_max_groups": 12
}
```

## Iteration log

Each stage names its input pipeline. Letters identify alternatives tested in parallel. The classical grid and the MLP study followed different branches. The number in parentheses is the original iteration ID used in notebooks and archives.

Scores are out-of-fold macro-F1 on S1–S22. Each score column gives the mean ± sample SD across 22 subjects, with the subject range in parentheses where available. “Better than previous?” compares the mean on the same test windows with the stated reference, separately for each mode. A yes records a numerical increase. Decisions identify where an option was carried forward. All new-subject columns identify the normalization setting.

### 1. Establish the development reference

The supplied baseline used the original DB1 envelope, 50 features and a balanced Random Forest (RF). Changing the cohort required a new reference.

| Stage (old #) | Configuration | New-subject · No calibration | Within-subject | Better than previous? | Decision |
|---|---|---|---|---|---|
| 1a (1) | All 27 subjects · 2026-10-08 · `379f1e6` | Invalid cohort | Invalid cohort | — | Not kept. The October 10 verification included the five subjects later designated as the hold-out. |
| 1b (2) | Same pipeline, S1–S22 · 2026-10-22 · `8ed9ab8` | 0.177 ± 0.055 (0.064–0.276) | 0.794 ± 0.048 (0.706–0.880) | — Different cohort and folds | Kept as the development reference. S23–S27 were reserved for final inference. |

### 2. Test per-subject normalization

Starting from 1b, the experiments retained its features and RF. On 2026-10-24 (`ce1db46`), each option estimated statistics from the subject’s complete unlabelled recording, including future windows. That changes the new-subject setting from No calibration to Whole session. In within-subject CV the fit included test repetitions. Neither mode supports a like-for-like verdict against 1b.

| Stage (old #) | Configuration | New-subject · Whole session | Within-subject | Better than previous? | Decision |
|---|---|---|---|---|---|
| 2a (3) | Per-subject z-score | 0.242 ± 0.063 (0.058–0.368) | 0.773 ± 0.053 (0.675–0.875), leakage | — Protocol changed | Not kept in this form. Z-score was revisited with a training-fold fit in 2d. |
| 2b (4) | Peak scaling, guard 0.05, no centring | 0.195 ± 0.056 (0.068–0.316) | 0.795 ± 0.051 (0.697–0.879), leakage | — Protocol changed | Not kept in the downstream ensemble. Its preprocessing uses the supplied envelope or fixed smoothing. |
| 2c (5) | Median (3), Savitzky–Golay (5, order 2), then z-score | 0.244 ± 0.064 (0.065–0.388) | 0.763 ± 0.054 (0.663–0.866), leakage | — Protocol changed | Not kept as a complete recipe. The filters were tested separately from normalization in stages 9 and 10. |

### 2, revised. Fit normalization inside the fold

The test-repetition leakage in 2a–2c triggered this revision. The 2026-10-28 reports describe fitting only on training repetitions (within-subject) or pooled training subjects (new-subject). The common performance reference is the valid RF baseline 1b. Archived predictions and folds reproduce the scores for the two recipes below. They do not independently establish which samples entered the historical fit. The peak-scaling correction has no corresponding prediction archive here. The reports were recorded in `40be07b`. [Preprocessing protocol](FOLD_SAFE_PREPROCESSING.md)

| Stage (old #) | Configuration | New-subject · No calibration | Within-subject | Better than previous? | Decision |
|---|---|---|---|---|---|
| 2d | [Z-score, training-fold fit](Preprocessing/fold_safe_20261028/zscore/) | 0.175 ± 0.052 (0.089–0.268) | 0.771 ± 0.052 (0.678–0.865) | New no · within no | Kept the corrected fit protocol. The subsequent ensemble omitted signal z-scoring. |
| 2e | [Same fit after median and Savitzky–Golay filtering](Preprocessing/smooth_20261028/median_savgol_zscore/) | 0.174 ± 0.050 (0.087–0.259) | 0.761 ± 0.053 (0.664–0.862) | New no · within no | Not kept as a recipe. Stage 9 tested the filters alone. |

### 3. Ablate the baseline features

Both runs on 2026-10-25 (`9d3dcd9`) use 1b as their reference. Each removes one descriptor from all ten channels. The archived reports give paired differences on the same development windows.

| Stage (old #) | Configuration | New-subject · No calibration | Within-subject | Better than previous? | Decision |
|---|---|---|---|---|---|
| 3a (6) | [Remove RMS](Baseline/ablation_noRMS_vs_baseline/comparison.md) | 0.178 ± 0.054 (0.079–0.271) | 0.788 ± 0.051 (0.692–0.877) | New yes +0.001654 · within no −0.006736 | Not kept as a standalone pipeline. The ablation guided the choice of feature sets to test, including the 60-feature set without RMS in stage 4. |
| 3b (7) | [Remove rFFT frequency centroid](Baseline/ablation_norFFT_vs_baseline/comparison.md) | 0.178 ± 0.052 (0.065–0.261) | 0.797 ± 0.048 (0.703–0.881) | New yes +0.000990 · within yes +0.002661 | Not kept as a standalone pipeline. The ablation guided the comparison of sets with and without frequency descriptors in stage 4. |

### 4. Compare subsets of the expanded extractor

The 2026-10-31 reference (`b23e079`) was RF with 70 features, new-subject · No calibration **0.1755 ± 0.0507** across 22 subjects. All four RF runs shared the same five subject splits. The expanded extractor added relative MAV and median frequency and revised the spectral calculation. [Feature-set scores](audit_20261119/feature_selection/)

| Stage (old #) | Configuration | New-subject · No calibration | Within-subject | Better than previous? | Decision |
|---|---|---|---|---|---|
| 4a (8) | 60 features, omit RMS | 0.1776 ± 0.0533 | — | New yes +0.0021 | Kept provisionally for the neural branch. The provisional choice was recorded in `013b529`. It had the highest mean, improved on RF-70 for 16/22 subjects and supplied the matched RF input for stage 7. |
| 4b (9) | 40 time-domain features | 0.1722 ± 0.0522 | — | New no −0.0033 | Not kept as the new-subject RF choice (6/22 improved). Revisited for the ensemble after the within-subject result in 5b. |
| 4c (10) | 20 amplitude features | 0.1696 ± 0.0482 | — | New no −0.0059 | Not kept as the new-subject RF choice (9/22 improved). Reused as a smaller input in the classifier and MLP comparisons. |

### 5. Compare classical classifiers and feature sets

The 2026-11-01 grid (`fa65e4f`) uses 1b as its common reference, RF on the 50 baseline features, with identity signal preprocessing. This branch tested classifier/feature combinations side by side. Deltas use the unrounded [replay scores](audit_20261119/replay_summary.csv) and [baseline means](Baseline/baseline_20261022_holdout_separated/summary.json). Stage 6 took the within-subject leader (RF-time, 5b) and the new-subject leader (LDA-baseline, 5d).

| Stage (old #) | Configuration | New-subject · No calibration | Within-subject | Better than previous? | Decision |
|---|---|---|---|---|---|
| 5a (11) | RF · full 70 | 0.176 ± 0.051 (0.075–0.273) | 0.809 ± 0.047 (0.727–0.888) | New no −0.001 · within yes +0.014 | Not kept for the ensemble. RF-time scored 0.812 within-subject. |
| 5b (12) | RF · time 40 | 0.172 ± 0.052 (0.071–0.270) | 0.812 ± 0.046 (0.727–0.885) | New no −0.005 · within yes +0.017 | Kept as the RF ensemble component. Highest within-subject mean in the grid (0.812). |
| 5c (13) | RF · amplitude 20 | 0.170 ± 0.048 (0.075–0.241) | 0.807 ± 0.044 (0.728–0.878) | New no −0.007 · within yes +0.012 | Not kept for the ensemble. RF-time scored 0.812 within-subject. |
| 5d (14) | Shrinkage LDA · baseline 50 | 0.190 ± 0.053 (0.109–0.274) | 0.716 ± 0.047 (0.595–0.783) | New yes +0.013 · within no −0.079 | Kept as the LDA ensemble component. Highest new-subject mean in the grid (0.190). |
| 5e (15) | Shrinkage LDA · full 70 | 0.180 ± 0.063 (0.075–0.315) | 0.742 ± 0.051 (0.607–0.806) | New yes +0.004 · within no −0.052 | Not kept for the ensemble. LDA-baseline scored 0.190 on new subjects. |
| 5f (16) | Shrinkage LDA · time 40 | 0.179 ± 0.065 (0.071–0.315) | 0.739 ± 0.051 (0.593–0.802) | New yes +0.002 · within no −0.055 | Not kept for the ensemble. LDA-baseline scored 0.190 on new subjects. |
| 5g (17) | Shrinkage LDA · amplitude 20 | 0.169 ± 0.066 (0.060–0.278) | 0.720 ± 0.052 (0.573–0.780) | New no −0.007 · within no −0.074 | Not kept for the ensemble. LDA-baseline scored 0.190 on new subjects. |
| 5h (18) | RBF SVM · baseline 50 | 0.181 ± 0.060 (0.060–0.285) | 0.757 ± 0.053 (0.639–0.836) | New yes +0.004 · within no −0.038 | Not kept. Both mode leaders scored higher in their respective modes. |
| 5i (19) | RBF SVM · full 70 | 0.179 ± 0.061 (0.067–0.306) | 0.777 ± 0.050 (0.670–0.851) | New yes +0.002 · within no −0.018 | Not kept. Both mode leaders scored higher in their respective modes. |
| 5j (20) | RBF SVM · time 40 | 0.175 ± 0.060 (0.069–0.309) | 0.792 ± 0.047 (0.696–0.872) | New no −0.001 · within no −0.002 | Not kept. Both mode leaders scored higher in their respective modes. |
| 5k (21) | RBF SVM · amplitude 20 | 0.162 ± 0.058 (0.067–0.294) | 0.798 ± 0.046 (0.704–0.875) | New no −0.015 · within yes +0.003 | Not kept. Both mode leaders scored higher in their respective modes. |
| 5l (22) | 5-NN · baseline 50 | 0.150 ± 0.039 (0.077–0.219) | 0.675 ± 0.062 (0.543–0.754) | New no −0.027 · within no −0.120 | Not kept. Both mode leaders scored higher in their respective modes. |
| 5m (23) | 5-NN · full 70 | 0.148 ± 0.036 (0.082–0.208) | 0.688 ± 0.055 (0.561–0.780) | New no −0.029 · within no −0.107 | Not kept. Both mode leaders scored higher in their respective modes. |
| 5n (24) | 5-NN · time 40 | 0.149 ± 0.043 (0.071–0.224) | 0.763 ± 0.050 (0.673–0.859) | New no −0.028 · within no −0.032 | Not kept. Both mode leaders scored higher in their respective modes. |
| 5o (25) | 5-NN · amplitude 20 | 0.142 ± 0.043 (0.077–0.216) | 0.775 ± 0.051 (0.686–0.867) | New no −0.034 · within no −0.019 | Not kept. Both mode leaders scored higher in their respective modes. |

### 6. Combine the two classical components

The 2026-11-08 ensemble (`f5b35a3`) carried forward 5d for new subjects and 5b for within-subject performance. The common reference in the verdict column is LDA-baseline (5d). The original comparison also measured the within-subject cost against RF-time (5b), **−0.048**. [Ensemble results](audit_20261119/mixed_5050/)

| Stage (old #) | Configuration | New-subject · No calibration | Within-subject | Better than previous? | Decision |
|---|---|---|---|---|---|
| 6a (26) | Average RF-time and LDA-baseline class probabilities, fixed 50/50 | 0.191 ± 0.058 (0.064–0.289) | 0.764 ± 0.040 (0.658–0.819) | New yes +0.001 · within yes +0.048 vs 5d | Kept as the reference for stage 10. Fixing both components and weights allowed a paired test of smoothing. |

### 7. Change the classifier on the 60-feature input

The neural branch started from RF-60 (4a). On 2026-11-08 (`32f03fd`), MLP-60 used the same features and five new-subject splits. RF-60 has no matched within-subject result. [RF and MLP comparison](audit_20261119/README.md)

| Stage (old #) | Configuration | New-subject · No calibration | Within-subject | Better than previous? | Decision |
|---|---|---|---|---|---|
| 7a (27) | MLP · 60 features | 0.1842 ± 0.0683 (0.0579–0.3386) | 0.7185 ± 0.0521 (0.6025–0.8019) | New yes +0.0066 · within — | Kept as the neural reference for both smaller inputs in stage 8. |

### 8. Reduce the MLP input

Both runs on 2026-11-08 (`32f03fd`) used MLP-60 (7a) as their reference. All three MLPs used the same historical test folds. Six of their 110 within-subject fold assignments differ from the classical archive. [MLP fold audit](audit_20261119/README.md#mlp-folds-and-figures)

| Stage (old #) | Configuration | New-subject · No calibration | Within-subject | Better than previous? | Decision |
|---|---|---|---|---|---|
| 8a (28) | MLP · time 40 | 0.1818 ± 0.0669 (0.0628–0.3427) | 0.7303 ± 0.0530 (0.6040–0.8132) | New no −0.0024 · within yes +0.0117 | Not kept. It had the highest within-subject mean of the three MLPs, but scored below MLP-60 on new subjects. The neural branch ended after this stage. |
| 8b (29) | MLP · amplitude 20 | 0.1825 ± 0.0727 (0.0477–0.3772) | 0.7136 ± 0.0522 (0.5930–0.8059) | New no −0.0018 · within no −0.0049 | Not kept. The smallest input scored below MLP-60 in both modes. The team carried no MLP forward. |

### 9. Revisit smoothing on the baseline RF

The reference was 1b, with identity preprocessing. The 2026-11-19 development replay (source `0c85700`, archived in `12d09b7`) evaluated the fixed filters from 2c without signal normalization. Both filters are centred within a window, so the decision waits for the remaining samples. [Smoothing replay](Preprocessing/no_normalization_audit_20261119/)

| Stage (old #) | Configuration | New-subject · No calibration | Within-subject | Better than previous? | Decision |
|---|---|---|---|---|---|
| 9a | RF-baseline · median (3), then Savitzky–Golay (5, order 2) | 0.177 ± 0.053 | 0.793 ± 0.049 | New yes +0.00026 · within no −0.00192 | Kept the filter pair for a test on the ensemble in stage 10. The subject means differed only slightly on RF-baseline. |

### 10. Test smoothing on the fixed ensemble

The reference was the 50/50 ensemble in 6a. On 2026-11-24 (`1d382ff`), both branches received the same window-local filters. All test windows, folds, features and weights matched the unsmoothed run. [Paired comparisons and predictions](classifiers/mixed_5050_median_savgol_20261124/)

| Stage (old #) | Configuration | New-subject · No calibration | Within-subject | Better than previous? | Decision |
|---|---|---|---|---|---|
| 10a (30) | 50/50 ensemble · median (3), then Savitzky–Golay (5, order 2) | 0.193 ± 0.059 | 0.762 ± 0.041 | New yes +0.00183 (11/22 improved) · within no −0.00242 (6/22 improved) | Kept for the development pipeline. The team gave new-subject performance priority and accepted the within-subject decrease. Half the subjects improved on the new-subject comparison. |

Across folds, 10a scored **0.213 ± 0.018** in new-subject · No calibration (5 folds) and **0.761 ± 0.059** in within-subject (110 folds). Both are development estimates. [Expected-score registration status](../EXPECTED_SCORE.md)

## Supporting results

### Cohen’s κ from MLP predictions

| Features | Mode | Subject κ mean ± SD | Subject range | Pooled κ |
|---|---|---:|---:|---:|
| 20 | within-subject | 0.6880 ± 0.0578 | 0.5541–0.7874 | 0.6882 |
| 20 | new-subject · No calibration | 0.1440 ± 0.0753 | −0.0165–0.3375 | 0.1431 |
| 40 | within-subject | 0.7068 ± 0.0584 | 0.5702–0.7940 | 0.7063 |
| 40 | new-subject · No calibration | 0.1456 ± 0.0682 | 0.0074–0.2955 | 0.1430 |
| 60 | within-subject | 0.6935 ± 0.0573 | 0.5661–0.7821 | 0.6938 |
| 60 | new-subject · No calibration | 0.1472 ± 0.0703 | −0.0123–0.2914 | 0.1449 |

The historical runner at `32f03fd` defines a 64-unit MLP with dropout 0.2,
balanced cross-entropy and Adam (learning rate 0.001); its defaults are seed 0,
20 epochs and batch size 256.
For figures generated directly from the archived CSVs, their source hashes,
and the comparison with the original figures, see [MLP figure audit](MLP_verified/README.md).
The [development evidence archive](audit_20261119/README.md) covers original IDs #8–#29 and the smoothing replay.

### Smoothing without signal normalization (9a)

Option 3 retains median (3) and Savitzky–Golay (5, order 2), without signal
normalization. The feature scaler remains fitted on the training fold as part
of the classifier. Results are development estimates; SD is the sample standard
deviation.

| Recipe | Within-subject macro-F1, mean ± SD across subjects | New-subject · No calibration macro-F1, mean ± SD across subjects | New-subject · No calibration macro-F1, mean ± SD across 5 folds | Archive |
|---|---:|---:|---:|---|
| Median (3) + Savitzky–Golay (5, 2), no normalization | 0.793 ± 0.049 | 0.177 ± 0.053 | 0.191 ± 0.012 | [Development replay](Preprocessing/no_normalization_audit_20261119/) |

The smoothing run reported one out-of-fold prediction per development window,
with split assignments and input/source hashes checked. Hold-out reads were not
instrumented and no hold-out evaluation was performed.

### Feature-set results - 2026-10-31

All feature sets used identical subject-grouped development splits. Results give equal weight to each of the 22 development subjects.

| Feature set | Count | New-subject · No calibration, mean subject macro-F1 ± SD  | Difference vs 70 features |
|---|---:|---:|---:|
| Full including RMS - MAV, RMS, WL, VAR, relative MAV, mean/median frequency| 70 | 0.1755 ± 0.0507 | — |
| Full excluding RMS - MAV, WL, VAR, relative MAV, mean/median frequency| 60 | 0.1776 ± 0.0533 | +0.0021 |
| Time-domain - MAV, WL, VAR, relative MAV | 40 | 0.1722 ± 0.0522 | −0.0033 |
| Amplitude - MAV, relative MAV  | 20 | 0.1696 ± 0.0482 | −0.0059 |

The 60-feature set exceeded the 70-feature set for 16 of 22 subjects and in all five pooled test-fold scores. It exceeded the 40-feature set in four of five pooled test-fold scores.

### Baseline provenance

- The [original baseline runner](https://github.com/pietroveneri/SP_CM2013_Capstone-T2-EMG-Ninapro/blob/a534402e790e014265de3837accf4b97b6d45f28/src/run_baseline.py) is pinned to the source revision recorded in the run metadata. To repeat it on this branch, use the [baseline command](../README.md#classical-experiments).
- One configuration evaluated; 115 fits; 8 existing hold-out tests passed; zero reserved MAT reads. Complete fold and prediction checks passed.
- [Run metadata](Baseline/baseline_20261022_holdout_separated/run.json), [validation](Baseline/baseline_20261022_holdout_separated/validation.json), [environment](Baseline/baseline_20261022_holdout_separated/environment.json) and [cleanup audit](Baseline/baseline_20261022_holdout_separated/cleanup_audit.json).
- Historical registration: `379f1e6`; historical verification: `0b85ef5`. 


## Decision log

| Pipeline module | Documented choice | Alternatives and reason | Stage |
|---|---|---|---|
| 1. Data loading | DB1 E1, S1–S22 for development, 12 gestures from `restimulus` and `rerepetition`, rest excluded | The historical baseline included all 27 subjects. Restricting development to 22 reserved S23–S27 for final inference. Prior exposure remains documented. | 1a → 1b |
| 2. Preprocessing | Start from the stored envelope in 20-sample windows with a 15-sample step at 100 Hz. Fit learned scaling on training data for No calibration. | Whole-session normalization used future windows. Test repetitions entering the historical within-subject fit prompted 2d–2e. Stages 9–10 isolated fixed window-local smoothing. The team kept smoothing on both ensemble branches because the new-subject comparison had priority. | 1b, 2a–2e, 9a, 10a |
| 3. Feature extraction | The LDA ensemble branch used the 50 baseline features (MAV, RMS, waveform length, variance and frequency centroid per channel). The RF branch used 40 (MAV, waveform length, variance and relative MAV). | The baseline extractor supplied a controlled reference. The expanded extractor supported the 70/60/40/20 comparison. LDA-baseline and RF-time later led the classical grid in different modes. | 1b, 4a–4c, 5b, 5d, 6a |
| 4. Feature selection | Fixed descriptor subsets. The 60-feature set without RMS was carried into the MLP comparison. The ensemble used each branch's fixed feature set with `select="none"`. | RF-60 led the new-subject subset comparison. RF-40 later led the within-subject classifier grid. The stage 3 ablations guided the choice of candidate subsets for these comparisons. | 3a–3b, 4a, 5b, 7a |
| 5. Classification and class imbalance | For the ensemble, both branches fitted their feature scaler on the training fold. RF used 200 trees, seed 0 and balanced class weights. LDA used `lsqr`, automatic shrinkage and no class reweighting. | The classical grid identified a component for each mode. The MLP was tested separately with balanced cross-entropy. The neural branch ended after the feature-set comparisons. The team continued with the RF–LDA ensemble. [Ensemble configuration](classifiers/mixed_5050_median_savgol_20261124/run.json) | 5a–5o, 6a, 7a–8b |
| 6. Inference | Use out-of-fold predictions on development data. The ensemble averages the two class-probability vectors with fixed equal weights and selects the highest-probability class. | Compared with the two single components, then held the weights fixed to isolate smoothing. Final inference on S23–S27 requires a frozen pipeline and prior expected-score registration. [Inference implementation](../src/run_mixed_5050.py) | 1b, 6a, 10a |
| 7. Reporting | Report macro-F1 with sample SD across subjects for stage comparisons. Report the five-fold new-subject mean and sample SD separately for the expected-score estimate. | Subject spread describes variation between people. Paired changes on the same windows show the effect of smoothing. The registration is still a draft. [Registration status](../EXPECTED_SCORE.md) | 1b, 9a, 10a |

## Revisions

| Iteration | What prompted the revision | Earlier choice revisited | Change and observed result |
|---|---|---|---|
| 1b | The hold-out designation placed five historical baseline subjects in the final evaluation group. | 1a, all-27 baseline | Regenerated development folds on S1–S22. New-subject · No calibration was 0.177 ± 0.055 across 22 subjects. The cohort change prevents a paired comparison. |
| 2d–2e | Inspection showed that the normalization fit in 2a–2c included test repetitions. | Fitting once per recording before within-subject splitting | Refit inside each training fold. Corrected within-subject macro-F1 across 22 subjects was 0.771 ± 0.052 for z-score and 0.761 ± 0.053 for smoothing plus z-score. The earlier new-subject scores retain their Whole session interpretation. |
| 5b → 6a | RF-time, below RF-60 on new subjects in stage 4, led the classical grid within-subject (0.812 ± 0.046 across 22 subjects). | Stage 4 had provisionally selected 60 features for new subjects. | Reused the 40-feature RF as the ensemble's within-subject component alongside LDA-baseline. The mixture scored 0.764 ± 0.040 within-subject and 0.191 ± 0.058 new-subject · No calibration across 22 subjects. The neural branch continued with 60 features as its reference. |

## Who did what

| Stage | Who | Recorded contribution | Recorded review |
|---|---|---|---|
| 1a | Pietro | Ran the supplied baseline and recorded its results | Historical run superseded |
| 1b | Pietro | Executed the existing runner, verified hold-out guards and artifacts, updated results and baseline decisions | Full team |
| 2a–2c | Hannah | Tested z-score, peak scaling and smoothing plus z-score | Within-subject leakage identified. New-subject setting clarified as Whole session. |
| 3a–3b | Pietro | Ran the baseline ablations without RMS and without rFFT centroid | Full team |
| 4a–4c | Thomas | Compared the expanded feature subsets | Full team |
| 5a–5o, 6a | Pietro | Compared the classical classifiers and their ensemble | Full team |
| 7a, 8a–8b | Thomas | Implemented the feature-based MLP | Full team |

## Final numbers

| | Value | Under what split |
|---|---|---|
| Primary metric, development baseline (mean + spread) |  | 5-fold GroupKFold on S1–S22 subjects |
| Secondary metrics, development baseline | | Same subject folds |
| Held-out set — scored once, never tuned against |  |  |
| Supplied baseline, same harness | Within-subject 0.794 ± 0.048; new-subject · No calibration 0.177 ± 0.055 (subject spread) | Corrected S1–S22 scope |
| Configurations evaluated in the replacement run |  |  |
| How option comparison was kept separate from final reporting |  |  |
