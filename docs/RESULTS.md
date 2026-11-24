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

**November protocol clarification.** All new-subject results below use **No calibration**
except iterations 3–5, which use **Whole session**. Their normalization used each
subject’s complete unlabelled recording, including future windows. In within-subject
CV it also used the held-out repetitions, so those three within-subject estimates
have leakage. The iteration table reports macro-F1 across 22 subjects (sample SD).

| # | Date | What changed & why (one line) | Primary metric **with spread** | Better than previous? | If not — why it was kept | Commit |
|---|---|---|---|---|---|---|
| 1 | 2026-10-08 | Historical supplied baseline; verification on 2026-10-10 used all 27 subjects without a separate hold-out test | Invalid under current protocol; see historical archive | — | Provenance only; superseded | `379f1e6` |
| 2 | 2026-10-22 | Rerun unchanged pipeline on S1–S22; reserve S23–S27 | within_subject mean macro_f1 0.794 (sd 0.048, range 0.706-0.880 across 22 subjects); new_subject mean macro_f1 0.177 (sd 0.055, range 0.064-0.276 across 22 subjects) | Not comparable: different cohort and folds | Correct subject scope; no tuning or configuration search | ` 8ed9ab8` |
| 3 | 2026-10-24 | Per-subject z-score, no filter | Within (leakage) 0.773 (sd 0.053, range 0.675–0.875); new (Whole session) 0.242 (sd 0.063, range 0.058–0.368) | Not assessed | Historical only | `ce1db46` |
| 4 | 2026-10-24 | Peak scaling, no centering or filter (guard 0.05) | Within (leakage) 0.795 (sd 0.051, range 0.697–0.879); new (Whole session) 0.195 (sd 0.056, range 0.068–0.316) | Not assessed | Historical only | `ce1db46` |
| 5 | 2026-10-24 | Median (3) + Savitzky-Golay (5, 2) + z-score | Within (leakage) 0.763 (sd 0.054, range 0.663–0.866); new (Whole session) 0.244 (sd 0.064, range 0.065–0.388) | Not assessed | Historical only | `ce1db46` |
| 6 | 2026-10-25 | Ablation on the baseline: remove RMS from each channel | within_subject 0.788 (sd 0.051, range 0.692–0.877); new_subject 0.178 (sd 0.054, range 0.079–0.271) across 22 subjects | vs baseline: within_subject −0.006736; new_subject +0.001654 mean subject macro_f1 | comparison of RMS contribution | `9d3dcd9` |
| 7 | 2026-10-25 | Ablation on the baseline: remove rFFT mean frequency from each channel | within_subject 0.797 (sd 0.048, range 0.703–0.881); new_subject 0.178 (sd 0.052, range 0.065–0.261) across 22 subjects | vs baseline: within_subject +0.002661; new_subject +0.000990 mean subject macro_f1 | comparison of mean frequency contribution | `9d3dcd9` |
| 8 | 2026-10-31 | Remove RMS from the expanded 70-feature set (60 features) | New-subject mean macro-F1 0.1776 (subject SD 0.0533; n=22); within-subject not evaluated | vs 70: +0.0021; 16/22 subjects improved | Feature-set comparison | `b23e079` |
| 9 | 2026-10-31 | Keep MAV, WL, VAR and relative MAV (40 features) | New-subject mean macro-F1 0.1722 (subject SD 0.0522; n=22); within-subject not evaluated | vs 70: −0.0033; 6/22 subjects improved | Feature-set comparison | `b23e079` |
| 10 | 2026-10-31 | Keep MAV and relative MAV (20 features) | New-subject mean macro-F1 0.1696 (subject SD 0.0482; n=22); within-subject not evaluated | vs 70: −0.0059; 9/22 subjects improved | Feature-set comparison | `b23e079` |
| 11 | 2026-11-01 | Random Forest with full feature set | Within 0.809 (SD 0.047, range 0.727–0.888); new 0.176 (SD 0.051, range 0.075–0.273) | vs #2: within +0.015; new −0.001 | Feature-set comparison | `fa65e4f` |
| 12 | 2026-11-01 | Random Forest with time feature set | Within 0.812 (SD 0.046, range 0.727–0.885); new 0.172 (SD 0.052, range 0.071–0.270) | vs #11: within +0.003; new −0.004 | Feature-set comparison | `fa65e4f` |
| 13 | 2026-11-01 | Random Forest with amplitude feature set | Within 0.807 (SD 0.044, range 0.728–0.878); new 0.170 (SD 0.048, range 0.075–0.241) | vs #12: within −0.005; new −0.002 | Feature-set comparison | `fa65e4f` |
| 14 | 2026-11-01 | LDA with baseline feature set | Within 0.716 (SD 0.047, range 0.595–0.783); new 0.190 (SD 0.053, range 0.109–0.274) | vs #2: within −0.078; new +0.013 | Classifier comparison | `fa65e4f` |
| 15 | 2026-11-01 | LDA with full feature set | Within 0.742 (SD 0.051, range 0.607–0.806); new 0.180 (SD 0.063, range 0.075–0.315) | vs #14: within +0.026; new −0.010 | Feature-set comparison | `fa65e4f` |
| 16 | 2026-11-01 | LDA with time feature set | Within 0.739 (SD 0.051, range 0.593–0.802); new 0.179 (SD 0.065, range 0.071–0.315) | vs #15: within −0.003; new −0.001 | Feature-set comparison | `fa65e4f` |
| 17 | 2026-11-01 | LDA with amplitude feature set | Within 0.720 (SD 0.052, range 0.573–0.780); new 0.169 (SD 0.066, range 0.060–0.278) | vs #16: within −0.019; new −0.010 | Feature-set comparison | `fa65e4f` |
| 18 | 2026-11-01 | SVM with baseline feature set | Within 0.757 (SD 0.053, range 0.639–0.836); new 0.181 (SD 0.060, range 0.060–0.285) | vs #2: within −0.037; new +0.004 | Classifier comparison | `fa65e4f` |
| 19 | 2026-11-01 | SVM with full feature set | Within 0.777 (SD 0.050, range 0.670–0.851); new 0.179 (SD 0.061, range 0.067–0.306) | vs #18: within +0.020; new −0.002 | Feature-set comparison | `fa65e4f` |
| 20 | 2026-11-01 | SVM with time feature set | Within 0.792 (SD 0.047, range 0.696–0.872); new 0.175 (SD 0.060, range 0.069–0.309) | vs #19: within +0.015; new −0.004 | Feature-set comparison | `fa65e4f` |
| 21 | 2026-11-01 | SVM with amplitude feature set | Within 0.798 (SD 0.046, range 0.704–0.875); new 0.162 (SD 0.058, range 0.067–0.294) | vs #20: within +0.006; new −0.013 | Feature-set comparison | `fa65e4f` |
| 22 | 2026-11-01 | k-NN (n=5) with baseline feature set | Within 0.675 (SD 0.062, range 0.543–0.754); new 0.150 (SD 0.039, range 0.077–0.219) | vs #2: within −0.119; new −0.027 | Classifier comparison | `fa65e4f` |
| 23 | 2026-11-01 | k-NN (n=5) with full feature set | Within 0.688 (SD 0.055, range 0.561–0.780); new 0.148 (SD 0.036, range 0.082–0.208) | vs #22: within +0.013; new −0.002 | Feature-set comparison | `fa65e4f` |
| 24 | 2026-11-01 | k-NN (n=5) with time feature set | Within 0.763 (SD 0.050, range 0.673–0.859); new 0.149 (SD 0.043, range 0.071–0.224) | vs #23: within +0.075; new +0.001 | Feature-set comparison | `fa65e4f` |
| 25 | 2026-11-01 | k-NN (n=5) with amplitude feature set | Within 0.775 (SD 0.051, range 0.686–0.867); new 0.142 (SD 0.043, range 0.077–0.216) | vs #24: within +0.012; new −0.007 | Feature-set comparison | `fa65e4f` |
| 26 | 2026-11-08 | Fixed 50/50 RF (time feature set) - LDA ensemble (baseline feature set) | Within 0.764 ± 0.040 (range 0.658–0.819); new 0.191 ± 0.058 (range 0.064–0.289) | vs #12: within −0.048; vs #14: new +0.001 | Ensemble comparison | `f5b35a3` |
| 27 | 2026-11-08  | MLP with 60 features to compare classifiers on the same input | Within-subject mean macro-F1 0.7185 ± 0.0521 (range 0.6025–0.8019); new-subject 0.1842 ± 0.0683 (range 0.0579–0.3386); n=22 | vs RF-60: new +0.0065; matched within-subject comparison not evaluated | Provides the reference for MLP-40 and MLP-20 | `32f03fd` |
| 28 | 2026-11-08 | MLP with 40 time-domain features | Within-subject mean macro-F1 0.7303 ± 0.0530 (range 0.6040–0.8132); new-subject 0.1818 ± 0.0669 (range 0.0628–0.3427); n=22 | vs #27: within +0.0117; new −0.0024 | Fewer features improved the within-subject mean, with a small drop on new subjects | `32f03fd` |
| 29 | 2026-11-08 | MLP with 20 amplitude features | Within-subject mean macro-F1 0.7136 ± 0.0522 (range 0.5930–0.8059); new-subject 0.1825 ± 0.0727 (range 0.0477–0.3772); n=22 | vs #28: within −0.0167; new +0.0007 | Halved the feature count with nearly unchanged mean new-subject performance, but lower within-subject performance | `32f03fd` |
| 30 | 2026-11-24 | Single final development comparison. Apply the same window-local median (3) and Savitzky-Golay (5, order 2) filters to both branches of the fixed 50/50 RF-time and LDA-baseline ensemble | New-subject, No calibration: 0.193 ± 0.059 across 22 subjects and 0.213 ± 0.018 across 5 folds. Within-subject: 0.762 ± 0.041 across 22 subjects and 0.761 ± 0.059 across 110 folds | vs #26 on identical windows and folds: new-subject +0.00183 (11/22 improved), within-subject -0.00242 (6/22 improved), paired mean subject macro-F1 | Small gain on new subjects with an even split of individual gains and losses. No weight tuning. [Metrics, predictions and paired comparisons](classifiers/mixed_5050_median_savgol_20261124/) | `1d382ff` |

Iterations 14, 18 and 22 also use #2 as the reference for the baseline feature set; #26 uses the strongest component in each mode (#12 and #14). The other comparisons use the preceding row. Results are retained for comparison, without implying a final selection.

### MLP predictions: Cohen's κ

| Features | Mode | Subject κ mean ± SD | Subject range | Pooled κ |
|---|---|---:|---:|---:|
| 20 | within-subject | 0.6880 ± 0.0578 | 0.5541–0.7874 | 0.6882 |
| 20 | new-subject | 0.1440 ± 0.0753 | −0.0165–0.3375 | 0.1431 |
| 40 | within-subject | 0.7068 ± 0.0584 | 0.5702–0.7940 | 0.7063 |
| 40 | new-subject | 0.1456 ± 0.0682 | 0.0074–0.2955 | 0.1430 |
| 60 | within-subject | 0.6935 ± 0.0573 | 0.5661–0.7821 | 0.6938 |
| 60 | new-subject | 0.1472 ± 0.0703 | −0.0123–0.2914 | 0.1449 |

The historical runner at `32f03fd` defines a 64-unit MLP with dropout 0.2,
balanced cross-entropy and Adam (learning rate 0.001); its defaults are seed 0,
20 epochs and batch size 256.
For figures generated directly from the archived CSVs, their source hashes,
and the comparison with the original figures, see [MLP figure audit](MLP_verified/README.md).
The [development evidence archive](audit_20261119/README.md) covers #8–#29 and the smoothing replay.

### Current preprocessing without signal normalization — 2026-10-28

Option 3 retains median (3) and Savitzky–Golay (5, order 2), without signal
normalization. The feature scaler remains fitted on the training fold as part
of the classifier. Results are development estimates; SD is the sample standard
deviation.

| Recipe | Within-subject macro-F1, mean ± SD across subjects | New-subject macro-F1, mean ± SD across subjects | New-subject macro-F1, mean ± SD across 5 folds | Archive |
|---|---:|---:|---:|---|
| Median (3) + Savitzky–Golay (5, 2), no normalization | 0.793 ± 0.049 | 0.177 ± 0.053 | 0.191 ± 0.012 | [Development replay](Preprocessing/no_normalization_audit_20261119/) |

The smoothing run reported one out-of-fold prediction per development window,
with split assignments and input/source hashes checked. Hold-out reads were not
instrumented and no hold-out evaluation was performed. 

### Feature-set results - 2026-10-31

All feature sets used identical subject-grouped development splits. Results give equal weight to each of the 22 development subjects.

| Feature set | Count | New subjects: Mean subject macro-F1 ± SD  | Difference vs 70 features |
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


## Decision log — the choices behind the numbers

| Pipeline module | Option chosen | Alternative(s) considered | Why this one (one sentence) | Iteration | Revised later? |
|---|---|---|---|---|---|
| 1. Data loading | DB1 E1; S1–S22; restimulus/rerepetition; rest excluded | Historical all-27 scope (invalid) | Reserve S23–S27 for final new-subject inference | 2 | Yes: corrected subject scope |
| 2. Preprocessing |  |  |  |  |  |
| 3. Feature extraction |  |  |  |  |
| 4. Feature selection |  |  |  |  |  |
| 5. Classification, incl. `imbalance` | seed 0 |  |  | |  |
| 6. Inference |  | |  |  | |
| 7. Reporting |  | |  |  |  |

## Revisions — the ones that went backwards

| # | The downstream result that triggered it | Which earlier decision it indicted | What you changed | What happened to the metric |
|---|---|---|---|---|
| 1 | Hold-out protocol revealed S23–S27 in historical training/CV | All-27 baseline scope | Reran the supplied pipeline on S1–S22 and regenerated development folds | New-subject · No calibration, mean across 22 subjects 0.177; not directly comparable with the invalid all-27 result |
| 2 | Test repetitions contributed to normalization in #3–#5 | Fit per-subject statistics before splitting repetitions | Refit normalization on training repetitions for within-subject CV. Retained the original new-subject results as offline Whole session | Corrected within-subject macro-F1 across 22 subjects was 0.771 ± 0.052 for [z-score](Preprocessing/fold_safe_20261028/zscore/within_subject/report.md) and 0.761 ± 0.053 for [smoothing with z-score](Preprocessing/smooth_20261028/median_savgol_zscore/within_subject/report.md) |

## Who did what

| Iteration | Who | Modules / tasks owned | Reviewed by |
|---|---|---|---|
| 1 | Pietro | Ran the supplied baseline and recorded its results | Invalid |
| 2 | Pietro | Executed the existing runner; verified hold-out guards and artifacts; updated results and baseline decisions | Full team |
| 3 | Hannah | Added pre-processing methods | Within-subject leakage. New-subject Whole session |
| 4 | Hannah | Added pre-processing methods | Within-subject leakage. New-subject Whole session |
| 5 | Hannah | Added pre-processing methods | Within-subject leakage. New-subject Whole session |
| 6 | Pietro | Ablation study without RMS  | Full team |
| 7 | Pietro | Ablation study without rFFT  | Full team |
| 8->10 | Thomas | Feature extraction  | Full team |
| 11->26 | Pietro | Explored different classifiers | Full team |
| 27->29 | Thomas | Implemented the feature-based MLP | Full team |





## Final numbers

| | Value | Under what split |
|---|---|---|
| Primary metric, development baseline (mean + spread) |  | 5-fold GroupKFold on S1–S22 subjects |
| Secondary metrics, development baseline | | Same subject folds |
| Held-out set — scored once, never tuned against |  |  |
| Supplied baseline, same harness | Within-subject 0.794 ± 0.048; new-subject 0.177 ± 0.055 (subject spread) | Corrected S1–S22 scope |
| Configurations evaluated in the replacement run |  |  |
| How option comparison was kept separate from final reporting |  |  |
