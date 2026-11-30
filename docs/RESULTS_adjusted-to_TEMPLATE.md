# Results log — `EMG NinaPro`, `T2`

**Track:** `emg_ninapro` ·
**Split unit:** subject for new-subject evaluation; repetition within subject for within-subject evaluation ·
**Primary metric:** macro-F1 ·
**Evaluation modes:** within-subject + new-subject

## Hold-out protocol

The replacement development protocol uses **S1–S22**. Subjects **S23–S27** remain reserved for final new-subject evaluation and have not been scored as part of the development iterations. The earlier all-27-subject baseline included the subjects that later became the hold-out, so it is invalid under the current protocol and is retained only as historical provenance.

**Development subjects:** 22 · **Classes:** g01–g12; rest excluded · **Windows:** 60,182 per mode.

**CV:** 5 repetition folds per subject (110 within-subject fits); 5 subject folds for new-subject, not LOSO. The iteration table reports subject-weighted macro-F1 means and sample SD across 22 subjects unless stated otherwise.

**Primary metric:** macro-F1 · **Secondary metrics:** Cohen's κ, balanced accuracy and accuracy.

**Headline spread:** mean, sample SD and min–max across 22 development subjects. New-subject across-fold macro-F1 is reported separately where available.

## Iteration log

**November protocol clarification.** All new-subject results below use **No calibration** except iterations 3–5, which use **Whole session**. The historical normalization in iterations 3–5 used each subject's complete unlabelled recording, including future windows. In within-subject CV it also used held-out repetitions, so those three within-subject estimates have leakage. These rows are retained for provenance and are not valid replacements for fold-safe estimates.

| # | Date | What changed & why (one line) | Primary metric **with spread** | Better than previous? | If not — why it was kept | Commit |
|---|---|---|---|---|---|---|
| 1 | 2026-10-08 | Historical supplied baseline; verification on 2026-10-10 used all 27 subjects without a separate hold-out test | Invalid under current protocol | — | Provenance only; superseded | `379f1e6` |
| 2 | 2026-10-22 | Reran unchanged pipeline on S1–S22; reserve S23–S27 | Within-subject macro-F1 0.794 ± 0.048, range 0.706–0.880; new-subject macro-F1 0.177 ± 0.055, range 0.064–0.276 across 22 subjects | Not comparable: different cohort and folds | Correct subject scope; no tuning or configuration search | `8ed9ab8` |
| 3 | 2026-10-24 | Per-subject z-score, no filter | Within-subject macro-F1 0.773 ± 0.053, range 0.675–0.875; new-subject 0.242 ± 0.063, range 0.058–0.368 | Not assessed | Historical result; within-subject normalization leaked held-out repetitions | `ce1db46` |
| 4 | 2026-10-24 | Peak scaling, no centering or filter, guard 0.05 | Within-subject macro-F1 0.795 ± 0.051, range 0.697–0.879; new-subject 0.195 ± 0.056, range 0.068–0.316 | Not assessed | Historical result; normalization was not fitted inside CV folds | `ce1db46` |
| 5 | 2026-10-24 | Median 3 + Savitzky-Golay 5, order 2 + z-score | Within-subject macro-F1 0.763 ± 0.054, range 0.663–0.866; new-subject 0.244 ± 0.064, range 0.065–0.388 | Not assessed | Historical result; within-subject normalization leaked held-out repetitions | `ce1db46` |
| 6 | 2026-10-25 | Ablation: remove RMS from the baseline feature set | Within-subject 0.788 ± 0.051; new-subject 0.178 ± 0.054 | Within: −0.006736; new: +0.001654 vs baseline | Small change kept as an RMS ablation | `9d3dcd9` |
| 7 | 2026-10-25 | Ablation: remove rFFT mean frequency from the baseline feature set | Within-subject 0.797 ± 0.048; new-subject 0.178 ± 0.052 | Within: +0.002661; new: +0.000990 vs baseline | Small change kept as an rFFT ablation | `9d3dcd9` |
| 8 | 2026-10-31 | Remove RMS from the expanded 70-feature set, producing 60 features | New-subject 0.1776 ± 0.0533; within-subject not evaluated | +0.0021 vs 70 features; 16/22 subjects improved | Kept for feature-set comparison | `b23e079` |
| 9 | 2026-10-31 | Keep MAV, WL, VAR and relative MAV, 40 features | New-subject 0.1722 ± 0.0522 | −0.0033 vs 70 features; 6/22 subjects improved | Kept for feature-set comparison | `b23e079` |
| 10 | 2026-10-31 | Keep MAV and relative MAV, 20 features | New-subject 0.1696 ± 0.0482 | −0.0059 vs 70 features; 9/22 subjects improved | Kept for feature-set comparison | `b23e079` |
| 11 | 2026-11-01 | Random Forest with full feature set | Within-subject 0.809 ± 0.047, range 0.727–0.888; new-subject 0.176 ± 0.051, range 0.075–0.273 | Within +0.015 vs #2; new −0.001 | Full feature-set classifier comparison | `fa65e4f` |
| 12 | 2026-11-01 | Random Forest with 40 time-domain features | Within-subject 0.812 ± 0.046, range 0.727–0.885; new-subject 0.172 ± 0.052, range 0.071–0.270 | Within +0.003 vs #11; new −0.004 | Strongest within-subject RF result; kept for comparison | `fa65e4f` |
| 13 | 2026-11-01 | Random Forest with 20 amplitude features | Within-subject 0.807 ± 0.044, range 0.728–0.878; new-subject 0.170 ± 0.048, range 0.075–0.241 | Within −0.005 vs #12; new −0.002 | Smaller feature-set comparison | `fa65e4f` |
| 14 | 2026-11-01 | LDA with baseline 50-feature set | Within-subject 0.716 ± 0.047, range 0.595–0.783; new-subject 0.190 ± 0.053, range 0.109–0.274 | Within −0.078 vs #2; new +0.013 | Strongest new-subject result; kept for ensemble comparison | `fa65e4f` |
| 15 | 2026-11-01 | LDA with full 70-feature set | Within-subject 0.742 ± 0.051; new-subject 0.180 ± 0.063 | Within +0.026 vs #14; new −0.010 | Feature-set comparison | `fa65e4f` |
| 16 | 2026-11-01 | LDA with 40 time-domain features | Within-subject 0.739 ± 0.051; new-subject 0.179 ± 0.065 | Within −0.003 vs #15; new −0.003 | Feature-set comparison | `fa65e4f` |
| 17 | 2026-11-01 | LDA with 20 amplitude features | Within-subject 0.720 ± 0.052; new-subject 0.169 ± 0.066 | Within −0.019 vs #16; new −0.010 | Feature-set comparison | `fa65e4f` |
| 18 | 2026-11-01 | SVM with baseline 50-feature set | Within-subject 0.757 ± 0.053; new-subject 0.181 ± 0.060 | Within −0.037 vs #2; new +0.004 | Classifier comparison | `fa65e4f` |
| 19 | 2026-11-01 | SVM with full 70-feature set | Within-subject 0.777 ± 0.050; new-subject 0.179 ± 0.061 | Within +0.020 vs #18; new −0.002 | Feature-set comparison | `fa65e4f` |
| 20 | 2026-11-01 | SVM with 40 time-domain features | Within-subject 0.792 ± 0.047; new-subject 0.175 ± 0.060 | Within +0.015 vs #19; new −0.004 | Feature-set comparison | `fa65e4f` |
| 21 | 2026-11-01 | SVM with 20 amplitude features | Within-subject 0.798 ± 0.046; new-subject 0.162 ± 0.058 | Within +0.006 vs #20; new −0.013 | Feature-set comparison | `fa65e4f` |
| 22 | 2026-11-01 | 5-NN with baseline 50-feature set | Within-subject 0.675 ± 0.062; new-subject 0.150 ± 0.039 | Within −0.119 vs #2; new −0.027 | Classifier comparison | `fa65e4f` |
| 23 | 2026-11-01 | 5-NN with full 70-feature set | Within-subject 0.688 ± 0.055; new-subject 0.148 ± 0.036 | Within +0.013 vs #22; new −0.002 | Feature-set comparison | `fa65e4f` |
| 24 | 2026-11-01 | 5-NN with 40 time-domain features | Within-subject 0.763 ± 0.050; new-subject 0.149 ± 0.043 | Within +0.075 vs #23; new +0.001 | Feature-set comparison | `fa65e4f` |
| 25 | 2026-11-01 | 5-NN with 20 amplitude features | Within-subject 0.775 ± 0.051; new-subject 0.142 ± 0.043 | Within +0.012 vs #24; new −0.007 | Feature-set comparison | `fa65e4f` |
| 26 | 2026-11-08 | Fixed 50/50 RF-time and LDA-baseline ensemble | Within-subject 0.764 ± 0.040, range 0.658–0.819; new-subject 0.191 ± 0.058, range 0.064–0.289 | Within −0.048 vs #12; new +0.001 vs #14 | Ensemble comparison; strongest new-subject component was LDA | `f5b35a3` |
| 27 | 2026-11-08 | MLP with 60 features | Within-subject 0.7185 ± 0.0521, range 0.6025–0.8019; new-subject 0.1842 ± 0.0683, range 0.0579–0.3386 | New +0.0065 vs matched RF-60 reference; matched within-subject comparison not evaluated | Reference for MLP feature-count comparison | `32f03fd` |
| 28 | 2026-11-08 | MLP with 40 time-domain features | Within-subject 0.7303 ± 0.0530; new-subject 0.1818 ± 0.0669 | Within +0.0117 vs #27; new −0.0024 | Fewer features improved within-subject mean | `32f03fd` |
| 29 | 2026-11-08 | MLP with 20 amplitude features | Within-subject 0.7136 ± 0.0522; new-subject 0.1825 ± 0.0727 | Within −0.0167 vs #28; new +0.0007 | Nearly unchanged new-subject mean with lower within-subject performance | `32f03fd` |
| 30 | 2026-11-24 | Random Forest with 40 time features and median 3 + Savitzky-Golay 5, order 2; no signal normalization | Within-subject 0.810 ± 0.047, range 0.720–0.884; new-subject 0.174 ± 0.052, range 0.068–0.265 | Within −0.002 vs #12; new +0.002 | Preprocessing comparison using the corrected no-normalization recipe | `bb8ab0f` |
| 31 | 2026-11-24 | Fixed 50/50 RF-time and LDA-baseline ensemble with median 3 + Savitzky-Golay 5, order 2; no signal normalization | Within-subject 0.762 ± 0.041, range 0.653–0.817; new-subject 0.193 ± 0.059, range 0.059–0.290 | Within −0.002 vs #26; new +0.002 | Preprocessing comparison using the corrected no-normalization recipe | `9f7c992` |

Iterations 14, 18 and 22 use iteration 2 as the baseline for the 50-feature baseline set. Iteration 26 uses the strongest classifier component in each mode: RF for within-subject and LDA for new-subject. Iterations 30 and 31 compare with iterations 12 and 26 respectively.

### MLP predictions: Cohen's κ

| Features | Mode | Subject κ mean ± SD | Subject range | Pooled κ |
|---|---|---:|---:|---:|
| 20 | within-subject | 0.6880 ± 0.0578 | 0.5541–0.7874 | 0.6882 |
| 20 | new-subject | 0.1440 ± 0.0753 | −0.0165–0.3375 | 0.1431 |
| 40 | within-subject | 0.7068 ± 0.0584 | 0.5702–0.7940 | 0.7063 |
| 40 | new-subject | 0.1456 ± 0.0682 | 0.0074–0.2955 | 0.1430 |
| 60 | within-subject | 0.6935 ± 0.0573 | 0.5661–0.7821 | 0.6938 |
| 60 | new-subject | 0.1472 ± 0.0703 | −0.0123–0.2914 | 0.1449 |

The historical MLP runner used a 64-unit network, dropout 0.2, balanced cross-entropy, Adam at learning rate 0.001, seed 0 and 20 epochs with batch size 256.

### Current preprocessing without signal normalization

The later no-normalization recipe retained Option 3's median and Savitzky-Golay filtering: median length 3, then Savitzky-Golay length 5 and polynomial order 2. It applied no per-subject/per-window signal normalization. The feature scaler remained fitted on the training fold as part of the classifier.

| Recipe | Within-subject macro-F1, mean ± SD across subjects | New-subject macro-F1, mean ± SD across subjects | New-subject macro-F1, mean ± SD across 5 folds | Archive |
|---|---:|---:|---:|---|
| Median 3 + Savitzky-Golay 5, order 2, no signal normalization | 0.793 ± 0.049 | 0.177 ± 0.053 | 0.191 ± 0.012 | [Development replay](Preprocessing/no_normalization_audit_20261119/) |

The smoothing run reported one out-of-fold prediction per development window, with split assignments and source hashes checked. Hold-out reads were not instrumented and no hold-out evaluation was performed.

### Feature-set results

All feature-set comparisons used identical subject-grouped development splits and equal weight across the 22 development subjects.

| Feature set | Count | New subjects: mean subject macro-F1 ± SD | Difference vs 70 features |
|---|---:|---:|---:|
| Full including RMS: MAV, RMS, WL, VAR, relative MAV, mean/median frequency | 70 | 0.1755 ± 0.0507 | — |
| Full excluding RMS | 60 | 0.1776 ± 0.0533 | +0.0021 |
| Time-domain: MAV, WL, VAR, relative MAV | 40 | 0.1722 ± 0.0522 | −0.0033 |
| Amplitude: MAV and relative MAV | 20 | 0.1696 ± 0.0482 | −0.0059 |

The 60-feature set exceeded the 70-feature set for 16 of 22 subjects and in all five pooled test-fold scores. It exceeded the 40-feature set in four of five pooled test-fold scores.

### Baseline provenance

- The corrected baseline used S1–S22, 60,182 windows per mode, and reserved S23–S27.
- Iteration 2: within-subject macro-F1 0.794 ± 0.048 across 22 subjects; new-subject 0.177 ± 0.055 across 22 subjects.
- New-subject across the five subject folds: macro-F1 0.190 ± 0.016.
- Complete fold and prediction checks passed; 115 fits were run; 8 existing hold-out guard tests passed; zero reserved MAT reads occurred.
- The final hold-out score is pending. `EXPECTED_SCORE.md` is explicitly a draft and is not registered.

## ⚠️ Before adding more configurations: the garden of forking paths

The development and hold-out subject groups must remain separate. The harness guards against subject overlap within a run, but it cannot prevent repeated tuning against the same development subjects from creating selection bias.

The repository records 31 numbered iterations plus additional feature-set, preprocessing, classifier and MLP comparisons. It does not record a fixed, predeclared comparison budget or an explicit untouched development set for every later experiment. Therefore, the exact number of unique configurations and the prior tuning pressure are not fully recoverable from the existing results log.

Treat small margins cautiously. Several headline differences are below the corresponding subject or fold spread. Kept configurations should be justified by simplicity, robustness or a separate ablation purpose rather than only by the highest mean.

The preprocessing stages in historical iterations 3–5 must also be distinguished from later preprocessing. Per-subject z-score normalization estimated from the complete recording or held-out repetitions is a learned/calibration stage and was leakage-prone in those runs. The later median/Savitzky-Golay recipes are fixed/stateless operations. The feature scaler in the classical runs is fitted within each training fold.

## Decision log — choices behind the numbers

| Pipeline module | Option chosen | Alternative(s) considered | Why this one (one sentence) | Iteration | Revised later? |
|---|---|---|---|---|---|
| 1. Data loading | Ninapro DB1 exercise E1; S1–S22; restimulus/rerepetition used; rest excluded | Historical all-27-subject scope | S23–S27 must remain reserved for final new-subject inference | 2 | Yes: corrected the subject scope |
| 2. Preprocessing | Final correction: fixed median 3 + Savitzky-Golay 5, order 2; no signal normalization | Z-score normalization, peak scaling, median 7, high-pass + smoothing 7, guarded average reference | The later no-normalization recipe avoids whole-recording/hold-out calibration and is directly reproducible inside each fixed window | 30–31 | Yes: iterations 3–5 used leaky whole-session normalization; later normalization was removed |
| 3. Feature extraction | Baseline 50 features, expanded feature matrix, 60/40/20 time/amplitude feature sets and MLP feature representations | Other possible representations not recorded | Ablations and feature-count comparisons separated RMS, frequency, time-domain and amplitude contributions | 6–29 | Yes: RMS and mean-frequency ablations; later feature-set reductions |
| 4. Feature selection | `select="none"` in the classical runs; 70/60/40/20-column feature families | ANOVA or learned selector | Preserved the supplied features and made each feature-count comparison explicit | 2–31 | Yes: compared 70, 60, 40 and 20 feature representations |
| 5. Classification, incl. imbalance | Supplied Random Forest (200 trees), shrinkage LDA, RBF SVM, 5-NN and later MLP | Other classifier configurations | Compared multiple families under the same folds; RF and LDA provided the strongest ensemble components in their respective modes | 11–31 | Yes: RF/LDA/SVM/5-NN/MLP and fixed ensemble comparisons |
| 6. Inference | 5 repetition folds per subject within-subject; 5 subject folds new-subject; no hold-out read | Historical all-27-subject folds | Group-aware splits prevent subject or repetition overlap in the development estimates | 2 | Yes: hold-out subject folds corrected and historical exposure disclosed |
| 7. Reporting | Macro-F1 as headline; κ, balanced accuracy and accuracy as secondary metrics; subject and pooled/fold spreads | Accuracy-only or pooled-only reporting | Macro-F1 and subject spread expose class balance and between-subject variability | 2–31 | Yes: historical results were relabelled and leakage was disclosed |

## Revisions — the ones that went backwards

| # | The downstream result that triggered it | Which earlier decision it indicted | What you changed | What happened to the metric |
|---|---|---|---|---|
| 1 | Hold-out protocol revealed that S23–S27 had been included in the historical training/CV | All-27-subject baseline scope | Reran the supplied pipeline on S1–S22 and regenerated development folds | The new-subject baseline became macro-F1 0.177 ± 0.055 across 22 subjects, not directly comparable with the invalid all-27 result |
| 2 | Test repetitions contributed to normalization in historical iterations 3–5 | Fitting per-subject statistics before splitting repetitions | Refit z-score normalization on training repetitions for within-subject CV; retained historical new-subject whole-session results only as offline evidence | Fold-safe within-subject macro-F1 was 0.771 ± 0.052 for z-score and 0.761 ± 0.053 for median/Savitzky-Golay + z-score |
| 3 | Iterations 30–31 required a preprocessing result that excluded signal normalization while preserving the Option 3 filter | Historical Option 3 code still included Z-score normalization | Added the fixed `median-savgol` recipe and applied no signal normalization; retained the feature scaler inside each training fold | RF result: 0.810 ± 0.047 within-subject and 0.174 ± 0.052 new-subject; ensemble result: 0.762 ± 0.041 within-subject and 0.193 ± 0.059 new-subject |

## Who did what

| Iteration | Who | Modules / tasks owned | Reviewed by |
|---|---|---|---|
| 1 | Pietro | Ran the supplied baseline and recorded historical results | Invalid under corrected protocol |
| 2 | Pietro | Executed corrected runner; verified hold-out guards and artifacts; updated baseline and decision records | Full team |
| 3 | Hannah | Added preprocessing including per-subject z-score | Full team; later marked as within-subject leakage/whole-session calibration |
| 4 | Hannah | Added peak scaling preprocessing | Full team; later marked as historical whole-session calibration |
| 5 | Hannah | Added median/Savitzky-Golay preprocessing with z-score | Full team; later marked as within-subject leakage/whole-session calibration |
| 6 | Pietro | Ablation removing RMS | Full team |
| 7 | Pietro | Ablation removing rFFT mean frequency | Full team |
| 8–10 | Thomas | Feature extraction and feature-set comparisons | Full team |
| 11–26 | Pietro | Classifier comparisons and fixed ensemble work | Full team |
| 27–29 | Thomas | Implemented and evaluated the feature-based MLP | Full team |
| 30 | Not separately recorded in the repository result log | Random Forest median/Savitzky-Golay preprocessing run; verify individual ownership before submission | Full team |
| 31 | Hannah | Committed the median/Savitzky-Golay ensemble runner | Full team |

## Final numbers

| | Value | Under what split |
|---|---|---|
| Primary metric, development (mean + spread) | Supplied baseline: within-subject macro-F1 0.794 ± 0.048; new-subject 0.177 ± 0.055 across 22 subjects | Repetition folds within subjects; 5 subject folds for new-subject |
| Secondary metrics (macro-F1 / balanced accuracy / per-class recall) | Baseline Cohen's κ mean 0.776 within-subject and 0.127 new-subject; balanced accuracy mean 0.793 within-subject and 0.201 new-subject | 22 development subjects |
| Held-out set — scored once, never tuned against | **Not yet scored / not registered** | S23–S27 remain reserved |
| Supplied baseline, same harness | Within-subject 0.794 ± 0.048; new-subject 0.177 ± 0.055 macro-F1 across 22 subjects | S1–S22 development cohort |
| Yardstick from the dataset card | Published Ninapro DB1 within-subject accuracy ~0.75–0.90; cross-subject has no strong published ceiling | Within-subject and new-subject are separate deployment questions |
| **Configurations compared** before settling | 31 numbered iterations plus numerous feature-set, classifier, preprocessing and MLP variants; exact unique total is not recorded | Development folds |
| How option comparison was kept separate from final reporting | There is no recorded predeclared comparison budget or explicit untouched DEV set covering every comparison. The corrected hold-out subjects were reserved before development scoring. | S23–S27; S1–S22 used for development comparisons |

*Grading: `CAPSTONE_REPORT_RUBRIC.md` (team, 30 pts) and `INDIVIDUAL_ASSESSMENT.md` (individual, 10 pts).*
