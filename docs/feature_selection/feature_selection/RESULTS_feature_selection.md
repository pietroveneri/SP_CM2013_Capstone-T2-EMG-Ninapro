## Expanded feature-set comparison

### Aim and evaluation

Four feature sets were compared to assess the contribution of RMS, frequency features, and waveform length/variance to new-subject gesture classification.

Development data comprised subjects S1–S22. The five archived subject-grouped folds were reused for every set. Each subject appeared in the test data once; all windows from a subject remained in the same split. The experiment used the original EMG envelope without additional preprocessing or normalisation, 20-sample windows and a 15-sample step, and the same random-forest configuration for all sets: seed 0, balanced class weights and no additional feature selection.

The results below supersede the earlier comparison following correction of the leakage caused by whole subjects being included in the preprocessing evaluation folds.

The primary summary is the mean of the 22 subject-level macro-F1 scores, with equal weight per subject. Subject SD describes variability between people, not uncertainty in the mean. S23–S27 remain reserved for final evaluation.

### New-subject results

| Feature set | Features per channel | Total | New Subject: Mean subject macro-F1 ± subject SD | Mean paired difference vs 70 | Subjects better / tied / worse vs 70 |
|---|---|---:|---:|---:|---:|
| Full + RMS | MAV, RMS, WL, VAR, relative MAV, mean/median frequency | 70 | 0.1751 ± 0.0525 | — | — |
| Full without RMS | MAV, WL, VAR, relative MAV, mean/median frequency | 60 | **0.1777 ± 0.0528** | **+0.0026** | **14 / 0 / 8** |
| Time-domain | MAV, WL, VAR, relative MAV | 40 | 0.1731 ± 0.0530 | −0.0020 | 9 / 0 / 13 |
| Amplitude | MAV, relative MAV | 20 | 0.1704 ± 0.0496 | −0.0047 | 8 / 0 / 14 |

Differences are in macro-F1 units: +0.0026 is approximately +0.26 percentage points. Subject comparisons use unrounded scores. The summary CSV uses the 70-feature set as its reference.

The 60-feature set exceeded the 70-feature reference in four of five pooled test-fold scores and the 40-feature set in all five. Pooled fold macro-F1 and mean subject macro-F1 are different summaries and were not treated as interchangeable.

### Interpretation

The 60-feature set achieved the highest mean subject macro-F1 while reducing dimensionality by 14.3% relative to the 70-feature reference. Its advantage was modest and not universal: 14 subjects improved, while eight performed worse.

Removing RMS increased mean subject macro-F1 by 0.0026, supporting its provisional exclusion under the tested settings. However, this small difference does not establish that RMS is generally uninformative.

Removing the frequency features from the 60-feature set reduced mean subject macro-F1 by approximately 0.0046. Further removal of WL and VAR reduced it by another 0.0027. These comparisons support retaining those feature families in the current pipeline, without establishing the separate contribution of each individual feature.

Absolute new-subject performance remained low: the highest mean subject macro-F1 was 0.1777. Feature-set refinement therefore produced a small relative improvement without resolving the cross-subject recognition problem.

### Permutation importance

Permutation importance describes the reliance of a fitted model on individual features. It does not directly establish the benefit of a feature after retraining. Correlated features can substitute for one another, and rankings vary across subject folds. The refitted feature-set comparisons therefore provide the main evidence for the provisional selection.

### Decision and next step

Provisionally select the 60-feature set and retain the 70-feature set as the full reference. Compare both using held-out repetitions within each subject before fixing the final feature set. If the intended application prioritises familiar users, within-subject results may change the choice.

These are development comparisons used for model selection, not an independent final performance estimate or a formal significance test. The five folds have overlapping training sets. Final evaluation on S23–S27 should follow only after feature and preprocessing choices have been fixed.

With the random-forest max_features="sqrt" setting, changing dimensionality also changes the number of candidate features per split. The results therefore compare feature sets under the fixed classifier configuration rather than isolating feature information alone.