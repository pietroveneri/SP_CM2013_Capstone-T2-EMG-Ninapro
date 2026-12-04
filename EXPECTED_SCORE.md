# Expected hold-out score — EMG Ninapro DB1


| Required field | Value |
| --- | --- |
| Evaluation mode | new-subject - no calibration|
| Development subjects | S1–S22 only |
| Hold-out subjects | S23–S27 |
| Metric | macro-F1 |
| CV mean ± sample SD across folds | 0.21255 ± 0.01784 |
| Split unit | subject |
| Number of CV folds | 5 |
| Frozen final-model commit | 	`a6adbbff732e26202b7fcd138338cffa0353ad1e` (pipeline source revision used for the freeze) |

Complete and commit this file after freezing the final pipeline and before final hold-out access. Keep the existing per-subject spread separate from the required across-fold statistic.

After registration, download into `data/holdout`, load with `include_holdout=True`, and write `predictions.csv` once using the frozen model. Do not score the hold-out or update the model afterwards.
