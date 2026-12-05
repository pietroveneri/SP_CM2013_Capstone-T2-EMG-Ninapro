# CM2013 Capstone — EMG Gesture Recognition with Ninapro DB1

Team project for CM2013 Biomedical Signal Processing & Data Analytics.

The project investigates hand-gesture classification using the Ninapro DB1 surface-EMG dataset, with particular attention to the difference between within-subject and new-subject generalization.

**Iteration #31 is the final frozen pipeline.** Each 200 ms window passes through a 3-sample median filter and a 5-sample, order-2 Savitzky–Golay filter on each channel. A Random Forest with 40 time-domain features (RF-40) and shrinkage LDA with 50 baseline features (LDA-50) each predict class probabilities. The ensemble averages them with equal weights and selects the most probable gesture.

The [official experimental log](docs/RESULTS_revised.md) contains the reviewed decisions and final results. The [chronological working log](docs/RESULTS.md) records each iteration as it happened.

## Setup and data

The archived development runs used 64-bit CPython 3.13.2 on Windows. Run these setup commands from the repository root in PowerShell.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python src/emg_ninapro.py --download-development
```

The download reuses cached E1 files and fills in missing development subjects
under `NinaPro_Mat/`. You can also supply the `S*_A1_E1.mat` files there yourself.
Run `python src/emg_ninapro.py` for an offline synthetic smoke test. See
[data layout](data/README.md).

## Reproduce iteration #31

Run the following commands from the repository root with the environment above active. The frozen recipe is recorded at `a6adbbff732e26202b7fcd138338cffa0353ad1e`. Revision `3939fe627703922a4c881789ea2847ba614f0e82` contains the verification and submission wrapper used below. [Expected-score registration](EXPECTED_SCORE.md)

**Verify the archived new-subject predictions.** The wrapper refits #31 on the training subjects of each of the five S1–S22 folds, with no calibration on the test subjects. It writes temporary CSVs and compares the subject, epoch and predicted gesture with the development archive.

```shell
python src/smoke_pipeline_31.py --all-folds
```

A successful run ends with `Matched 60,182/60,182 CSV labels across 5 new-subject folds.` For a shorter check, `python src/smoke_pipeline_31.py` verifies the 11,263 windows in fold 0.

**Reproduce both development evaluations.** This command runs the smoothed ensemble on S1–S22 using both the new-subject and within-subject splits.

```shell
python src/run_mixed_5050_median_savgol.py
```

This command rewrites the prediction arrays, `summary.json` and plots in the [#31 development archive](docs/classifiers/rf_lda_sv/). To verify the original archive, run the CSV comparison above before rebuilding it.

## Final evaluation

The team trained the frozen model on S1–S22 and used the following command for the one-time export on S23–S27. [Course hold-out protocol](https://github.com/farhad-abtahi/CM2013/blob/main/tracks/HOLDOUT_EVALUATION.md)

```shell
python src/smoke_pipeline_31.py --submit
```

The export writes `predictions.csv` in the repository root and stops if that file already exists. It reads S23–S27 from `data/holdout/`, downloading missing recordings if needed. The team scored the final CSV with `score_submission()`, which matches each prediction to its true gesture by `(record, epoch)`. That same CSV accompanies the report as a separate file.

The registered development macro-F1 was **0.21255 ± 0.01784** across five new-subject folds (mean ± sample SD). On the final hold-out, pooled macro-F1 was **0.27021** across 15,015 windows. Mean subject macro-F1 was **0.26163 ± 0.11639** across the five subjects. [Final numbers](docs/RESULTS_revised.md#final-numbers-fill-in-once-at-the-end)

## Classical experiments

Use `python src/classifiers.py` for RF, shrinkage LDA, RBF SVM or 5-NN. Select
one model (`rf`, `lda`, `svm`, `knn`), one feature set and, optionally, a filter.
The feature set applies to all ten channels.

| `--features` | Columns | Per-channel features |
| --- | ---: | --- |
| `baseline` | 50 | MAV, RMS, waveform length, variance and rFFT centroid |
| `full_70` | 70 | MAV, waveform length, variance, relative MAV, mean frequency, median frequency and RMS |
| `full_60` | 60 | Expanded set with RMS removed |
| `time_40` | 40 | MAV, waveform length, variance and relative MAV |
| `amplitude_20` | 20 | MAV and relative MAV |

To reproduce the supplied RF-50 baseline, the smoothed RF-50 comparison and the smoothed RF-40 component (iteration #30) on the same development splits, run

```shell
python src/classifiers.py --model rf --features baseline
python src/classifiers.py --model rf --features baseline --preprocessing median-savgol
python src/classifiers.py --model rf --features time_40 --preprocessing median-savgol
```

The default preprocessing is `none`. All runs use the archived five subject folds
and five repetition folds per subject. Feature scaling is fitted on the training
windows of each fold. Each run writes indexed predictions, per-subject and
per-fold scores, plots and run metadata to
`outputs/<model>_<features>_<preprocessing>/`. To repeat a run, supply a fresh
`--output-dir`. For the full option list, use `python src/classifiers.py --help`.

The filter recipes are in [preprocessing.py](src/preprocessing.py), the feature
definitions are in [features.py](src/features.py), and model defaults are in
[classifiers.py](src/classifiers.py). The [preprocessing notes](docs/FOLD_SAFE_PREPROCESSING.md)
map the old option numbers to the CLI and document the historical normalization runs.

### Reproduce a specific analysis

| Task | Command from the repository root |
| --- | --- |
| Compare RF feature sets on archived new-subject folds and compute permutation importance | `python src/compare_feature_sets.py` |
| Compare a baseline feature ablation against the saved subject scores | `python src/compare_baseline_ablation.py noRMS` or `python src/compare_baseline_ablation.py norFFT` |
| Reproduce the unfiltered 50/50 RF-40 and LDA-50 ensemble (iteration #26) | `python src/run_mixed_5050.py` |
| Inspect feature distributions before and after smoothing | `python src/compare_preprocessing.py` |
| Recompute the expanded feature figures | `python src/visualize_features.py` |
| Verify the archived classifier, ensemble, MLP and smoothing predictions | `python src/audit/verify_replay.py` |
| Verify the two archived fold-fitted z-score runs | `python src/audit/verify_preprocessing.py` |

The [audit guide](docs/audit_20261119/README.md) includes commands for replaying
the full historical classifier grid and checking its outputs.

### Envelope CNN and feature MLP

With the project environment active, install the optional dependencies and choose a neural-network input. For the envelope CNN, run

```shell
python -m pip install -r requirements-cnn.txt
python src/MLP/run_envelope_cnn.py --input envelope
```

To train the 60-feature MLP and plot that run, use the same output directory for both commands. The training command requires a fresh directory. The other MLP inputs are `40` and `20`.

```shell
python src/MLP/run_envelope_cnn.py --input 60 --output-dir outputs/mlp_60
python src/MLP/plot_envelope_cnn.py outputs/mlp_60
```

On Intel macOS, where newer PyTorch wheels are unavailable, this installs
PyTorch 2.2.2 and uses NumPy 1.x with compatible pandas, SciPy, and ContourPy
versions. Other platforms use PyTorch 2.15.0 with NumPy 2.

## Development baseline — hold-out separated

The supplied pipeline was rerun unchanged on **S1–S22** on 2026-10-22, using 60,182 windows per mode. This baseline used development subjects only.

| Evaluation mode | Mean subject macro-F1 ± sample SD | Pooled macro-F1 |
| --- | --- | --- |
| Within-subject | 0.794 ± 0.048 | 0.793 |
| New-subject · No calibration | 0.177 ± 0.055 | 0.196 |

New-subject · No calibration uses five subject folds. Macro-F1 across folds is 0.190 ± 0.016. The [run archive](docs/Baseline/baseline_20261022_holdout_separated/README.md) contains predictions, fold assignments and checks.

The historical all-27 baseline had no separate hold-out test and is invalid under the current protocol. Earlier exposure to S23–S27 remains disclosed in the results log.

## Repository structure

- `src/` contains the executable workflows and their implementations. The course adapter and DB1 loader live in `src/adapter.py` and `src/emg_ninapro.py`.
- `docs/` contains the experimental logs, original classifier logs and figures, archived development predictions, and fold definitions.
- `outputs/` holds local experiment outputs. `NinaPro_Mat/` supplies the development recordings. `data/holdout/` holds the five subjects used for the final export.
- [Notes](Notes/) and [Reference](Reference/) contain course and background material. The [original code guide](Notes/Capstone%20Project%20-%20Quick%20Guide%20to%20all%20Code.pdf) describes an earlier repository layout. For current paths and commands, see [Classical experiments](#classical-experiments).

Each experiment or isolated change is developed on a short-lived branch:
```
git switch main
git pull
git switch -c experiment/normalization
```
After completing the experiment:
```
git add .
git commit -m "Add per-channel normalization"
git push -u origin experiment/normalization
```
Then open a Pull Request into main.

## Experiments
For every experimental iteration:
1. Start from the current accepted pipeline.
2. Change one clearly defined component when possible.
3. Keep the prescribed group-aware validation.
4. Evaluate both within-subject and new-subject performance.
5. Report the metric together with its spread.
6. Add the result and decision to the [working iteration log](docs/RESULTS.md).
7. Record negative or rejected experiments as well as successful ones.
