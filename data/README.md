# Data

The project uses Ninapro DB1 Exercise E1: 12 finger movements, 10 surface-EMG
channels and a 100 Hz sampling rate. The 27 subjects are separated locally:

```text
NinaPro_Mat/             # relative to the repository root
├── s1/ ... s22/         # development: training, tuning and cross-validation
data/
├── holdout/
│   └── s23/ ... s27/    # one-time final evaluation
└── raw/
    ├── NinaproDB1.zip   # original source archive
    └── *.csv           # original source exports, when present
```

Use `NinaPro_Mat` as the baseline cache. `EMGNinaproTrack.load(cache_dir,
exercise="E1")` searches recursively for E1 `.mat` files, so the per-subject
folders need not be flattened. `Recording.group` uses uppercase subject IDs
(`S1`–`S27`); the reserved IDs `S23`–`S27` match `adapter.py`'s hold-out checks.

`download()` and `load()` exclude the reserved subjects by default. Develop and
evaluate both modes on S1–S22 only. Do not load the original ZIP/CSV archives for
cross-validation: they may contain all 27 subjects and are retained only as
source archives.

After freezing the pipeline and committing `EXPECTED_SCORE.md`, use
`download_holdout("data/holdout")` if recordings are missing. Load S23–S27 with
`load("data/holdout", exercise="E1", include_holdout=True)` and generate
`predictions.csv` once with `write_submission()`. The team may score that saved file once with
`score_submission()` and submit the same CSV alongside the report for the
instructor to grade. All tuning and model selection use S1–S22 and end before
the final run. Pipeline #31 has completed this evaluation. [Final results](../docs/RESULTS_revised.md#final-numbers-fill-in-once-at-the-end) · [Course protocol](https://github.com/farhad-abtahi/CM2013/blob/main/tracks/HOLDOUT_EVALUATION.md#how-a-group-produces-a-submission)

Dataset files are local and must not be committed to Git. See
[`src/emg_ninapro.py`](../src/emg_ninapro.py) for loading and
[`src/adapter.py`](../src/adapter.py) for evaluation and submission guards.
