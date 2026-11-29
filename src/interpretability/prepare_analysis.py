"""Compute grouped permutation importance on the archived S1–S22 development folds."""
import argparse
import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed, parallel_config
from sklearn.base import clone

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from classifiers import MODELS, file_hash
from development_folds import BASELINE, development_folds, load_development_records
from features import FEATURE_SETS
from run_mixed_5050_median_savgol import preprocess_records

ROOT = SRC.parent
DEFAULT_OUTPUT = ROOT / "outputs" / "interpretability"
BASE_FAMILIES = ("MAV", "RMS", "WL", "VAR", "rFFT centroid")
FAMILIES = (*BASE_FAMILIES, "relative_MAV")
CHANNELS = tuple(f"Ch {i}" for i in range(1, 11))
LABELS = np.array([f"g{i:02d}" for i in range(1, 13)])


@dataclass
class Branch:
    track: object
    features: np.ndarray
    families: tuple


def build_features(data):
    tracks = [MODELS["rf"]("baseline"), MODELS["rf"]("time_40"), MODELS["lda"]("baseline")]
    records = load_development_records(tracks[0], data)
    for record in records:
        if "rep" not in record.meta or len(record.meta["rep"]) != len(record.labels):
            raise ValueError(f"{record.group}: missing or misaligned repetition IDs")
    filtered = preprocess_records(records)
    branches = []
    reference = None
    for track, recs, families in zip(tracks, [records, filtered, filtered],
                                     [BASE_FAMILIES, FEATURE_SETS["time_40"], BASE_FAMILIES]):
        X, y, subjects, reps = track._build(recs, track.cfg)
        if X.shape != (len(y), 10 * len(families)) or not np.isfinite(X).all():
            raise ValueError(f"Invalid {track.feature_set} feature matrix")
        if reference is None:
            reference = y, subjects, reps
        else:
            for actual, expected in zip((y, subjects, reps), reference):
                np.testing.assert_array_equal(actual, expected)
        branches.append(Branch(track, X, families))
    return branches, reference


def archived_predictions(mode, y, subjects, reps, splits):
    rows = pd.read_csv(BASELINE / mode / "predictions.csv").sort_values("source_window")
    folds = np.full(len(y), -1)
    for fold, (_, test) in enumerate(splits):
        folds[test] = fold
    for column, expected in [("source_window", np.arange(len(y))), ("fold", folds),
                             ("y_true", y), ("subject", subjects), ("repetition", reps)]:
        np.testing.assert_array_equal(rows[column].to_numpy(), expected, err_msg=column)
    if not rows.y_pred.isin(LABELS).all():
        raise ValueError("Unexpected baseline gesture label")
    return rows.y_pred.to_numpy()


def group_columns(families, group):
    if group in CHANNELS:
        channel = CHANNELS.index(group)
        return np.arange(channel * len(families), (channel + 1) * len(families))
    return np.flatnonzero(np.tile(families, 10) == group)


def subject_confusions(subject_codes, truth_codes, predictions, n_subjects):
    codes = (subject_codes * 12 + truth_codes) * 12 + predictions
    return np.bincount(codes, minlength=n_subjects * 144).reshape(n_subjects, 12, 12)


def evaluate_fold(branches, train, test, y, subjects, repeats, seed):
    names, subject_codes = np.unique(subjects[test], return_inverse=True)
    truth = np.searchsorted(LABELS, y[test])
    rng = np.random.default_rng(seed)
    donors = np.tile(np.arange(len(test)), (repeats, 1))
    for draw in donors:
        for subject in range(len(names)):
            rows = np.flatnonzero(subject_codes == subject)
            draw[rows] = rng.permutation(rows)

    results = {}
    for model, members in [("Baseline", branches[:1]), ("Iteration 31", branches[1:])]:
        fitted = []
        for branch in members:
            X = branch.features
            track = branch.track
            selector = track.select_features(X[train], y[train], track.cfg)
            clf = clone(track._baseline(track.cfg)).fit(selector.transform(X[train]), y[train])
            if set(clf.classes_) != set(LABELS):
                raise ValueError("Missing training classes")
            order = pd.Index(clf.classes_).get_indexer(LABELS)
            X_test = X[test]
            clean = clf.predict_proba(selector.transform(X_test))[:, order]
            fitted.append((branch.families, X_test, selector, clf, order, clean))
        prediction = np.argmax(sum(item[-1] for item in fitted), axis=1)
        counts = {}
        for group in (*FAMILIES, *CHANNELS):
            if not any(len(group_columns(item[0], group)) for item in fitted):
                continue
            matrices = []
            for draw in donors:
                probs = None
                for families, X_test, selector, clf, order, clean in fitted:
                    columns = group_columns(families, group)
                    scores = clean
                    if len(columns):
                        perturbed = X_test.copy()
                        perturbed[:, columns] = X_test[np.ix_(draw, columns)]
                        scores = clf.predict_proba(selector.transform(perturbed))[:, order]
                    probs = scores if probs is None else probs + scores
                matrices.append(subject_confusions(subject_codes, truth, probs.argmax(axis=1), len(names)))
            counts[group] = np.stack(matrices)
        results[model] = prediction, counts
    return names, results


def macro_f1(cm):
    denominator = cm.sum(axis=-1) + cm.sum(axis=-2)
    return (2 * cm.diagonal(axis1=-2, axis2=-1) / denominator).mean(axis=-1)


def summarise(mode, splits, results, y, subjects, archive):
    rows, families, channels = [], [], []
    refit_mismatches = 0
    subject_ids, subject_codes = np.unique(subjects, return_inverse=True)
    truth = np.searchsorted(LABELS, y)
    for model in ("Baseline", "Iteration 31"):
        prediction = np.full(len(y), -1)
        pooled = {}
        for (_, test), (names, fold) in zip(splits, results, strict=True):
            prediction[test], matrices = fold[model]
            indices = np.searchsorted(subject_ids, names)
            for group, cm in matrices.items():
                if group not in pooled:
                    pooled[group] = np.zeros((len(cm), len(subject_ids), 12, 12), dtype=int)
                pooled[group][:, indices] += cm
        if (prediction < 0).any():
            raise ValueError("Incomplete out-of-fold coverage")
        clean = subject_confusions(subject_codes, truth, prediction, len(subject_ids))
        support = clean.sum(axis=-1)
        if (support == 0).any():
            raise ValueError("Undefined gesture recall for a development subject")
        for group, cm in pooled.items():
            if not np.all(cm.sum(axis=-1) == support):
                raise ValueError("Permutation changed gesture support")
            if group in FAMILIES:
                drops = macro_f1(clean) - macro_f1(cm)
                for i, subject in enumerate(subject_ids):
                    families.append((mode, model, group, subject, drops[:, i].mean()))
            else:
                drops = (clean.diagonal(axis1=-2, axis2=-1) - cm.diagonal(axis1=-2, axis2=-1)) / support
                for label, value in zip(LABELS, drops.mean(axis=(0, 1))):
                    channels.append((mode, model, group, label, value))
        if model == "Baseline":
            refit_mismatches = int(np.sum(LABELS[prediction] != archive))
        predicted_labels = archive if model == "Baseline" else LABELS[prediction]
        rows.append(predicted_labels)
    fold_ids = np.full(len(y), -1)
    for fold_id, (_, test) in enumerate(splits):
        fold_ids[test] = fold_id
    predictions = pd.DataFrame({"source_window": np.arange(len(y)), "subject": subjects,
                                "fold": fold_ids, "gesture": y, "Baseline": rows[0],
                                "Iteration 31": rows[1]})
    return predictions, families, channels, refit_mismatches


def run(branches, metadata, output, repeats, jobs, seed):
    y, subjects, reps = metadata
    if set(y) != set(LABELS):
        raise ValueError("Expected gestures g01–g12")
    splits_by_mode = development_folds(subjects, reps)
    settings = {"permutation_seed": seed, "repeats": repeats, "windows_per_mode": len(y),
                "tracks": [{"model": type(b.track).__name__, "features": b.track.feature_set,
                            "config": dict(b.track.cfg)} for b in branches]}
    print(json.dumps(settings, indent=2), flush=True)
    family_rows, channel_rows, mismatch = [], [], {}
    output.mkdir(parents=True, exist_ok=True)
    for index, (mode, splits) in enumerate(splits_by_mode.items()):
        archived = archived_predictions(mode, y, subjects, reps, splits)
        with parallel_config(backend="loky", inner_max_num_threads=1):
            results = Parallel(n_jobs=jobs, verbose=5)(
                delayed(evaluate_fold)(branches, train, test, y, subjects, repeats, [seed, index, fold])
                for fold, (train, test) in enumerate(splits))
        preds, family, channel, mismatch[mode] = summarise(mode, splits, results, y, subjects, archived)
        preds["repetition"] = reps
        preds.to_csv(output / f"{mode}_oof.csv.gz", index=False)
        family_rows.extend(family)
        channel_rows.extend(channel)
    pd.DataFrame(family_rows, columns=["mode", "model", "family", "subject", "drop"]).to_csv(
        output / "family_importance.csv", index=False)
    pd.DataFrame(channel_rows, columns=["mode", "model", "channel", "gesture", "drop"]).to_csv(
        output / "channel_importance.csv", index=False)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    info = {"git_head": git.stdout.strip(), "folds_sha256": file_hash(BASELINE / "folds.json"),
            **settings,
            "baseline_refit_disagreements_with_archive": mismatch,
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__}
    (output / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "NinaPro_Mat")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent development folds")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.repeats < 1 or args.jobs < 1 or args.seed < 0:
        parser.error("repeats and jobs must be positive, and seed non-negative")
    branches, metadata = build_features(args.data)
    run(branches, metadata, args.output, args.repeats, args.jobs, args.seed)


if __name__ == "__main__":
    main()
