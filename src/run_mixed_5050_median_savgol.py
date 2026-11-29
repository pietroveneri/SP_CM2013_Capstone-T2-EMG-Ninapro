"""One fixed 50/50 RF-time and LDA-baseline experiment with median/Savitzky-Golay filtering."""
import json
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import auc, roc_curve

from classifiers import MODELS
from development_folds import development_folds, load_development_records
from preprocessing import filter_windows
from report import plot_classifier_results

ROOT = Path(__file__).resolve().parents[1]
PREPROCESSING = "median-savgol"


def preprocess_records(records):
    return [filter_windows(record, PREPROCESSING) for record in records]


def fold_roc_from_probabilities(y_true, probabilities, labels):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    labels = np.asarray(labels)
    if probabilities.shape != (len(y_true), len(labels)):
        raise ValueError("Probability shape does not match labels and windows")
    if len(labels) < 2 or set(y_true.tolist()) != set(labels.tolist()):
        return None

    grid = np.linspace(0, 1, 101)
    curves, areas = [], []
    for column, label in enumerate(labels):
        fpr, tpr, _ = roc_curve(y_true == label, probabilities[:, column])
        curves.append(np.interp(grid, fpr, tpr))
        areas.append(auc(fpr, tpr))
    return {"tpr": np.mean(curves, axis=0), "auc": float(np.mean(areas))}


def save_plots(results, output):
    plot_classifier_results(results, "rf_lda_sv", output)


def main():
    rf_track, lda_track = MODELS["rf"]("time_40"), MODELS["lda"]("baseline")
    records = load_development_records(rf_track, ROOT / "NinaPro_Mat")
    records = preprocess_records(records)
    xr, yr, subjects, repetitions = rf_track._build(records, rf_track.cfg)
    xl, yl, subjects_l, repetitions_l = lda_track._build(records, lda_track.cfg)
    for a, b in ((yr, yl), (subjects, subjects_l), (repetitions, repetitions_l)):
        if not np.array_equal(a, b):
            raise ValueError("Feature pipelines disagree on window metadata")
    if len(xr) != len(xl) or xr.shape[1] != 40 or xl.shape[1] != 50:
        raise ValueError("Unexpected window count or feature dimensions")
    labels = np.asarray(rf_track.meta.classes)

    def run_fold(train, test):
        models = []
        for track, cfg, X in ((rf_track, rf_track.cfg, xr), (lda_track, lda_track.cfg, xl)):
            selector = track.select_features(X[train], yr[train], cfg)
            model = clone(track._baseline(cfg)).fit(selector.transform(X[train]), yr[train])
            if set(model.classes_) != set(labels):
                raise ValueError("Training fold does not contain all expected classes")
            probabilities = model.predict_proba(selector.transform(X[test]))
            columns = [np.flatnonzero(model.classes_ == label)[0] for label in labels]
            models.append(probabilities[:, columns])
        probabilities = (models[0] + models[1]) / 2
        return labels[np.argmax(probabilities, axis=1)], probabilities

    output = {}
    reports = {}
    target = ROOT / "docs" / "classifiers" / "rf_lda_sv"
    target.mkdir(parents=True, exist_ok=True)
    for mode, splits in development_folds(subjects, repetitions).items():
        predictions = np.empty(len(yr), dtype=object)
        probabilities = np.empty((len(yr), len(labels)), dtype=float)
        fold_ids = np.full(len(yr), -1, dtype=int)
        roc_folds = []
        for fold, (train, test) in enumerate(splits):
            grouping = subjects if mode == "new_subject" else repetitions
            if set(grouping[train]) & set(grouping[test]) or np.any(fold_ids[test] != -1):
                raise ValueError("Overlapping train/test groups or repeated test window")
            predictions[test], probabilities[test] = run_fold(train, test)
            fold_ids[test] = fold
            roc_folds.append(fold_roc_from_probabilities(yr[test], probabilities[test], labels))
            print(f"{mode}: fold {fold + 1}/{len(splits)}", flush=True)
        if np.any(fold_ids < 0):
            raise ValueError("Some windows were not evaluated")
        report = rf_track._make_report(yr, predictions, groups=subjects, folds=fold_ids,
                                       n_groups=22, **({"split_unit": "repetition (within subject)", "group_unit": "subject"} if mode == "within_subject" else {}))
        report["roc_folds"] = roc_folds
        reports[mode] = report
        output[mode] = {"summary": report["summary"], "macro_f1": report["macro_f1"]}
        np.savez_compressed(target / f"{mode}_predictions.npz", y=yr, prediction=predictions.astype(str),
                            probabilities=probabilities, classes=labels, subject=subjects,
                            repetition=repetitions, fold=fold_ids)
    (target / "summary.json").write_text(json.dumps(output, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist()), encoding="utf-8")
    save_plots(reports, target)
    print(json.dumps(output, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist()))
    print(f"Saved results and plots to {target}")


if __name__ == "__main__":
    main()
