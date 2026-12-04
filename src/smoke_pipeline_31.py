"""Verify Pipeline #31 on development folds or export the final submission."""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import f1_score

from classifiers import MODELS
from development_folds import development_folds, load_development_records
from emg_ninapro import EMGNinaproTrack
from run_mixed_5050_median_savgol import ROOT, preprocess_records


class SmokeTrack(EMGNinaproTrack):
    def infer(self, model, rec, cfg=None, allow_cfg_mismatch=False):
        # Exercise the submission path with only the test window signals available.
        blind = replace(rec, labels=np.empty(0, dtype=str), meta={})
        filtered, = preprocess_records([blind])
        labels = np.asarray(self.meta.classes)
        probabilities = []
        for track, fitted in model:
            features, _, _ = track.extract_features(filtered, fitted.cfg)
            np.testing.assert_array_equal(fitted.classes_, labels)
            probabilities.append(fitted.predict_proba(features))
        combined = np.mean(probabilities, axis=0)
        np.testing.assert_allclose(combined.sum(axis=1), 1.0)
        return labels[combined.argmax(axis=1)]


def fit_ensemble(records):
    training = preprocess_records(records)
    components = (MODELS["rf"]("time_40"), MODELS["lda"]("baseline"))
    return [(component, component.train_baseline(training)) for component in components]


def verify_fold(track, records, archive, fold, train, test):
    np.testing.assert_array_equal(test, np.flatnonzero(archive["fold"] == fold))
    expected = archive["prediction"][test]
    subjects = archive["subject"]
    train_subjects = set(subjects[train])
    test_subjects = set(subjects[test])
    if train_subjects & test_subjects:
        raise ValueError("Development train and test subjects overlap")
    model = fit_ensemble([r for r in records if r.group in train_subjects])
    testing = [r for r in records if r.group in test_subjects]

    with TemporaryDirectory() as directory:
        path = Path(directory) / "smoke.csv"
        track.write_submission(testing, path, model)
        with path.open(newline="") as stream:
            rows = csv.DictReader(stream)
            np.testing.assert_array_equal(rows.fieldnames, ["record", "epoch", "label"])
            predictions = []
            keys = ((r.group, i) for r in testing for i in range(len(r.epochs["emg"])))
            for row, (subject, epoch) in zip(rows, keys, strict=True):
                if (row["record"], row["epoch"]) != (subject, str(epoch)):
                    raise ValueError(f"Expected CSV row for {subject}, epoch {epoch}")
                predictions.append(row["label"])

    np.testing.assert_array_equal(predictions, expected)
    return {
        "pipeline": 31,
        "status": "passed",
        "setting": "New-subject · No calibration",
        "development_fold": fold,
        "training_subject_count": len(train_subjects),
        "training_windows": len(train),
        "test_windows_by_subject": {r.group: len(r.labels) for r in testing},
        "test_windows": len(test),
        "predictions_matching_archive": int(np.count_nonzero(expected == predictions)),
        "fold_macro_f1": f1_score(archive["y"][test], predictions, average="macro"),
    }


def verify(track, records, all_folds):
    subjects = np.concatenate([np.repeat(r.group, len(r.labels)) for r in records])
    repetitions = np.concatenate([r.meta["rep"] for r in records])
    truth = np.concatenate([r.labels for r in records])
    folds = development_folds(subjects, repetitions)["new_subject"]
    with np.load(ROOT / "docs/classifiers/rf_lda_sv/new_subject_predictions.npz") as archive:
        np.testing.assert_array_equal(subjects, archive["subject"])
        np.testing.assert_array_equal(repetitions, archive["repetition"])
        np.testing.assert_array_equal(truth, archive["y"])
        total = 0
        for fold, (train, test) in enumerate(folds if all_folds else folds[:1]):
            result = verify_fold(track, records, archive, fold, train, test)
            print(json.dumps(result, indent=2), flush=True)
            total += result["predictions_matching_archive"]
    if all_folds:
        if total != len(truth) or total != 60_182:
            raise ValueError(f"Expected 60,182 matching development windows, got {total:,}")
        print(f"Matched {total:,}/{len(truth):,} CSV labels across {len(folds)} new-subject folds.")


def submit(track, records):
    target = ROOT / "predictions.csv"
    if target.exists():
        raise FileExistsError(target)
    model = fit_ensemble(records)
    data = ROOT / "data/holdout"
    track.download_holdout(data)
    testing = track.load(data, exercise="E1", include_holdout=True)
    if sorted(r.group for r in testing) != sorted(track.meta.holdout_ids):
        raise ValueError("Expected one E1 recording per hold-out subject (S23–S27)")
    with TemporaryDirectory(dir=target.parent) as directory:
        csv_path = Path(directory) / target.name
        track.write_submission(testing, csv_path, model)
        # Publish only a complete CSV and never overwrite an existing submission.
        target.hardlink_to(csv_path)
    print(f"Wrote {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all-folds", action="store_true", help="verify all five development folds (default: fold 0)")
    mode.add_argument("--submit", action="store_true", help="train on S1–S22 and export predictions.csv for S23–S27")
    args = parser.parse_args()
    track = SmokeTrack()
    records = load_development_records(track, ROOT / "NinaPro_Mat")
    if args.submit:
        submit(track, records)
    else:
        verify(track, records, args.all_folds)


if __name__ == "__main__":
    main()
