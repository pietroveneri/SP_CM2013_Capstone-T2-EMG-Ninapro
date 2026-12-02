"""Replay development fold 0 of Pipeline #31 and print the verified result as JSON."""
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


def main():
    track = SmokeTrack()
    records = load_development_records(track, ROOT / "NinaPro_Mat")
    subjects = np.concatenate([np.repeat(r.group, len(r.labels)) for r in records])
    repetitions = np.concatenate([r.meta["rep"] for r in records])
    truth = np.concatenate([r.labels for r in records])
    train, test = development_folds(subjects, repetitions)["new_subject"][0]
    with np.load(ROOT / "docs/classifiers/rf_lda_sv/new_subject_predictions.npz") as archive:
        np.testing.assert_array_equal(subjects, archive["subject"])
        np.testing.assert_array_equal(repetitions, archive["repetition"])
        np.testing.assert_array_equal(truth, archive["y"])
        np.testing.assert_array_equal(test, np.flatnonzero(archive["fold"] == 0))
        expected = archive["prediction"][test]

    train_subjects = set(subjects[train])
    test_subjects = set(subjects[test])
    if train_subjects & test_subjects:
        raise ValueError("Development train and test subjects overlap")
    training = preprocess_records([r for r in records if r.group in train_subjects])
    testing = [r for r in records if r.group in test_subjects]
    components = (MODELS["rf"]("time_40"), MODELS["lda"]("baseline"))
    model = [(component, component.train_baseline(training)) for component in components]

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
    print(json.dumps({
        "pipeline": 31,
        "status": "passed",
        "setting": "New-subject · No calibration",
        "development_fold": 0,
        "training_subject_count": len(train_subjects),
        "training_windows": len(train),
        "test_windows_by_subject": {r.group: len(r.labels) for r in testing},
        "test_windows": len(test),
        "predictions_matching_archive": int(np.count_nonzero(expected == predictions)),
        "fold_macro_f1": f1_score(truth[test], predictions, average="macro"),
    }, indent=2))


if __name__ == "__main__":
    main()
