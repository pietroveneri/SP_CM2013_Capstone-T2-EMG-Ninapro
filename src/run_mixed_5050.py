"""One fixed 50/50 RF-time and LDA-baseline development experiment."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy
import sklearn
from joblib import parallel_config
from sklearn.base import clone

from classifiers import MODELS, file_hash, save_report, write_json
from development_folds import BASELINE, development_folds, load_development_records
from preprocessing import filter_windows

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessing", choices=("none", "median-savgol"), default="none")
    parser.add_argument("--output-dir", type=Path, help="Fresh directory for this development run")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel jobs for fitting trees")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    name = "mixed_5050" if args.preprocessing == "none" else f"mixed_5050_{args.preprocessing}"
    target = args.output_dir or ROOT / "outputs" / name
    if target.exists():
        parser.error(f"{target} already exists. Choose a fresh --output-dir.")
    rf_track, lda_track = MODELS["rf"]("time_40"), MODELS["lda"]("baseline")
    data = ROOT / "NinaPro_Mat"
    records = load_development_records(rf_track, data)
    config = {"RF": {"features": "time_40", "weight": 0.5, "cfg": rf_track.cfg,
                     "estimator": str(rf_track._baseline(rf_track.cfg))},
              "LDA": {"features": "baseline", "weight": 0.5, "cfg": lda_track.cfg,
                      "estimator": str(lda_track._baseline(lda_track.cfg))},
              "preprocessing": args.preprocessing, "fit_jobs": args.jobs}
    print(json.dumps(config, indent=2), flush=True)
    sources = [ROOT / "src" / path for path in (
        "run_mixed_5050.py", "classifiers.py", "development_folds.py", "classifier_evaluation.py",
        "features.py", "preprocessing.py", "adapter.py", "emg_ninapro.py", "bsp/metrics.py", "report.py")]
    files = [next(data.rglob(f"{rec.group}_A1_E1.mat")) for rec in records]
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    metadata = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
                "config": config, "new_subject_setting": "No calibration",
                "subjects": [r.group for r in records], "counts": {r.group: len(r.labels) for r in records},
                "git_head": git.stdout.strip() if git.returncode == 0 else None,
                "versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
                "source_sha256": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sources},
                "data_sha256": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in files},
                "folds_sha256": file_hash(BASELINE / "folds.json")}
    target.mkdir(parents=True)
    write_json(target / "run.json", metadata)
    if any(r.meta.get("rep") is None or len(r.meta["rep"]) != len(r.labels) for r in records):
        raise ValueError("Missing or misaligned repetition metadata")
    records = [filter_windows(record, args.preprocessing) for record in records]
    xr, yr, subjects, repetitions = rf_track._build(records, rf_track.cfg)
    xl, yl, subjects_l, repetitions_l = lda_track._build(records, lda_track.cfg)
    for a, b in ((yr, yl), (subjects, subjects_l), (repetitions, repetitions_l)):
        if not np.array_equal(a, b):
            raise ValueError("Feature pipelines disagree on window metadata")
    if len(xr) != len(xl) or xr.shape[1] != 40 or xl.shape[1] != 50:
        raise ValueError("Unexpected window count or feature dimensions")
    if not np.isfinite(xr).all() or not np.isfinite(xl).all():
        raise ValueError("Non-finite ensemble features")
    labels = np.asarray(rf_track.meta.classes)

    def run_fold(train, test):
        models = []
        for track, cfg, X in ((rf_track, rf_track.cfg, xr), (lda_track, lda_track.cfg, xl)):
            selector = track.select_features(X[train], yr[train], cfg)
            model = clone(track._baseline(cfg))
            with parallel_config(backend="threading", n_jobs=args.jobs):
                model.fit(selector.transform(X[train]), yr[train])
            if set(model.classes_) != set(labels):
                raise ValueError("Training fold does not contain all expected classes")
            probabilities = model.predict_proba(selector.transform(X[test]))
            columns = [np.flatnonzero(model.classes_ == label)[0] for label in labels]
            models.append(probabilities[:, columns])
        return labels[np.argmax((models[0] + models[1]) / 2, axis=1)]

    output = {}
    for mode, splits in development_folds(subjects, repetitions).items():
        predictions = np.empty(len(yr), dtype=object)
        fold_ids = np.full(len(yr), -1, dtype=int)
        for fold, (train, test) in enumerate(splits):
            grouping = subjects if mode == "new_subject" else repetitions
            if set(grouping[train]) & set(grouping[test]) or np.any(fold_ids[test] != -1):
                raise ValueError("Overlapping train/test groups or repeated test window")
            predictions[test] = run_fold(train, test)
            fold_ids[test] = fold
            print(f"{mode}: fold {fold + 1}/{len(splits)}", flush=True)
        if np.any(fold_ids < 0):
            raise ValueError("Some windows were not evaluated")
        split_unit = "subject" if mode == "new_subject" else "repetition (within subject)"
        report = rf_track._make_report(yr, predictions, groups=subjects, folds=fold_ids,
                                       n_groups=22, split_unit=split_unit, group_unit="subject")
        report.update(source_window=np.arange(len(yr)), repetition=repetitions)
        output[mode] = save_report(rf_track, report, mode, target / mode)
        output[mode].update(summary=report["summary"], macro_f1=report["macro_f1"])
        write_json(target / mode / "confusion.json",
                   {"labels": labels.tolist(), "counts": np.asarray(report["confusion"]).tolist()})
        np.savez_compressed(target / f"{mode}_predictions.npz", y=yr, prediction=predictions.astype(str), subject=subjects, repetition=repetitions, fold=fold_ids)
    write_json(target / "summary.json", output)
    metadata.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(target / "run.json", metadata)
    print(f"Saved predictions and reports to {target}", flush=True)


if __name__ == "__main__":
    main()
