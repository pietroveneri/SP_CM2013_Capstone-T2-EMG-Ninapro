import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_mixed_5050_median_savgol import fold_roc_from_probabilities, save_plots


class MixedEnsemblePlotTests(unittest.TestCase):
    def test_fold_roc_uses_ensemble_probabilities(self):
        labels = np.array(["g01", "g02"])
        y_true = np.array(["g01", "g02", "g01", "g02"])
        probabilities = np.array([[0.9, 0.1], [0.2, 0.8], [0.8, 0.2], [0.3, 0.7]])

        result = fold_roc_from_probabilities(y_true, probabilities, labels)

        self.assertIsNotNone(result)
        self.assertEqual(result["tpr"].shape, (101,))
        self.assertEqual(result["auc"], 1.0)

    def test_fold_roc_skips_folds_missing_a_class(self):
        labels = np.array(["g01", "g02"])
        y_true = np.array(["g01", "g01"])
        probabilities = np.array([[0.9, 0.1], [0.8, 0.2]])

        self.assertIsNone(fold_roc_from_probabilities(y_true, probabilities, labels))

    def test_save_plots_writes_the_classifier_plot_set(self):
        labels = np.array(["g01", "g02"])
        y_true = np.array(["g01", "g02", "g01", "g02"])
        probabilities = np.array([[0.9, 0.1], [0.2, 0.8], [0.8, 0.2], [0.3, 0.7]])
        report = {
            "y_true": y_true,
            "y_pred": np.array(["g01", "g02", "g01", "g01"]),
            "labels": labels,
            "per_group": [
                {"group": "S1", "macro_f1": 0.75},
                {"group": "S2", "macro_f1": 0.50},
            ],
            "roc_folds": [fold_roc_from_probabilities(y_true, probabilities, labels)],
        }

        with tempfile.TemporaryDirectory() as output:
            save_plots(
                {"within_subject": report, "new_subject": report},
                Path(output),
            )
            self.assertEqual(
                {path.name for path in Path(output).glob("*.png")},
                {
                    "rf_lda_sv_confusion.png",
                    "rf_lda_sv_macro_f1.png",
                    "rf_lda_sv_roc_auc.png",
                },
            )
