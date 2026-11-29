# EMG report figures

Compare the corrected RF baseline (iteration 2) with the final model (filtered RF–LDA ensemble, logged as iteration 31) on 60,182 development windows. Both models use the archived five subject folds and 110 within-subject repetition folds. The report figures and their numerical tables are in [docs/interpretability](../../docs/interpretability).

From the repository root, using the project environment and S1–S22 E1 MAT files in `NinaPro_Mat/`:

```bash
python src/interpretability/prepare_analysis.py --jobs 2
python src/interpretability/feature_family_importance.py
python src/interpretability/channel_importance_heatmap.py
python src/interpretability/per_subject_performance.py
python src/interpretability/confusion_matrices.py
```

Preparation fits both pipelines once per fold and writes tables to `outputs/interpretability/`. Each figure script accepts `--output DIRECTORY` to read the tables there and export each figure as a 170 mm wide PNG at 360 dpi. Within-subject and new-subject results are always exported separately. Feature importance and subject performance compare both models in each figure (two figures each). Channel heatmaps and confusion matrices have one figure per model and evaluation mode (four each), with common colour limits within each set. To redraw from the stored tables without fitting models, pass `--output docs/interpretability` to each figure script.

- **Feature families.** Jointly permute a family's columns across all ten channels in the held-out fold. Each subject supplies its own donor windows, drawn across gestures. Use the same donor order for both models and both ensemble branches. For each draw, reassemble all OOF predictions per subject before calculating the macro-F1 decrease. Average the three draws, then show the mean and sample SD across the 22 subjects. Relative MAV occurs only in the RF branch of the final model.
- **Channels.** Jointly permute all feature columns assigned to one channel. Cells give the gesture-specific recall decrease averaged equally across subjects and draws. A negative value means recall rose after permutation. Relative MAV depends on all channels, so this measures reliance on the stored feature columns. Physical electrode removal would require changing the signal and recomputing all dependent features.
- **Subject comparison.** Pair each subject's two OOF macro-F1 values in each mode. The CSV also gives final model minus baseline.
- **Confusion matrices.** Pool OOF window counts across subjects, then normalise each true-gesture row to 100%. Each diagonal entry is pooled gesture recall. Blank cells have zero windows. The CSV retains the counts and unrounded percentages.

Performance and confusion use the original archived predictions for iteration 2 and the development refit for the final model. Permutation decreases use each refit's own clean predictions as the reference. The run record reports any baseline refit disagreements with the archive. These are descriptive development analyses after model selection.
