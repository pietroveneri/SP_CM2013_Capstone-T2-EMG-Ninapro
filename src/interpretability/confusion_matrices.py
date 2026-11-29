"""Plot pooled, row-normalised out-of-fold gesture confusion matrices."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from figure_style import GESTURES, MODEL_LABELS, MODES, matrix_figure, output_directory, save


def plot(output):
    table = []
    for mode, title in MODES.items():
        data = pd.read_csv(output / f"{mode}_oof.csv.gz")
        for key, model in MODEL_LABELS.items():
            counts = confusion_matrix(data.gesture, data[key], labels=GESTURES)
            percentages = 100 * counts / counts.sum(axis=1, keepdims=True)
            fig, ax = matrix_figure(model, title, range(1, 13), "Predicted gesture (g01–g12)")
            image = ax.imshow(percentages, vmin=0, vmax=100, cmap="Blues", interpolation="nearest")
            for (i, j), value in np.ndenumerate(percentages):
                table.append((mode, model, GESTURES[i], GESTURES[j], counts[i, j], value))
                if counts[i, j]:
                    text = "<1" if value < 1 else f"{value:.0f}"
                    ax.text(j, i, text, ha="center", va="center", fontsize=7,
                            color="white" if value >= 55 else "#17252e")
            bar = fig.colorbar(image, ax=ax, orientation="horizontal", shrink=.88, aspect=42, pad=.04)
            bar.set_label("Share of windows for each true gesture (%)")
            save(fig, output, f"confusion_matrix_{model.lower().replace(' ', '_')}_{mode}")
    pd.DataFrame(table, columns=["mode", "model", "true", "predicted", "count", "row_percent"]).to_csv(
        output / "confusion_matrices.csv", index=False)


if __name__ == "__main__":
    plot(output_directory(__doc__))
