"""Plot gesture recall loss after jointly shuffling one channel's feature columns."""
import numpy as np
import pandas as pd
from matplotlib.colors import CenteredNorm
from figure_style import GESTURES, MODEL_LABELS, MODES, matrix_figure, output_directory, save


def plot(output):
    data = pd.read_csv(output / "channel_importance.csv")
    channels = [f"Ch {i}" for i in range(1, 11)]
    norm = CenteredNorm(vcenter=0, halfrange=max(1, 100 * data["drop"].abs().max()))
    for mode, title in MODES.items():
        for key, model in MODEL_LABELS.items():
            rows = data[(data["mode"] == mode) & (data.model == key)]
            grid = rows.pivot(index="gesture", columns="channel", values="drop").loc[GESTURES, channels]
            values = 100 * grid.to_numpy()
            fig, ax = matrix_figure(model, title, range(1, 11), "Channel")
            image = ax.imshow(values, cmap="RdBu_r", norm=norm, interpolation="nearest")
            for gesture, channel in enumerate(np.argmax(values, axis=1)):
                value = values[gesture, channel]
                if value > 0:
                    ax.plot(channel, gesture, "o", ms=2.8,
                            color="white" if norm(value) > .77 else "#262626")
            bar = fig.colorbar(image, ax=ax, orientation="horizontal", shrink=.88, aspect=42, pad=.04)
            bar.set_label("Decrease in gesture recall (percentage points, subject mean)")
            fig.supxlabel("Dots mark the largest positive decrease for each gesture.", fontsize=8)
            save(fig, output, f"channel_importance_heatmap_{model.lower().replace(' ', '_')}_{mode}")


if __name__ == "__main__":
    plot(output_directory(__doc__))
