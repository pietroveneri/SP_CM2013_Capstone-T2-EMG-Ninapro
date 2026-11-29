"""Plot gesture recall loss after jointly shuffling one channel's feature columns."""
import numpy as np
import pandas as pd
from matplotlib.colors import CenteredNorm
from figure_style import GESTURES, MODELS, MODES, matrix_axes, matrix_panels, output_directory, save


def plot(output):
    data = pd.read_csv(output / "channel_importance.csv")
    channels = [f"Ch {i}" for i in range(1, 11)]
    norm = CenteredNorm(vcenter=0, halfrange=max(1, 100 * data["drop"].abs().max()))
    fig, axes = matrix_panels(6.35)
    for row, mode in enumerate(MODES):
        for col, model in enumerate(MODELS):
            ax = axes[row, col]
            rows = data[(data["mode"] == mode) & (data.model == model)]
            grid = rows.pivot(index="gesture", columns="channel", values="drop").loc[GESTURES, channels]
            values = 100 * grid.to_numpy()
            image = ax.imshow(values, cmap="RdBu_r", norm=norm, interpolation="nearest")
            best = np.argmax(values, axis=1)
            for gesture, channel in enumerate(best):
                value = values[gesture, channel]
                if value > 0:
                    ax.plot(channel, gesture, "o", ms=2.8,
                            color="white" if norm(value) > .77 else "#262626")
            matrix_axes(ax, row, col, range(1, 11), "Channel")
            ax.set_ylabel("True gesture")
    bar = fig.colorbar(image, ax=axes, orientation="horizontal", shrink=.88, aspect=42, pad=.04)
    bar.set_label("Decrease in gesture recall (percentage points, subject mean)")
    fig.supxlabel("Dots mark the largest positive decrease for each gesture.", fontsize=8)
    save(fig, output, "channel_importance_heatmap")


if __name__ == "__main__":
    plot(output_directory(__doc__))
