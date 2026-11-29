"""Plot the subject-mean OOF macro-F1 loss from shuffling each feature family."""
import numpy as np
import pandas as pd
from figure_style import COLORS, MARKERS, MODEL_LABELS, MODES, WIDTH, output_directory, plt, save

FAMILIES = {"MAV": "MAV", "RMS": "RMS", "WL": "Waveform length", "VAR": "Variance",
            "rFFT centroid": "rFFT centroid", "relative_MAV": "Relative MAV"}


def plot(output):
    data = pd.read_csv(output / "family_importance.csv")
    stats = 100 * data.groupby(["mode", "model", "family"])["drop"].agg(["mean", "std"])
    low = min(0, (stats["mean"] - stats["std"]).min())
    high = max(0, (stats["mean"] + stats["std"]).max())
    pad = .05 * (high - low)
    pos = np.arange(len(FAMILIES))
    for mode, title in MODES.items():
        fig, ax = plt.subplots(figsize=(WIDTH, 3.45), layout="constrained")
        for i, (key, model) in enumerate(MODEL_LABELS.items()):
            series = stats.loc[(mode, key)].reindex(FAMILIES)
            available = series["mean"].notna()
            ax.errorbar(series["mean"][available], pos[available] + (i - .5) * .32,
                        xerr=series["std"][available], fmt=MARKERS[i], ms=4,
                        lw=1.2, capsize=2, color=COLORS[i], label=model)
        ax.set_xlim(low - pad, high + pad)
        ax.axvline(0, color="#575f64", lw=.7, zorder=0)
        ax.grid(axis="x", alpha=.2)
        ax.set_title(title)
        ax.set_yticks(pos, labels=list(FAMILIES.values()))
        ax.tick_params(axis="y", length=0)
        ax.invert_yaxis()
        ax.legend(loc="lower right", frameon=False)
        ax.set_xlabel("Decrease in subject macro-F1 (percentage points)")
        fig.supxlabel("Points show subject means and bars show ±1 SD. Only the final model uses relative MAV.",
                      fontsize=8)
        save(fig, output, f"feature_family_importance_{mode}")


if __name__ == "__main__":
    plot(output_directory(__doc__))
