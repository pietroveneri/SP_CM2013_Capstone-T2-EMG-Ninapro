"""Plot the subject-mean OOF macro-F1 loss from shuffling each feature family."""
import numpy as np
import pandas as pd
from figure_style import COLORS, MARKERS, MODELS, MODES, WIDTH, output_directory, plt, save

FAMILIES = {"MAV": "MAV", "RMS": "RMS", "WL": "Waveform length", "VAR": "Variance",
            "rFFT centroid": "rFFT centroid", "relative_MAV": "Relative MAV"}


def plot(output):
    data = pd.read_csv(output / "family_importance.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.45), sharex=True, sharey=True)
    fig.subplots_adjust(left=.22, right=.98, bottom=.22, top=.80, wspace=.12)
    pos = np.arange(len(FAMILIES))
    for ax, (mode, title) in zip(axes, MODES.items()):
        for i, model in enumerate(MODELS):
            rows = data[(data["mode"] == mode) & (data.model == model)]
            stats = rows.groupby("family")["drop"].agg(["mean", "std"]).reindex(FAMILIES)
            available = stats["mean"].notna()
            ax.errorbar(stats["mean"][available] * 100, pos[available] + (i - .5) * .32,
                        xerr=stats["std"][available] * 100, fmt=MARKERS[i], ms=4,
                        lw=1.2, capsize=2, color=COLORS[i], label=model)
        ax.axvline(0, color="#575f64", lw=.7, zorder=0)
        ax.grid(axis="x", alpha=.2)
        ax.set_title(title)
        ax.set_yticks(pos, labels=list(FAMILIES.values()))
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.supxlabel("Decrease in subject macro-F1 (percentage points)", y=.09, fontsize=9)
    fig.text(.5, .02, "Points show subject means and bars show ±1 SD. Only iteration 31 uses relative MAV.",
             ha="center", fontsize=8)
    save(fig, output, "feature_family_importance")


if __name__ == "__main__":
    plot(output_directory(__doc__))
