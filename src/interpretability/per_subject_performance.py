"""Plot paired baseline and iteration 31 macro-F1 for each development subject."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from figure_style import COLORS, GESTURES, MARKERS, MODELS, MODES, WIDTH, output_directory, plt, save


def plot(output):
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.55), sharex=True)
    fig.subplots_adjust(left=.11, right=.98, top=.84, bottom=.14, hspace=.42)
    subjects = [f"S{i}" for i in range(1, 23)]
    x = np.arange(1, 23)
    table = []
    for ax, (mode, title) in zip(axes, MODES.items()):
        data = pd.read_csv(output / f"{mode}_oof.csv.gz")
        scores = {}
        for model in MODELS:
            by_subject = {
                subject: f1_score(rows.gesture, rows[model], labels=GESTURES, average="macro", zero_division=0)
                for subject, rows in data.groupby("subject")
            }
            scores[model] = np.array([by_subject[s] for s in subjects])
        left, right = (scores[model] for model in MODELS)
        table.extend(zip([mode] * len(x), subjects, left, right, right - left))
        ax.vlines(x, np.minimum(left, right), np.maximum(left, right), color="#8a9499", lw=1.1)
        for i, model in enumerate(MODELS):
            ax.scatter(x, scores[model], s=20, marker=MARKERS[i], color=COLORS[i],
                       edgecolor="white", linewidth=.35, zorder=3, label=model)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Macro-F1")
        ax.grid(axis="y", alpha=.23)
        ax.set_xlim(.4, 22.6)
    low, high = axes[0].get_ylim()
    low2, high2 = axes[1].get_ylim()
    span = max(high - low, high2 - low2)
    for ax, floor in zip(axes, [low, low2]):
        ax.set_ylim(floor, floor + span)
    axes[1].set_xticks(x, labels=x)
    axes[1].set_xlabel("Development subject (S1–S22)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    pd.DataFrame(table, columns=["mode", "subject", *MODELS, "delta"]).to_csv(
        output / "per_subject_performance.csv", index=False)
    save(fig, output, "per_subject_performance")


if __name__ == "__main__":
    plot(output_directory(__doc__))
