"""Plot paired baseline and final model macro-F1 for each development subject."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from figure_style import COLORS, GESTURES, MARKERS, MODEL_LABELS, MODES, WIDTH, output_directory, plt, save


def plot(output):
    subjects = [f"S{i}" for i in range(1, 23)]
    x = np.arange(1, 23)
    table = []
    figures = {}
    for mode, title in MODES.items():
        fig, ax = plt.subplots(figsize=(WIDTH, 2.75), layout="constrained")
        figures[mode] = (fig, ax)
        data = pd.read_csv(output / f"{mode}_oof.csv.gz")
        scores = {}
        for model in MODEL_LABELS:
            by_subject = {
                subject: f1_score(rows.gesture, rows[model], labels=GESTURES, average="macro", zero_division=0)
                for subject, rows in data.groupby("subject")
            }
            scores[model] = np.array([by_subject[s] for s in subjects])
        left, right = (scores[model] for model in MODEL_LABELS)
        table.extend(zip([mode] * len(x), subjects, left, right, right - left))
        ax.vlines(x, np.minimum(left, right), np.maximum(left, right), color="#8a9499", lw=1.1)
        for i, (key, model) in enumerate(MODEL_LABELS.items()):
            ax.scatter(x, scores[key], s=20, marker=MARKERS[i], color=COLORS[i],
                       edgecolor="white", linewidth=.35, zorder=3, label=model)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Macro-F1")
        ax.grid(axis="y", alpha=.23)
        ax.set_xlim(.4, 22.6)
        ax.set_xticks(x, labels=x)
        ax.set_xlabel("Development subject (S1–S22)")
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
    span = max(np.ptp(ax.get_ylim()) for _, ax in figures.values())
    for mode, (fig, ax) in figures.items():
        floor = ax.get_ylim()[0]
        ax.set_ylim(floor, floor + span)
        save(fig, output, f"per_subject_performance_{mode}")
    pd.DataFrame(table, columns=["mode", "subject", *MODEL_LABELS.values(), "delta"]).to_csv(
        output / "per_subject_performance.csv", index=False)


if __name__ == "__main__":
    plot(output_directory(__doc__))
