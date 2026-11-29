"""Shared print layout for the EMG development figures."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "interpretability"
MODEL_LABELS = {"Baseline": "Baseline", "Iteration 31": "Final model"}
MODES = {"within_subject": "Within-subject", "new_subject": "New-subject"}
COLORS = ("#336484", "#b54a22")
MARKERS = ("o", "D")
GESTURES = [f"g{i:02d}" for i in range(1, 13)]
WIDTH = 170 / 25.4

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.labelsize": 8.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#64717a", "axes.linewidth": 0.6,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.dpi": 360,
})


def output_directory(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Directory containing the analysis tables and receiving the figures")
    return parser.parse_args().output


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", facecolor="white")
    plt.close(fig)


def matrix_figure(model, mode, xlabels, xlabel):
    fig, ax = plt.subplots(figsize=(WIDTH, 4.45), layout="constrained")
    ax.set_xticks(np.arange(len(xlabels)), labels=xlabels)
    ax.set_yticks(np.arange(len(GESTURES)), labels=GESTURES)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("True gesture")
    ax.tick_params(length=0, pad=2, labelsize=7.5)
    ax.set_title(f"{model} · {mode}")
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig, ax
