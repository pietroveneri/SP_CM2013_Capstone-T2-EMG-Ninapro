"""Compare Ninapro DB1 input with the baseline median + Savitzky-Golay output.

Run from the repository root:
    python visualize_preprocessing.py
"""

import argparse
from pathlib import Path
import sys

import matplotlib
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from adapter import Recording
from emg_ninapro import FS, N_CH, STEP, WIN
from preprocessing import filter_windows
from visualize_emg import fourier_amplitude


def baseline_windows(emg, gesture, repetition, lo, hi, subject):
    """Filter the same valid, overlapping windows used by the baseline loader."""
    starts = []
    windows = []
    labels = []
    repetitions = []
    gesture_ids = set(range(1, 13))

    for start in range(0, len(emg) - WIN + 1, STEP):
        if start >= hi or start + WIN <= lo:
            continue

        window_labels = gesture[start:start + WIN]
        window_reps = repetition[start:start + WIN]
        label = int(window_labels[0])
        rep = int(window_reps[0])
        if (
            label in gesture_ids
            and np.all(window_labels == label)
            and np.all(window_reps == rep)
            and rep > 0
        ):
            starts.append(start)
            windows.append(emg[start:start + WIN])
            labels.append(f"g{label:02d}")
            repetitions.append(rep)

    if not windows:
        return starts, np.empty((0, WIN, N_CH)), np.full((hi - lo, N_CH), np.nan)

    recording = Recording(
        group=f"S{subject}",
        fs=FS,
        epochs={"emg": np.asarray(windows, dtype=float)},
        labels=np.asarray(labels),
        meta={"rep": np.asarray(repetitions)},
    )
    filtered_windows = filter_windows(recording, "median-savgol").epochs["emg"]

    # Windows overlap by five samples. Average their filtered values only to
    # make a continuous display; the baseline computes features per window.
    total = np.zeros((hi - lo, N_CH), dtype=float)
    counts = np.zeros(hi - lo, dtype=int)
    for start, filtered in zip(starts, filtered_windows):
        left = max(start, lo)
        right = min(start + WIN, hi)
        total[left - lo:right - lo] += filtered[left - start:right - start]
        counts[left - lo:right - lo] += 1

    displayed = np.full_like(total, np.nan)
    covered = counts > 0
    displayed[covered] = total[covered] / counts[covered, None]
    return starts, filtered_windows, displayed


def mean_window_spectrum(windows, channel):
    if len(windows) == 0:
        return None, None
    spectra = [fourier_amplitude(window[:, channel], FS) for window in windows]
    frequencies = spectra[0][0]
    amplitudes = np.mean([spectrum[1] for spectrum in spectra], axis=0)
    return frequencies, amplitudes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", type=int, choices=range(1, 23), default=1,
                        help="development subject S1-S22 (default: 1)")
    parser.add_argument("--channel", type=int, choices=range(1, N_CH + 1), default=1)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--start", type=float,
                        help="start time in seconds; default: 2 seconds before the first gesture")
    parser.add_argument("--no-show", action="store_true",
                        help="save the figure without opening a plot window")
    parser.add_argument("--output", type=Path, default=ROOT / "visualize_preprocessing.png")
    args = parser.parse_args()

    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive and finite")
    if args.start is not None and (not np.isfinite(args.start) or args.start < 0):
        parser.error("--start must be non-negative and finite")

    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = ROOT / "NinaPro_Mat" / f"s{args.subject}" / f"S{args.subject}_A1_E1.mat"
    if not path.is_file():
        parser.error(f"File not found: {path}")

    data = loadmat(path)
    emg = np.asarray(data["emg"], dtype=float)
    gesture = np.asarray(data["restimulus"]).ravel().astype(int)
    repetition = np.asarray(data["rerepetition"]).ravel().astype(int)
    if emg.ndim != 2 or emg.shape[1] != N_CH:
        parser.error(f"Expected EMG data shaped (samples, {N_CH}); got {emg.shape}")
    if len(gesture) != len(emg) or len(repetition) != len(emg):
        parser.error("EMG, restimulus, and rerepetition lengths do not match")

    active = np.flatnonzero(gesture > 0)
    start = (args.start if args.start is not None
             else max(0.0, active[0] / FS - 2.0) if active.size else 0.0)
    lo = int(start * FS)
    hi = min(len(emg), lo + max(2, int(args.seconds * FS)))
    if hi - lo < 2:
        parser.error("Time interval is outside the recording or too short")

    window_starts, filtered_windows, filtered_segment = baseline_windows(
        emg, gesture, repetition, lo, hi, args.subject
    )
    segment = emg[lo:hi]
    time = np.arange(lo, hi) / FS
    channel = args.channel - 1

    fig, axes = plt.subplots(
        4, 2, figsize=(19, 12),
        gridspec_kw={"height_ratios": [2, 2, 1, 2]},
        sharex="col",
        layout="constrained",
    )
    fig.suptitle(
        f"Ninapro DB1 | S{args.subject}, E1 | EMG envelope at {FS:g} Hz\n"
        "Left: supplied signal | Right: baseline median (3) then Savitzky-Golay (5, order 2)",
        fontsize=14,
    )

    axes[0, 0].plot(time, segment[:, channel], color="#0072B2", linewidth=0.8)
    axes[0, 0].set_title(f"Unprocessed DB1 input — channel {args.channel}", loc="left")
    axes[0, 1].plot(time, filtered_segment[:, channel], color="#D55E00", linewidth=0.9)
    axes[0, 1].set_title(
        f"Baseline preprocessing — channel {args.channel}\n"
        "Blank regions are windows excluded by the baseline loader",
        loc="left",
    )
    for ax in axes[0]:
        ax.set_ylabel("Amplitude\n(file units)")
        ax.grid(alpha=0.25)

    processed_finite = filtered_segment[np.isfinite(filtered_segment)]
    all_finite = np.concatenate((segment.ravel(), processed_finite))
    vmin = min(0.0, float(np.min(all_finite)))
    vmax = float(np.max(all_finite))
    if vmax <= vmin:
        vmax = vmin + 1.0
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")

    raw_mesh = axes[1, 0].imshow(
        segment.T, aspect="auto", origin="lower", interpolation="nearest",
        extent=(lo / FS, hi / FS, 0.5, N_CH + 0.5),
        cmap=cmap, vmin=vmin, vmax=vmax,
    )
    axes[1, 1].imshow(
        np.ma.masked_invalid(filtered_segment.T), aspect="auto", origin="lower",
        interpolation="nearest", extent=(lo / FS, hi / FS, 0.5, N_CH + 0.5),
        cmap=cmap, vmin=vmin, vmax=vmax,
    )
    for ax, title in zip(
        axes[1],
        ("Unprocessed input — all 10 channels",
         "Baseline-preprocessed windows — all 10 channels"),
    ):
        ax.set_title(title, loc="left")
        ax.set_ylabel("EMG channel")
        ax.set_yticks(range(1, N_CH + 1))
    fig.colorbar(raw_mesh, ax=list(axes[1]), label="Amplitude (file units)", shrink=0.9)

    displayed_labels = gesture[lo:hi]
    label_ticks = np.unique(np.r_[0, displayed_labels])
    tick_labels = ["0: rest" if label == 0 else f"g{label:02d}" for label in label_ticks]
    for ax in axes[2]:
        ax.step(time, displayed_labels, where="post", color="#D55E00", linewidth=1.2)
        ax.set_yticks(label_ticks, tick_labels)
        ax.set_ylim(-0.5, max(1, int(label_ticks.max())) + 0.5)
        ax.set_ylabel("True\ngesture")
        ax.set_title("Dataset labels (restimulus; not predictions)", loc="left")
        ax.grid(alpha=0.25)

    raw_frequencies, raw_spectrum = mean_window_spectrum(
        np.asarray([emg[s:s + WIN] for s in window_starts]), channel
    )
    filtered_frequencies, filtered_spectrum = mean_window_spectrum(
        filtered_windows, channel
    )
    if raw_frequencies is None:
        for ax in axes[3]:
            ax.text(0.5, 0.5, "No baseline-valid gesture windows in this interval",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_xlim(0, FS / 2)
    else:
        axes[3, 0].plot(raw_frequencies, raw_spectrum, color="#009E73", linewidth=1)
        axes[3, 1].plot(filtered_frequencies, filtered_spectrum,
                        color="#009E73", linewidth=1)
        spectrum_max = max(float(np.max(raw_spectrum)), float(np.max(filtered_spectrum)))
        for ax in axes[3]:
            ax.set_xlim(0, FS / 2)
            ax.set_ylim(0, spectrum_max * 1.05 if spectrum_max > 0 else 1)
            ax.grid(alpha=0.25)
    axes[3, 0].set_title(
        f"Mean spectrum of valid raw windows — channel {args.channel}", loc="left"
    )
    axes[3, 1].set_title(
        f"Mean spectrum after baseline preprocessing — channel {args.channel}", loc="left"
    )
    for ax in axes[3]:
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Amplitude")

    for ax in axes[2]:
        ax.set_xlabel("Time from recording start (s)")
    for ax in axes[0]:
        ax.set_xlim(lo / FS, hi / FS)
    for ax in axes[1]:
        ax.set_xlim(lo / FS, hi / FS)
    y_min = min(float(np.min(segment[:, channel])), float(np.nanmin(filtered_segment[:, channel]))
                if np.isfinite(filtered_segment[:, channel]).any() else 0.0)
    y_max = max(float(np.max(segment[:, channel])), float(np.nanmax(filtered_segment[:, channel]))
                if np.isfinite(filtered_segment[:, channel]).any() else 0.0)
    padding = max((y_max - y_min) * 0.05, 1e-6)
    for ax in axes[0]:
        ax.set_ylim(y_min - padding, y_max + padding)

    if args.no_show:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=160)
        print(f"Plot saved: {args.output.resolve()}")
    print(f"File: {path.name} | total duration: {len(emg) / FS:.1f} s")
    print(f"Displayed segment: {lo / FS:.2f}-{hi / FS:.2f} s | channel {args.channel}")
    print(f"Baseline-valid windows displayed: {len(window_starts)}")
    print("Overlapping filtered windows are averaged for display only; baseline features are computed per window.")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
