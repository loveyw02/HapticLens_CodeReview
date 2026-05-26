from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class WavSignal:
    path: Path
    sample_rate_hz: int
    samples: np.ndarray

    @property
    def duration_s(self) -> float:
        return float(self.samples.shape[0]) / float(self.sample_rate_hz)

    @property
    def time_s(self) -> np.ndarray:
        return np.arange(self.samples.shape[0], dtype=np.float64) / float(self.sample_rate_hz)


def _as_mono_float64(samples: np.ndarray) -> np.ndarray:
    signal = np.asarray(samples)
    if signal.ndim == 1:
        mono = signal
    elif signal.ndim == 2:
        mono = np.mean(signal.astype(np.float64), axis=1)
    else:
        raise ValueError(f"Unsupported WAV tensor shape: {signal.shape}")

    if np.issubdtype(mono.dtype, np.integer):
        info = np.iinfo(mono.dtype)
        scale = max(abs(info.min), abs(info.max))
        return mono.astype(np.float64) / float(scale)

    return mono.astype(np.float64)


def load_wav(path: Path) -> WavSignal:
    sample_rate_hz, raw_samples = wavfile.read(path)
    if sample_rate_hz <= 0:
        raise ValueError(f"Invalid sample rate for {path}: {sample_rate_hz}")
    samples = _as_mono_float64(raw_samples)
    if samples.size == 0:
        raise ValueError(f"Empty WAV file: {path}")
    if not np.all(np.isfinite(samples)):
        raise ValueError(f"Non-finite samples detected in {path}")
    return WavSignal(path=path, sample_rate_hz=int(sample_rate_hz), samples=samples)


def plot_single(signal: WavSignal, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    ax.plot(signal.time_s, signal.samples, linewidth=0.8)
    ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.5)
    ax.set_title(signal.path.name)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.25)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_summary(signals: list[WavSignal], output_path: Path) -> None:
    n_signals = len(signals)
    fig_height = max(2.4 * n_signals, 5.0)
    fig, axes = plt.subplots(n_signals, 1, figsize=(14, fig_height), sharex=True, constrained_layout=True)
    axes_array = np.atleast_1d(axes)

    for ax, signal in zip(axes_array, signals, strict=True):
        ax.plot(signal.time_s, signal.samples, linewidth=0.7)
        ax.axhline(0.0, color="black", linewidth=0.5, alpha=0.5)
        ax.set_ylabel("Amp.")
        ax.set_title(signal.path.stem, fontsize=9)
        ax.grid(True, alpha=0.2)

    axes_array[-1].set_xlabel("Time (s)")
    fig.suptitle("WAV Waveforms", fontsize=14)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot every WAV file in a folder.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing WAV files.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for generated PNG plots.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir if args.output_dir is not None else input_dir / "plots"

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    wav_paths = sorted(input_dir.glob("*.wav"))
    if not wav_paths:
        raise FileNotFoundError(f"No WAV files found in: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    signals = [load_wav(path) for path in wav_paths]

    for signal in signals:
        output_path = output_dir / f"{signal.path.stem}.png"
        plot_single(signal, output_path)
        LOGGER.info("Wrote %s", output_path)

    summary_path = output_dir / "summary_all_wavs.png"
    plot_summary(signals, summary_path)
    LOGGER.info("Wrote %s", summary_path)


if __name__ == "__main__":
    main()
