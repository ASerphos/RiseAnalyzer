"""Muon waveform rise-time analyzer for LeCroy WaveRunner 6100A CSV exports."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INPUT_FOLDER = "data"
OUTPUT_CSV = "results.csv"
PLOTS_FOLDER = "plots"

GAMMA_THRESHOLD_V = 0.5
BASELINE_SAMPLES = 40
NOISE_OFFSET_V = 0.05
CONSECUTIVE_SAMPLES = 3


def load_waveform(path):
    """Read a LeCroy WaveRunner CSV-style file and return (time, amplitude) arrays."""
    with open(path, "r") as f:
        lines = f.readlines()

    data_start = None
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("time,ampl"):
            data_start = i + 1
            break
    if data_start is None:
        raise ValueError(f"Could not find 'Time,Ampl' header in {path}")

    time_vals = []
    ampl_vals = []
    for line in lines[data_start:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 2:
            continue
        time_vals.append(float(parts[0]))
        ampl_vals.append(float(parts[1]))

    return np.asarray(time_vals), np.asarray(ampl_vals)


def find_rise_point(amplitude, baseline):
    """Return the first index where amplitude exceeds baseline + NOISE_OFFSET_V
    and the next CONSECUTIVE_SAMPLES samples also exceed it. Returns None if not found."""
    threshold = baseline + NOISE_OFFSET_V
    above = amplitude > threshold
    n = len(above)
    for i in range(n - CONSECUTIVE_SAMPLES):
        window = above[i : i + 1 + CONSECUTIVE_SAMPLES]
        if window.all():
            return i
    return None


def plot_waveform(time_s, amplitude, baseline, rise_idx, peak, filename, out_path):
    time_ns = time_s * 1e9
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(time_ns, amplitude, color="steelblue", linewidth=1.0, label="Waveform")
    ax.axhline(baseline, color="green", linestyle="--", linewidth=1.0, label=f"Baseline ({baseline:.4f} V)")
    ax.axhline(GAMMA_THRESHOLD_V, color="orange", linestyle="--", linewidth=1.0, label=f"Gamma threshold ({GAMMA_THRESHOLD_V} V)")
    if rise_idx is not None:
        ax.axvline(time_ns[rise_idx], color="red", linestyle="--", linewidth=1.0, label=f"Rise point ({time_ns[rise_idx]:.2f} ns)")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Amplitude (V)")
    ax.set_title(f"{filename}  |  peak = {peak:.4f} V")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    input_dir = Path(INPUT_FOLDER)
    plots_dir = Path(PLOTS_FOLDER)
    plots_dir.mkdir(exist_ok=True)

    if not input_dir.exists():
        print(f"Input folder '{input_dir}' does not exist.")
        return

    files = sorted(input_dir.glob("*.txt"))
    if not files:
        print(f"No .txt files found in '{input_dir}'.")
        return

    rows = []
    n_total = 0
    n_gamma = 0
    n_muon_detected = 0
    n_rise_not_found = 0
    rise_times = []

    for path in files:
        n_total += 1
        try:
            time_s, amplitude = load_waveform(path)
        except Exception as e:
            print(f"[ERROR] Failed to read {path.name}: {e}")
            rows.append({
                "filename": path.name,
                "peak_amplitude_V": np.nan,
                "rise_time_s": np.nan,
                "rise_index": -1,
                "baseline_V": np.nan,
                "status": "read_error",
            })
            continue

        try:
            peak = float(np.max(amplitude))
            baseline = float(np.mean(amplitude[:BASELINE_SAMPLES]))

            if peak < GAMMA_THRESHOLD_V:
                n_gamma += 1
                rows.append({
                    "filename": path.name,
                    "peak_amplitude_V": peak,
                    "rise_time_s": np.nan,
                    "rise_index": -1,
                    "baseline_V": baseline,
                    "status": "skipped_gamma",
                })
                continue

            rise_idx = find_rise_point(amplitude, baseline)

            if rise_idx is None:
                n_rise_not_found += 1
                print(f"[INFO] Rise point not found in {path.name} (peak {peak:.3f} V)")
                rows.append({
                    "filename": path.name,
                    "peak_amplitude_V": peak,
                    "rise_time_s": np.nan,
                    "rise_index": -1,
                    "baseline_V": baseline,
                    "status": "rise_not_found",
                })
                plot_path = plots_dir / f"{path.stem}.png"
                plot_waveform(time_s, amplitude, baseline, None, peak, path.name, plot_path)
                continue

            rise_time = float(time_s[rise_idx])
            rise_times.append(rise_time)
            n_muon_detected += 1
            rows.append({
                "filename": path.name,
                "peak_amplitude_V": peak,
                "rise_time_s": rise_time,
                "rise_index": int(rise_idx),
                "baseline_V": baseline,
                "status": "detected",
            })

            plot_path = plots_dir / f"{path.stem}.png"
            plot_waveform(time_s, amplitude, baseline, rise_idx, peak, path.name, plot_path)

        except Exception as e:
            print(f"[ERROR] Failed processing {path.name}: {e}")
            rows.append({
                "filename": path.name,
                "peak_amplitude_V": np.nan,
                "rise_time_s": np.nan,
                "rise_index": -1,
                "baseline_V": np.nan,
                "status": "processing_error",
            })

    df = pd.DataFrame(rows, columns=[
        "filename", "peak_amplitude_V", "rise_time_s", "rise_index", "baseline_V", "status",
    ])
    df.to_csv(OUTPUT_CSV, index=False)

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total files processed:        {n_total}")
    print(f"Gamma events rejected:        {n_gamma}")
    print(f"Muon events detected:         {n_muon_detected}")
    print(f"Muon events w/o rise point:   {n_rise_not_found}")
    if rise_times:
        rise_arr = np.asarray(rise_times)
        print(f"Mean rise time:               {rise_arr.mean() * 1e9:.3f} ns")
        print(f"Std  rise time:               {rise_arr.std(ddof=1) * 1e9:.3f} ns" if len(rise_arr) > 1 else f"Std  rise time:               n/a (only one event)")
    else:
        print("No rise times collected — no statistics available.")
    print(f"Results written to: {OUTPUT_CSV}")
    print(f"Plots written to:   {PLOTS_FOLDER}/")


if __name__ == "__main__":
    main()
