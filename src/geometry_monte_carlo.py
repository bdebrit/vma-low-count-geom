from __future__ import annotations

import os
import pickle
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import pyroomacoustics as pra
import soundfile as sf
from scipy.signal import correlate
from tqdm import tqdm

from analysis_utils import add_stereo_signal


EPS = 1e-12


def coerce_stereo_2xN(signal: np.ndarray) -> np.ndarray:
    sig = np.asarray(signal)
    if sig.ndim == 1:
        return np.stack([sig, sig], axis=0)
    if sig.ndim == 2 and sig.shape[0] == 2:
        return sig
    if sig.ndim == 2 and sig.shape[1] == 2:
        return sig.T
    raise ValueError(f"Expected mono (N,), stereo (2,N) or stereo (N,2); got {sig.shape}")



def random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """Uniform random 3D rotation matrix from a random quaternion."""
    u1, u2, u3 = rng.random(3)
    q1 = np.sqrt(1.0 - u1) * np.sin(2.0 * np.pi * u2)
    q2 = np.sqrt(1.0 - u1) * np.cos(2.0 * np.pi * u2)
    q3 = np.sqrt(u1) * np.sin(2.0 * np.pi * u3)
    q4 = np.sqrt(u1) * np.cos(2.0 * np.pi * u3)
    x, y, z, w = q1, q2, q3, q4

    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)



def generate_trial_geometry(
    vms,
    center: Iterable[float],
    geometry: str,
    radius: float,
    num_mics: int,
    draw_seed: Optional[int] = None,
    random_rotate_tetra: bool = True,
    jitter_std_m: float = 0.0,
) -> np.ndarray:
    """
    Returns positions shaped (3, N) using the existing VirtualMicSimulation geometry
    functions, but adds Monte Carlo random rotation for the tetrahedral case.
    """
    center = np.asarray(center, dtype=float).reshape(3, 1)

    if geometry == "tetrahedral":
        mic_positions = vms.generate_array_geometry(center.flatten(), geometry, radius, num_mics)
        rel = mic_positions - center
        rng = np.random.default_rng(draw_seed)

        if random_rotate_tetra:
            rel = random_rotation_matrix(rng) @ rel

        if jitter_std_m > 0.0:
            rel = rel + rng.normal(scale=jitter_std_m, size=rel.shape)

        return rel + center

    if geometry == "spherical_random":
        return vms.generate_array_geometry(center.flatten(), geometry, radius, num_mics, seed=draw_seed)

    return vms.generate_array_geometry(center.flatten(), geometry, radius, num_mics)



def align_signals(ref: np.ndarray, est: np.ndarray, max_lag_samples: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Align estimate to reference via cross-correlation and return equal-length arrays.
    Positive lag means estimate lags reference and is shifted earlier.
    """
    ref = np.asarray(ref, dtype=float).flatten()
    est = np.asarray(est, dtype=float).flatten()

    n = min(len(ref), len(est))
    ref = ref[:n]
    est = est[:n]

    ref0 = ref - np.mean(ref)
    est0 = est - np.mean(est)

    corr = correlate(est0, ref0, mode="full", method="fft")
    lags = np.arange(-len(ref0) + 1, len(est0))

    if max_lag_samples is not None:
        keep = np.abs(lags) <= int(max_lag_samples)
        corr = corr[keep]
        lags = lags[keep]

    lag = int(lags[np.argmax(np.abs(corr))])

    if lag > 0:
        est_aligned = est[lag:]
        ref_aligned = ref[:len(est_aligned)]
    elif lag < 0:
        ref_aligned = ref[-lag:]
        est_aligned = est[:len(ref_aligned)]
    else:
        ref_aligned = ref
        est_aligned = est

    n = min(len(ref_aligned), len(est_aligned))
    return ref_aligned[:n], est_aligned[:n], lag



def fit_scalar_gain(ref: np.ndarray, est: np.ndarray) -> Tuple[np.ndarray, float]:
    """Least-squares scalar gain to match estimate level to reference."""
    denom = float(np.dot(est, est)) + EPS
    gain = float(np.dot(ref, est) / denom)
    return gain * est, gain



def crop_window(ref: np.ndarray, est: np.ndarray, fs: int, t_start: float = 0.25, t_end: Optional[float] = 4.75) -> Tuple[np.ndarray, np.ndarray]:
    i0 = max(0, int(round(t_start * fs)))
    i1 = min(len(ref), len(est)) if t_end is None else min(len(ref), len(est), int(round(t_end * fs)))
    if i1 <= i0:
        raise ValueError(f"Invalid analysis window: start={t_start}, end={t_end}")
    return ref[i0:i1], est[i0:i1]



def compute_metrics(
    ref_signal: np.ndarray,
    est_signal: np.ndarray,
    fs: int,
    *,
    analysis_start_s: float = 0.25,
    analysis_end_s: Optional[float] = 4.75,
    fft_size: int = 32768,
    fmin_hz: float = 20.0,
    fmax_hz: float = 20000.0,
    max_lag_s: float = 0.02,
    remove_linear_phase: bool = True,
) -> Dict[str, float]:
    """
    Corrected evaluation bundle for virtual mic comparisons.

    Key differences vs the original first-pass metrics:
      1) align signals first,
      2) fit scalar gain before error calculation,
      3) crop to a stable analysis window,
      4) compute spectral magnitude error in dB,
      5) compute phase error from the complex ratio and optionally remove residual
         linear phase (bulk delay) before averaging.
    """
    max_lag_samples = int(round(max_lag_s * fs)) if max_lag_s is not None else None
    ref_aligned, est_aligned, lag = align_signals(ref_signal, est_signal, max_lag_samples=max_lag_samples)
    est_aligned, gain = fit_scalar_gain(ref_aligned, est_aligned)

    ref_win, est_win = crop_window(ref_aligned, est_aligned, fs, t_start=analysis_start_s, t_end=analysis_end_s)

    error = ref_win - est_win
    mse = float(np.mean(error ** 2))
    snr = float(10.0 * np.log10(np.mean(ref_win ** 2) / (np.mean(error ** 2) + EPS)))
    corr = float(np.dot(ref_win, est_win) / ((np.linalg.norm(ref_win) * np.linalg.norm(est_win)) + EPS))

    window = np.hanning(len(ref_win))
    ref_fft = np.fft.rfft(ref_win * window, n=fft_size)
    est_fft = np.fft.rfft(est_win * window, n=fft_size)
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / fs)
    valid = (freqs >= fmin_hz) & (freqs <= fmax_hz)

    ref_mag = np.maximum(np.abs(ref_fft), EPS)
    est_mag = np.maximum(np.abs(est_fft), EPS)
    mag_err_db = np.abs(20.0 * np.log10(est_mag) - 20.0 * np.log10(ref_mag))
    mean_mag_err_db = float(np.mean(mag_err_db[valid]))

    phase_diff = np.unwrap(np.angle(est_fft[valid] * np.conj(ref_fft[valid])))
    if remove_linear_phase and len(phase_diff) >= 2:
        weights = np.sqrt(np.maximum(ref_mag[valid] * est_mag[valid], EPS))
        coeffs = np.polyfit(freqs[valid], phase_diff, deg=1, w=weights)
        phase_diff = phase_diff - np.polyval(coeffs, freqs[valid])

    phase_err = np.abs(np.angle(np.exp(1j * phase_diff)))
    mean_phase_err_rad = float(np.mean(phase_err))

    combined_score = float(mean_mag_err_db + mean_phase_err_rad - snr)

    return {
        "lag_samples": lag,
        "gain": gain,
        "mse": mse,
        "snr_db": snr,
        "correlation": corr,
        "freq_error_db": mean_mag_err_db,
        "phase_error_rad": mean_phase_err_rad,
        "combined_score": combined_score,
    }



def summarize_rankings(
    dataset: Dict[str, dict],
    fs: int,
    room_positions: dict,
    csv_path: str = "test_files/csv/ranking_all_permutations.csv",
    include_columns: Optional[Iterable[str]] = None,
    metric_kwargs: Optional[dict] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per_position_df, grouped_ranking_df)."""
    metric_kwargs = metric_kwargs or {}
    all_records = []

    for label, data in dataset.items():
        record = {"label": label}

        parts = [kv.split("=") for kv in label.split(",")]
        for k, v in parts:
            v = v.strip()
            if k in ["radius", "num_mics", "mic_array_order", "draw"]:
                try:
                    v = float(v) if "." in v else int(v)
                except ValueError:
                    pass
            record[k] = v

        metrics = compute_metrics(data["ref"], data["virtual"], fs, **metric_kwargs)
        record.update({
            "snr_db": round(metrics["snr_db"], 3),
            "freq_error_db": round(metrics["freq_error_db"], 3),
            "phase_error_rad": round(metrics["phase_error_rad"], 3),
            "combined_score": round(metrics["combined_score"], 3),
            "mse": round(metrics["mse"], 6),
            "correlation": round(metrics["correlation"], 4),
            "lag_samples": metrics["lag_samples"],
            "gain": round(metrics["gain"], 6),
        })

        record["ref_mic_position"] = data.get("ref_mic_position", "room_pos?")
        record["mic_array_position"] = data.get("mic_array_position", "room_fixed")

        try:
            ref_pos = np.array(data["ref_position"], dtype=float)
            array_pos = np.array(room_positions["mic_array_centre"], dtype=float)
            dist = np.linalg.norm(ref_pos - array_pos)
            record["euclidean_distance"] = round(float(dist), 3)
        except Exception:
            record["euclidean_distance"] = None

        all_records.append(record)

    per_position_df = pd.DataFrame(all_records)

    group_cols = list(include_columns or [
        "method", "num_mics", "geometry", "mic_array_order", "audio_channel_format", "radius", "draw"
    ])

    grouped = per_position_df.groupby(group_cols).agg({
        "snr_db": "mean",
        "freq_error_db": "mean",
        "phase_error_rad": "mean",
        "combined_score": "mean",
        "mse": "mean",
        "correlation": "mean",
        "euclidean_distance": "mean",
    }).reset_index()

    for c in ["snr_db", "freq_error_db", "phase_error_rad", "combined_score", "mse", "correlation", "euclidean_distance"]:
        if c in grouped.columns:
            grouped[c] = grouped[c].round(4)

    grouped = grouped.sort_values(by="combined_score", ascending=True).reset_index(drop=True)
    grouped["rank"] = np.arange(1, len(grouped) + 1)

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    per_position_df.to_csv("test_files/csv/summary_per_position.csv", index=False)
    grouped.to_csv(csv_path, index=False)

    return per_position_df, grouped



def summarize_phase_a_distribution(
    grouped_ranking_df: pd.DataFrame,
    csv_path: str = "test_files/csv/ranking_phase_a_distribution.csv",
) -> pd.DataFrame:
    """
    Aggregate per-draw results into geometry/method distributions so that tetrahedral
    and random spherical Monte Carlo clouds can be compared directly.
    """
    summary = grouped_ranking_df.groupby(["geometry", "method", "radius", "num_mics"]).agg({
        "snr_db": ["mean", "std", "median"],
        "freq_error_db": ["mean", "std", "median"],
        "phase_error_rad": ["mean", "std", "median"],
        "combined_score": ["mean", "std", "median"],
    })
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    summary.to_csv(csv_path, index=False)
    return summary



def run_phase_a_monte_carlo(
    vms,
    room_dims,
    test_signal,
    dataset_checkpoint_path,
    *,
    num_draws: int = 200,
    seed: int = 0,
    radius: float = 0.25,
    method_list=None,
    use_reflections: bool = False,
    absorption: float = 0.3,
    eval_radius: float = 1.0,
    random_rotate_tetra: bool = True,
    tetra_jitter_std_m: float = 0.0,
    metric_kwargs: Optional[dict] = None,
):
    """
    Monte Carlo:
      - compares tetrahedral and random spherical 4-mic layouts,
      - uses the existing room/evaluation-position structure,
      - evaluates each draw at 5 listener positions,
      - ranks using corrected freq/phase metrics.
    """
    fs = 48000
    method_list = method_list or ["mvdr", "delay_sum_time", "delay_sum_freq"]
    audio_format = "stereo"
    metric_kwargs = metric_kwargs or {}

    room_positions = vms.get_room_style_positions(room_dims)
    mic_array_centre = room_positions["mic_array_centre"]
    source_positions = room_positions["source_positions"]
    eval_positions = vms.get_room_evaluation_positions(room_positions["ref_mic_pos"], radius=eval_radius)

    if isinstance(test_signal, str) and test_signal.lower().endswith(".wav"):
        signal_data, file_fs = sf.read(test_signal)
        if file_fs != fs:
            raise ValueError(f"Expected {fs} Hz, got {file_fs}")
        signal_stereo = coerce_stereo_2xN(signal_data)
    elif isinstance(test_signal, np.ndarray):
        signal_stereo = coerce_stereo_2xN(test_signal)
    else:
        raise TypeError("test_signal must be a WAV file path or a NumPy array")

    dataset = {}
    index_by_config = {}

    # Draws are used for both geometries so tetrahedral can also be Monte-Carlo rotated.
    all_configs = []
    for draw_id in range(num_draws):
        all_configs.append(("tetrahedral", 4, draw_id))
        all_configs.append(("spherical_random", 4, draw_id))

    for geom, num_mics, draw_id in tqdm(all_configs, desc="Simulation corrected configs"):
        array_order = vms.estimate_array_order(geom, num_mics)
        draw_seed = seed + int(draw_id)

        for method in method_list:
            base_label = (
                f"geometry={geom},method={method},radius={radius},num_mics={num_mics},"
                f"mic_array_order={array_order},array=room_fixed,audio_channel_format={audio_format},draw={draw_id}"
            )
            index_by_config[base_label] = []

            mic_positions = generate_trial_geometry(
                vms=vms,
                center=mic_array_centre,
                geometry=geom,
                radius=radius,
                num_mics=num_mics,
                draw_seed=draw_seed,
                random_rotate_tetra=random_rotate_tetra,
                jitter_std_m=tetra_jitter_std_m if geom == "tetrahedral" else 0.0,
            )

            for i, ref_position in enumerate(eval_positions):
                room = vms.create_simulation_room(
                    room_dims,
                    fs,
                    absorption=absorption,
                    max_order=5,
                    use_reflections=use_reflections,
                )

                add_stereo_signal(room, signal_stereo, fs, source_positions[0], source_positions[1])
                room.add_microphone_array(pra.MicrophoneArray(mic_positions, fs))
                room.add_microphone_array(pra.MicrophoneArray(np.array(ref_position).reshape(3, 1), fs))

                room.compute_rir()
                room.simulate()

                ref_signal = room.mic_array.signals[-1]
                virtual_signal = vms.compute_virtual_microphone(
                    room, method, np.array(ref_position), mic_positions
                )[:len(ref_signal)]

                label = f"{base_label},ref=room_pos{i}"
                index_by_config[base_label].append(label)
                dataset[label] = {
                    "ref": ref_signal,
                    "virtual": virtual_signal,
                    "audio_channel_format": audio_format,
                    "geometry": geom,
                    "method": method,
                    "radius": radius,
                    "num_mics": num_mics,
                    "mic_array_order": array_order,
                    "ref_position": ref_position,
                    "src_position": source_positions,
                    "ref_mic_position": f"room_pos{i}",
                    "mic_array_position": "room_fixed",
                    "draw": draw_id,
                }

    per_position_df, ranking_df = summarize_rankings(
        dataset=dataset,
        fs=fs,
        room_positions=room_positions,
        csv_path="test_files/csv/ranking_all_permutations.csv",
        include_columns=["method", "num_mics", "geometry", "mic_array_order", "audio_channel_format", "radius", "draw"],
        metric_kwargs=metric_kwargs,
    )

    distribution_df = summarize_phase_a_distribution(ranking_df)

    os.makedirs(os.path.dirname(dataset_checkpoint_path), exist_ok=True)
    with open(dataset_checkpoint_path, "wb") as f:
        pickle.dump({
            "dataset": dataset,
            "per_position_df": per_position_df,
            "ranking_df": ranking_df,
            "distribution_df": distribution_df,
            "room_dims": room_dims,
            "signal_stereo": signal_stereo,
            "fs": fs,
            "index_by_config": index_by_config,
            "phase_a": {
                "num_draws": num_draws,
                "seed": seed,
                "radius": radius,
                "methods": method_list,
                "use_reflections": use_reflections,
                "absorption": absorption,
                "eval_radius": eval_radius,
                "random_rotate_tetra": random_rotate_tetra,
                "tetra_jitter_std_m": tetra_jitter_std_m,
                "metric_kwargs": metric_kwargs,
            },
        }, f)

    print(f"Simulation checkpoint saved to {dataset_checkpoint_path}")
    return per_position_df, ranking_df, distribution_df


if __name__ == "__main__":
    # Example usage against the existing project structure.
    from virtual_mic_simulation import VirtualMicSimulation

    fs = 48000
    room_dims = [12, 10, 4.0]
    dataset_checkpoint_path = "test_files/bin/checkpoint_geometry_monte_carlo.pkl"

    # 5-second log sweep, stereo duplicated
    t = np.linspace(0, 5.0, int(5.0 * fs), endpoint=False)
    k = np.log(20000 / 20) / 5.0
    mono = np.sin(2.0 * np.pi * 20 * (np.exp(k * t) - 1.0) / k)
    stereo = np.stack([mono, mono], axis=0)

    vms = VirtualMicSimulation(dataset_checkpoint_path, room_dims)
    run_phase_a_monte_carlo(
        vms=vms,
        room_dims=room_dims,
        test_signal=stereo,
        dataset_checkpoint_path=dataset_checkpoint_path,
        num_draws=50,
        seed=0,
        radius=0.1,
        method_list=["mvdr", "delay_sum_time", "delay_sum_freq"],
        use_reflections=False,
        random_rotate_tetra=True,
        tetra_jitter_std_m=0.0,
        metric_kwargs={
            "analysis_start_s": 0.25,
            "analysis_end_s": 4.75,
            "fft_size": 32768,
            "fmin_hz": 20.0,
            "fmax_hz": 20000.0,
            "max_lag_s": 0.02,
            "remove_linear_phase": True,
        },
    )
