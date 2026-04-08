from __future__ import annotations

import os
import pickle
from typing import Dict, Iterable, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyroomacoustics as pra
import soundfile as sf
from scipy.signal import correlate
from tqdm import tqdm

from analysis_utils import add_stereo_signal

EPS = 1e-12

# Geometry names used in reporting / CSVs / plots
REGULAR_TETRAHEDRON = "regular_tetrahedron"
TRIANGULAR_PYRAMID_3PLUS1 = "triangular_pyramid_3plus1"
RANDOM_SPHERICAL = "spherical_random"

GEOMETRY_DISPLAY_NAMES = {
    REGULAR_TETRAHEDRON: "Regular Tetrahedron",
    TRIANGULAR_PYRAMID_3PLUS1: "Triangular Pyramid (3+1)",
    RANDOM_SPHERICAL: "Random Spherical",
}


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



def generate_regular_tetrahedron(center: Iterable[float], radius: float) -> np.ndarray:
    """
    Four vertices of a regular tetrahedron on a sphere of radius `radius`.
    Returns shape (3, 4).
    """
    center = np.asarray(center, dtype=float).reshape(3, 1)
    scale = radius / np.sqrt(3.0)
    rel = scale * np.array([
        [1.0, 1.0, 1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [1.0, -1.0, -1.0],
    ], dtype=float).T
    return rel + center



def generate_triangular_pyramid_3plus1(center: Iterable[float], radius: float) -> np.ndarray:
    """
    3 microphones on an xy-plane ring (120° apart) plus 1 microphone on +z.
    All 4 microphones lie on a sphere of radius `radius`.
    Returns shape (3, 4).
    """
    center = np.asarray(center, dtype=float).reshape(3, 1)
    rel = radius * np.array([
        [1.0, -0.5, -0.5, 0.0],
        [0.0, np.sqrt(3.0) / 2.0, -np.sqrt(3.0) / 2.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)
    return rel + center



def generate_trial_geometry(
    center: Iterable[float],
    geometry: str,
    radius: float,
    draw_seed: Optional[int] = None,
    random_rotate: bool = True,
    jitter_std_m: float = 0.0,
    vms=None,
) -> np.ndarray:
    """
    Generate one trial geometry for the Monte Carlo sweep.
    Returns microphone positions of shape (3, 4).
    """
    center = np.asarray(center, dtype=float).reshape(3, 1)

    if geometry in ("tetrahedral", REGULAR_TETRAHEDRON):
        mic_positions = generate_regular_tetrahedron(center.flatten(), radius)
        geometry = REGULAR_TETRAHEDRON
    elif geometry == TRIANGULAR_PYRAMID_3PLUS1:
        mic_positions = generate_triangular_pyramid_3plus1(center.flatten(), radius)
    elif geometry == RANDOM_SPHERICAL:
        if vms is None:
            raise ValueError("vms must be provided for spherical_random geometry generation")
        return vms.generate_array_geometry(
            center.flatten(),
            geometry_type="spherical_random",
            radius=radius,
            num_mics=4,
            seed=draw_seed,
        )
    else:
        raise ValueError(f"Unsupported geometry: {geometry}")

    rel = mic_positions - center
    rng = np.random.default_rng(draw_seed)

    if random_rotate:
        rel = random_rotation_matrix(rng) @ rel

    if jitter_std_m > 0.0:
        rel = rel + rng.normal(scale=jitter_std_m, size=rel.shape)

    return rel + center



def align_signals(
    ref: np.ndarray,
    est: np.ndarray,
    max_lag_samples: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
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
    denom = float(np.dot(est, est)) + EPS
    gain = float(np.dot(ref, est) / denom)
    return gain * est, gain



def crop_window(
    ref: np.ndarray,
    est: np.ndarray,
    fs: int,
    t_start: float = 0.25,
    t_end: Optional[float] = 4.75,
) -> Tuple[np.ndarray, np.ndarray]:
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
) -> Dict[str, object]:
    """Compute scalar metrics plus full frequency/phase error curves."""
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

    freqs_valid = freqs[valid]
    ref_mag = np.maximum(np.abs(ref_fft), EPS)
    est_mag = np.maximum(np.abs(est_fft), EPS)
    mag_err_db = np.abs(20.0 * np.log10(est_mag) - 20.0 * np.log10(ref_mag))
    mag_err_db_valid = mag_err_db[valid]
    mean_mag_err_db = float(np.mean(mag_err_db_valid))

    phase_diff = np.unwrap(np.angle(est_fft[valid] * np.conj(ref_fft[valid])))
    if remove_linear_phase and len(phase_diff) >= 2:
        weights = np.sqrt(np.maximum(ref_mag[valid] * est_mag[valid], EPS))
        coeffs = np.polyfit(freqs_valid, phase_diff, deg=1, w=weights)
        phase_diff = phase_diff - np.polyval(coeffs, freqs_valid)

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
        "freqs_hz": freqs_valid.astype(np.float32),
        "mag_error_db_curve": mag_err_db_valid.astype(np.float32),
        "phase_error_rad_curve": phase_err.astype(np.float32),
    }



def _backfill_analysis_if_missing(dataset: Dict[str, dict], fs: int, metric_kwargs: dict) -> None:
    for _, data in dataset.items():
        if "analysis" not in data:
            data["analysis"] = compute_metrics(data["ref"], data["virtual"], fs, **metric_kwargs)
        if "config_label" not in data:
            label = data.get("label")
            if label and ",ref=" in label:
                data["config_label"] = label.rsplit(",ref=", 1)[0]



def summarize_rankings(
    dataset: Dict[str, dict],
    room_positions: dict,
    csv_path: str = "test_files/csv/ranking_all_permutations.csv",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    all_records = []

    for label, data in dataset.items():
        analysis = data["analysis"]
        record = {
            "label": label,
            "config_label": data.get("config_label", label.rsplit(",ref=", 1)[0]),
            "geometry": data.get("geometry"),
            "method": data.get("method"),
            "radius": data.get("radius"),
            "num_mics": data.get("num_mics"),
            "mic_array_order": data.get("mic_array_order"),
            "audio_channel_format": data.get("audio_channel_format", "stereo"),
            "draw": data.get("draw"),
            "snr_db": round(float(analysis["snr_db"]), 4),
            "freq_error_db": round(float(analysis["freq_error_db"]), 4),
            "phase_error_rad": round(float(analysis["phase_error_rad"]), 4),
            "combined_score": round(float(analysis["combined_score"]), 4),
            "mse": round(float(analysis["mse"]), 6),
            "correlation": round(float(analysis["correlation"]), 4),
            "lag_samples": int(analysis["lag_samples"]),
            "gain": round(float(analysis["gain"]), 6),
            "ref_mic_position": data.get("ref_mic_position", "room_pos?"),
            "mic_array_position": data.get("mic_array_position", "room_fixed"),
        }

        try:
            ref_pos = np.array(data["ref_position"], dtype=float)
            array_pos = np.array(room_positions["mic_array_centre"], dtype=float)
            dist = np.linalg.norm(ref_pos - array_pos)
            record["euclidean_distance"] = round(float(dist), 3)
        except Exception:
            record["euclidean_distance"] = None

        all_records.append(record)

    per_position_df = pd.DataFrame(all_records)

    grouped = per_position_df.groupby([
        "config_label", "method", "num_mics", "geometry", "mic_array_order",
        "audio_channel_format", "radius", "draw"
    ]).agg({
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



def summarize_distribution(
    grouped_ranking_df: pd.DataFrame,
    csv_path: str = "test_files/csv/ranking_distribution.csv",
) -> pd.DataFrame:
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



def build_plot_data(dataset: Dict[str, dict]) -> Dict[str, dict]:
    plot_data: Dict[str, dict] = {}
    grouped_entries: Dict[str, list] = {}

    for label, entry in dataset.items():
        config_label = entry.get("config_label", label.rsplit(",ref=", 1)[0])
        grouped_entries.setdefault(config_label, []).append(entry)

    for config_label, entries in grouped_entries.items():
        entries = sorted(entries, key=lambda e: e.get("ref_mic_position", "room_pos0"))
        freqs = np.asarray(entries[0]["analysis"]["freqs_hz"])
        mag_curves = np.stack([np.asarray(e["analysis"]["mag_error_db_curve"]) for e in entries], axis=0)
        phase_curves = np.stack([np.asarray(e["analysis"]["phase_error_rad_curve"]) for e in entries], axis=0)

        plot_data[config_label] = {
            "geometry": entries[0].get("geometry"),
            "method": entries[0].get("method"),
            "draw": entries[0].get("draw"),
            "freqs_hz": freqs.astype(np.float32),
            "mag_error_db_per_position": mag_curves.astype(np.float32),
            "phase_error_rad_per_position": phase_curves.astype(np.float32),
            "avg_mag_error_db": np.mean(mag_curves, axis=0).astype(np.float32),
            "avg_phase_error_rad": np.mean(phase_curves, axis=0).astype(np.float32),
        }

    return plot_data



def _select_best_row_for_geometry(ranking_df: pd.DataFrame, geometry: str) -> pd.Series:
    subset = ranking_df[ranking_df["geometry"] == geometry].sort_values("combined_score", ascending=True)
    if subset.empty:
        raise ValueError(f"No rows found for geometry '{geometry}'")
    return subset.iloc[0]



def plot_best_geometry_overlays(
    ranking_df: pd.DataFrame,
    plot_data: Dict[str, dict],
    geometry_names: Sequence[str],
    output_png: str = "graphs/geometry_comparison.png",
    output_svg: Optional[str] = "graphs/geometry_comparison.svg",
    title_prefix: str = "Best-Per-Geometry Comparison",
) -> None:
    rows = [_select_best_row_for_geometry(ranking_df, g) for g in geometry_names]

    os.makedirs(os.path.dirname(output_png), exist_ok=True)

    fig, axs = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    linestyles = ["-", "--", "-.", ":"]

    for idx, row in enumerate(rows):
        cfg = plot_data[row["config_label"]]
        geometry_name = GEOMETRY_DISPLAY_NAMES.get(row["geometry"], row["geometry"])
        label = f"{geometry_name} | {row['method']}"
        if row["geometry"] == RANDOM_SPHERICAL:
            label += f" | draw={int(row['draw'])}"
        axs[0].plot(cfg["freqs_hz"], cfg["avg_mag_error_db"], linestyle=linestyles[idx % len(linestyles)], label=label)
        axs[1].plot(cfg["freqs_hz"], cfg["avg_phase_error_rad"], linestyle=linestyles[idx % len(linestyles)], label=label)

    axs[0].set_xscale("log")
    axs[0].set_ylabel("Magnitude Error (dB)")
    axs[0].set_title(f"{title_prefix}: Frequency Error")
    axs[0].grid(True, which="both", linestyle="--", linewidth=0.5)
    axs[0].legend()

    axs[1].set_xscale("log")
    axs[1].set_xlabel("Frequency (Hz)")
    axs[1].set_ylabel("Phase Error (rad)")
    axs[1].set_title(f"{title_prefix}: Phase Error")
    axs[1].grid(True, which="both", linestyle="--", linewidth=0.5)
    axs[1].legend()

    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    if output_svg:
        plt.savefig(output_svg, bbox_inches="tight")



def _checkpoint_is_compatible(
    checkpoint: dict,
    geometries: Sequence[str],
    method_list: Sequence[str],
    num_draws: int,
    radius: float,
    random_rotate_fixed_geometries: bool = False,
) -> bool:
    phase_a = checkpoint.get("phase_a", {})
    old_geometries = tuple(phase_a.get("geometries", []))
    return (
        old_geometries == tuple(geometries)
        and tuple(phase_a.get("methods", [])) == tuple(method_list)
        and int(phase_a.get("num_draws", -1)) == int(num_draws)
        and float(phase_a.get("radius", -1.0)) == float(radius)
        and bool(phase_a.get("random_rotate_fixed_geometries", False)) == bool(random_rotate_fixed_geometries)
    )



def run_phase_a_monte_carlo(
    vms,
    room_dims,
    test_signal,
    dataset_checkpoint_path,
    *,
    num_draws: int = 3,
    seed: int = 0,
    radius: float = 0.25,
    method_list=None,
    use_reflections: bool = False,
    absorption: float = 0.3,
    eval_radius: float = 1.0,
    random_rotate: bool = True,
    random_rotate_fixed_geometries: bool = False,
    jitter_std_m: float = 0.0,
    geometry_names: Optional[Sequence[str]] = None,
    metric_kwargs: Optional[dict] = None,
    force_rerun: bool = False,
    save_every_config: bool = True,
):
    """
    Compare multiple low-count 4-mic geometries using the same room/evaluation-position
    structure, saving full scalar metrics plus frequency/phase error curves.
    """
    fs = 48000
    method_list = list(method_list or ["mvdr", "delay_sum_time", "delay_sum_freq"])
    geometry_names = list(geometry_names or [REGULAR_TETRAHEDRON, TRIANGULAR_PYRAMID_3PLUS1])
    metric_kwargs = metric_kwargs or {}
    audio_format = "stereo"

    if isinstance(test_signal, str) and test_signal.lower().endswith(".wav"):
        signal_data, file_fs = sf.read(test_signal)
        if file_fs != fs:
            raise ValueError(f"Expected {fs} Hz, got {file_fs}")
        signal_stereo = coerce_stereo_2xN(signal_data)
    elif isinstance(test_signal, np.ndarray):
        signal_stereo = coerce_stereo_2xN(test_signal)
    else:
        raise TypeError("test_signal must be a WAV file path or a NumPy array")

    if os.path.exists(dataset_checkpoint_path) and not force_rerun:
        with open(dataset_checkpoint_path, "rb") as f:
            checkpoint = pickle.load(f)
        if _checkpoint_is_compatible(
            checkpoint,
            geometry_names,
            method_list,
            num_draws,
            radius,
            random_rotate_fixed_geometries=random_rotate_fixed_geometries,
        ):
            dataset = checkpoint["dataset"]
            _backfill_analysis_if_missing(dataset, fs, metric_kwargs)
            per_position_df, ranking_df = summarize_rankings(dataset, vms.get_room_style_positions(room_dims))
            distribution_df = summarize_distribution(ranking_df)
            plot_data = build_plot_data(dataset)
            checkpoint.update({
                "dataset": dataset,
                "per_position_df": per_position_df,
                "ranking_df": ranking_df,
                "distribution_df": distribution_df,
                "plot_data": plot_data,
            })
            with open(dataset_checkpoint_path, "wb") as f:
                pickle.dump(checkpoint, f)
            print(f"Loaded compatible checkpoint from {dataset_checkpoint_path}")
            return per_position_df, ranking_df, distribution_df, plot_data

    room_positions = vms.get_room_style_positions(room_dims)
    mic_array_centre = room_positions["mic_array_centre"]
    source_positions = room_positions["source_positions"]
    eval_positions = vms.get_room_evaluation_positions(room_positions["ref_mic_pos"], radius=eval_radius)

    dataset: Dict[str, dict] = {}
    index_by_config: Dict[str, list] = {}

    all_configs = []
    for geom in geometry_names:
        if geom == RANDOM_SPHERICAL:
            for draw_id in range(num_draws):
                all_configs.append((geom, 4, draw_id))
        else:
            # Fixed geometries are run once each.
            all_configs.append((geom, 4, 0))

    def save_checkpoint() -> None:
        per_position_df, ranking_df = summarize_rankings(dataset, room_positions)
        distribution_df = summarize_distribution(ranking_df)
        plot_data = build_plot_data(dataset)
        payload = {
            "dataset": dataset,
            "per_position_df": per_position_df,
            "ranking_df": ranking_df,
            "distribution_df": distribution_df,
            "plot_data": plot_data,
            "room_dims": room_dims,
            "signal_stereo": signal_stereo,
            "fs": fs,
            "index_by_config": index_by_config,
            "phase_a": {
                "num_draws": num_draws,
                "seed": seed,
                "radius": radius,
                "methods": method_list,
                "geometries": geometry_names,
                "use_reflections": use_reflections,
                "absorption": absorption,
                "eval_radius": eval_radius,
                "random_rotate": random_rotate,
                "random_rotate_fixed_geometries": random_rotate_fixed_geometries,
                "jitter_std_m": jitter_std_m,
                "metric_kwargs": metric_kwargs,
            },
        }
        os.makedirs(os.path.dirname(dataset_checkpoint_path), exist_ok=True)
        with open(dataset_checkpoint_path, "wb") as f:
            pickle.dump(payload, f)
        return per_position_df, ranking_df, distribution_df, plot_data

    for geom, num_mics, draw_id in tqdm(all_configs, desc="Simulation configs"):
        array_order = 1
        draw_seed = seed + int(draw_id)

        for method in method_list:
            base_label = (
                f"geometry={geom},method={method},radius={radius},num_mics={num_mics},"
                f"mic_array_order={array_order},array=room_fixed,audio_channel_format={audio_format},draw={draw_id}"
            )
            index_by_config[base_label] = []

            use_random_rotate = random_rotate if geom == RANDOM_SPHERICAL else random_rotate_fixed_geometries
            mic_positions = generate_trial_geometry(
                center=mic_array_centre,
                geometry=geom,
                radius=radius,
                draw_seed=draw_seed,
                random_rotate=use_random_rotate,
                jitter_std_m=jitter_std_m,
                vms=vms,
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

                analysis = compute_metrics(ref_signal, virtual_signal, fs, **metric_kwargs)
                label = f"{base_label},ref=room_pos{i}"
                index_by_config[base_label].append(label)
                dataset[label] = {
                    "label": label,
                    "config_label": base_label,
                    "ref": ref_signal,
                    "virtual": virtual_signal,
                    "analysis": analysis,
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

            if save_every_config:
                save_checkpoint()

    per_position_df, ranking_df, distribution_df, plot_data = save_checkpoint()
    print(f"Simulation checkpoint saved to {dataset_checkpoint_path}")
    return per_position_df, ranking_df, distribution_df, plot_data


if __name__ == "__main__":
    from virtual_mic_simulation import VirtualMicSimulation

    fs = 48000
    room_dims = [12, 10, 4.0]
    dataset_checkpoint_path = "test_files/bin/checkpoint_geometry_monte_carlo.pkl"

    t = np.linspace(0, 5.0, int(5.0 * fs), endpoint=False)
    k = np.log(20000 / 20) / 5.0
    mono = np.sin(2.0 * np.pi * 20 * (np.exp(k * t) - 1.0) / k)
    stereo = np.stack([mono, mono], axis=0)

    vms = VirtualMicSimulation(dataset_checkpoint_path, room_dims)
    _, ranking_df, _, plot_data = run_phase_a_monte_carlo(
        vms=vms,
        room_dims=room_dims,
        test_signal=stereo,
        dataset_checkpoint_path=dataset_checkpoint_path,
        num_draws=3,
        seed=0,
        radius=0.1,
        method_list=["mvdr", "delay_sum_time", "delay_sum_freq"],
        use_reflections=False,
        geometry_names=[REGULAR_TETRAHEDRON, TRIANGULAR_PYRAMID_3PLUS1],
        metric_kwargs={
            "analysis_start_s": 0.25,
            "analysis_end_s": 4.75,
            "fft_size": 32768,
            "fmin_hz": 20.0,
            "fmax_hz": 20000.0,
            "max_lag_s": 0.02,
            "remove_linear_phase": True,
        },
        force_rerun=True,
        random_rotate_fixed_geometries=False,
    )

    plot_best_geometry_overlays(
        ranking_df,
        plot_data,
        geometry_names=[REGULAR_TETRAHEDRON, TRIANGULAR_PYRAMID_3PLUS1],
        output_png="graphs/geometry_comparison.png",
        output_svg="graphs/geometry_comparison.svg",
        title_prefix="Regular Tetrahedron vs Triangular Pyramid (3+1)",
    )
