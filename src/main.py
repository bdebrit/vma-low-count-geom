from analysis_utils import generate_test_signal, save_signal_to_wav
from virtual_mic_simulation import VirtualMicSimulation
from geometry_monte_carlo import (
    REGULAR_TETRAHEDRON,
    TRIANGULAR_PYRAMID_3PLUS1,
    RANDOM_SPHERICAL,
    GEOMETRY_DISPLAY_NAMES,
    generate_trial_geometry,
    plot_best_geometry_overlays,
    run_phase_a_monte_carlo,
)
import numpy as np
import matplotlib.pyplot as plt

if __name__ == "__main__":
    fs = 48000
    room_dims = [12, 10, 4.0]

    # Monte settings
    MONTE_CARLO_NUM_DRAWS = 200
    MONTE_CARLO_SEED = 0
    MIC_RADIUS = 0.1
    USE_REFLECTIONS = False
    METHODS = ["mvdr", "delay_sum_time", "delay_sum_freq"]
    GEOMETRIES = [REGULAR_TETRAHEDRON, TRIANGULAR_PYRAMID_3PLUS1, RANDOM_SPHERICAL]
    FORCE_RERUN = True
    RANDOM_ROTATE_FIXED_GEOMETRIES = False

    dataset_checkpoint_path = "test_files/bin/checkpoint_geometry_monte_carlo.pkl"
    output_sweep_path = "test_files/wav_inputs/test_sweep.wav"

    metric_kwargs = {
        "analysis_start_s": 0.25,
        "analysis_end_s": 4.75,
        "fft_size": 32768,
        "fmin_hz": 20.0,
        "fmax_hz": 20000.0,
        "max_lag_s": 0.02,
        "remove_linear_phase": True,
    }

    # === Generate and save test signal ===
    signal = generate_test_signal(
        signal_type="sine_sweep_log",
        duration=5.0,
        fs=fs,
        f_start=20,
        f_end=20000,
        apply_fade=True,
        preview=False,
    )[0]

    stereo = np.asarray(signal, dtype=float)
    save_signal_to_wav(output_sweep_path, stereo, fs)

    # === Virtual mic setup ===
    vms = VirtualMicSimulation(dataset_checkpoint_path, room_dims)
    room_positions = vms.get_room_style_positions(room_dims)
    eval_positions = vms.get_room_evaluation_positions(room_positions["ref_mic_pos"], radius=1.0)

    # Plot reference layouts for all geometries
    for geom in GEOMETRIES:
        mic_positions = generate_trial_geometry(
            center=room_positions["mic_array_centre"],
            geometry=geom,
            radius=MIC_RADIUS,
            draw_seed=MONTE_CARLO_SEED,
            random_rotate=False,
            jitter_std_m=0.0,
            vms=vms,
        )
        vms.plot_room_configuration(
            room_positions=room_positions,
            eval_positions=eval_positions,
            mic_positions=mic_positions,
            room_dims=room_dims,
            title=f"{GEOMETRY_DISPLAY_NAMES[geom]} Reference Layout",
        )


    expected_geometry_runs = sum(MONTE_CARLO_NUM_DRAWS if g == RANDOM_SPHERICAL else 1 for g in GEOMETRIES)
    print(f"\nGeometry runs scheduled: {expected_geometry_runs} "
          f"(fixed geometries once each, random spherical {MONTE_CARLO_NUM_DRAWS} draws)")

    per_position_df, ranking_df, distribution_df, plot_data = run_phase_a_monte_carlo(
        vms=vms,
        room_dims=room_dims,
        test_signal=stereo,
        dataset_checkpoint_path=dataset_checkpoint_path,
        num_draws=MONTE_CARLO_NUM_DRAWS,
        seed=MONTE_CARLO_SEED,
        radius=MIC_RADIUS,
        method_list=METHODS,
        use_reflections=USE_REFLECTIONS,
        geometry_names=GEOMETRIES,
        random_rotate=True,
        random_rotate_fixed_geometries=RANDOM_ROTATE_FIXED_GEOMETRIES,
        jitter_std_m=0.0,
        metric_kwargs=metric_kwargs,
        force_rerun=FORCE_RERUN,
        save_every_config=True,
    )

    print("\nTop 10 simulation results:")
    print(ranking_df.head(10))

    print("\nBest result per geometry:")
    for geom in GEOMETRIES:
        best = ranking_df[ranking_df["geometry"] == geom].sort_values("combined_score").iloc[0]
        print(
            f"{GEOMETRY_DISPLAY_NAMES[geom]} | method={best['method']} | draw={int(best['draw'])} | "
            f"score={best['combined_score']:.4f} | snr={best['snr_db']:.4f} dB | "
            f"mag={best['freq_error_db']:.4f} dB | phase={best['phase_error_rad']:.4f} rad"
        )

    plot_best_geometry_overlays(
        ranking_df,
        plot_data,
        geometry_names=GEOMETRIES,
        output_png="graphs/regular_tetrahedron_vs_triangular_pyramid_vs_random_spherical.png",
        output_svg="graphs/regular_tetrahedron_vs_triangular_pyramid_vs_random_spherical.svg",
        title_prefix="Regular Tetrahedron vs Triangular Pyramid (3+1) vs Random Spherical",
    )

    print("\nDistribution summary:")
    print(distribution_df)

    plt.show()
