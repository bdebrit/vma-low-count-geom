from analysis_utils import generate_test_signal, save_signal_to_wav
from virtual_mic_simulation import VirtualMicSimulation
from geometry_monte_carlo import run_phase_a_monte_carlo
import numpy as np
import pickle
import matplotlib.pyplot as plt

if __name__ == "__main__":
    # === Config ===
    fs = 48000
    room_dims = [12, 10, 4.0]  # [X, Y, Z] in meters

    # Monte settings
    MONTE_CARLO_NUM_DRAWS = 1
    MONTE_CARLO_SEED = 0
    MIC_RADIUS = 0.1
    USE_REFLECTIONS = False
    METHODS = ['mvdr', 'delay_sum_time', 'delay_sum_freq']

    dataset_checkpoint_path = "test_files/bin/checkpoint_geometry_monte_carlo.pkl"
    output_sweep_path = "test_files/wav_inputs/test_sweep.wav"

    # Corrected metric settings
    metric_kwargs = {
        "analysis_start_s": 0.25,
        "analysis_end_s": 4.75,
        "fft_size": 32768,
        "fmin_hz": 20.0,
        "fmax_hz": 20000.0,
        "max_lag_s": 0.02,
        "remove_linear_phase": True,
    }

    # === Generate and Save Test Signal ===
    signal = generate_test_signal(
        signal_type='sine_sweep_log',
        duration=5.0,
        fs=fs,
        f_start=20,
        f_end=20000,
        apply_fade=True,
        preview=False,
    )[0]

    stereo = np.column_stack([signal, signal])
    save_signal_to_wav(output_sweep_path, stereo, fs)

    # === Virtual Mic Setup ===
    vms = VirtualMicSimulation(dataset_checkpoint_path, room_dims)
    room_positions = vms.get_room_style_positions(room_dims)
    eval_positions = vms.get_room_evaluation_positions(room_positions['ref_mic_pos'], radius=1.0)

    mic_positions = vms.generate_array_geometry(room_positions['mic_array_centre'], 'tetrahedral', MIC_RADIUS, 4)
    vms.plot_room_configuration(
        room_positions=room_positions,
        eval_positions=eval_positions,
        mic_positions=mic_positions,
        room_dims=room_dims,
        title="Tetrahedral Reference Layout"
    )

    # === Monte Carlo Simulation===
    per_position_df, ranking_df, distribution_df = run_phase_a_monte_carlo(
        vms=vms,
        room_dims=room_dims,
        test_signal=stereo,
        dataset_checkpoint_path=dataset_checkpoint_path,
        num_draws=MONTE_CARLO_NUM_DRAWS,
        seed=MONTE_CARLO_SEED,
        radius=MIC_RADIUS,
        method_list=METHODS,
        use_reflections=USE_REFLECTIONS,
        random_rotate_tetra=True,
        tetra_jitter_std_m=0.0,
        metric_kwargs=metric_kwargs,
    )

    print("\nTop 10 Simulation results:")
    print(ranking_df.head(10))

    print("\nDistribution summary:")
    print(distribution_df)

    plt.show()
