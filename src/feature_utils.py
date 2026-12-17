import numpy as np
import pandas as pd

WINDOW_SIZE = 50   # ~0.33 sec window at ~150 Hz
STEP_SIZE = 50

SENSOR_COLS = [
    "gyro_x", "gyro_y", "gyro_z",
    "acc_x", "acc_y", "acc_z",
    "motor_1", "motor_2", "motor_3", "motor_4",
    "bat_voltage", "bat_current",
]


def extract_window_features(win: pd.DataFrame) -> dict:
    """Single sliding window se 60 statistical, motor-symmetry aur FFT features nikalta hai."""
    feat = {}

    # 1. Statistical features (12 sensors x 4 = 48 features)
    for col in SENSOR_COLS:
        vals = win[col].to_numpy(dtype=float)
        feat[f"{col}_mean"] = float(np.mean(vals))
        feat[f"{col}_std"] = float(np.std(vals))
        feat[f"{col}_min"] = float(np.min(vals))
        feat[f"{col}_max"] = float(np.max(vals))

    # 2. IMU Vibration & Gyro Energy features
    gx = win["gyro_x"].to_numpy(dtype=float)
    gy = win["gyro_y"].to_numpy(dtype=float)
    gz = win["gyro_z"].to_numpy(dtype=float)
    feat["gyro_mag_rms"] = float(np.sqrt(np.mean(gx**2 + gy**2 + gz**2)))

    ax = win["acc_x"].to_numpy(dtype=float)
    ay = win["acc_y"].to_numpy(dtype=float)
    az = win["acc_z"].to_numpy(dtype=float)
    ax_ac = ax - np.mean(ax)
    ay_ac = ay - np.mean(ay)
    az_ac = az - np.mean(az)
    feat["acc_vib_rms"] = float(np.sqrt(np.mean(ax_ac**2 + ay_ac**2 + az_ac**2)))

    # 3. All-4-Motor Symmetry features (exact motor pinpointing ke liye)
    motors = win[["motor_1", "motor_2", "motor_3", "motor_4"]].to_numpy(dtype=float)
    feat["motor_spread_mean"] = float(np.mean(np.max(motors, axis=1) - np.min(motors, axis=1)))
    for i in range(4):
        other_cols = [j for j in range(4) if j != i]
        feat[f"motor_{i + 1}_vs_others"] = float(
            np.mean(motors[:, i] - np.mean(motors[:, other_cols], axis=1))
        )

    # 4. Electrical Power feature
    power = win["bat_voltage"].to_numpy(dtype=float) * win["bat_current"].to_numpy(dtype=float)
    feat["bat_power_mean"] = float(np.mean(power))

    # 5. FFT Frequency-Domain Vibration features (Exp 07 & Exp 08 compatible)
    times = win["time_sec"].to_numpy(dtype=float)
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    fs = (1.0 / dt) if dt > 1e-6 else 150.0
    n_pts = len(ax_ac)
    freqs = np.fft.rfftfreq(n_pts, d=1.0 / fs)

    acc_fft_mag = (
        np.abs(np.fft.rfft(ax_ac))
        + np.abs(np.fft.rfft(ay_ac))
        + np.abs(np.fft.rfft(az_ac))
    ) / n_pts

    if len(acc_fft_mag) > 1:
        peak_idx = int(np.argmax(acc_fft_mag[1:])) + 1
        feat["acc_fft_peak_freq_hz"] = float(freqs[peak_idx])
        feat["acc_fft_peak_mag"] = float(acc_fft_mag[peak_idx])
        feat["acc_fft_energy"] = float(np.sum(acc_fft_mag[1:] ** 2))
    else:
        feat["acc_fft_peak_freq_hz"] = 0.0
        feat["acc_fft_peak_mag"] = 0.0
        feat["acc_fft_energy"] = 0.0

    gx_ac = gx - np.mean(gx)
    gy_ac = gy - np.mean(gy)
    gz_ac = gz - np.mean(gz)
    gyro_fft_mag = (
        np.abs(np.fft.rfft(gx_ac))
        + np.abs(np.fft.rfft(gy_ac))
        + np.abs(np.fft.rfft(gz_ac))
    ) / n_pts
    feat["gyro_fft_peak_mag"] = (
        float(np.max(gyro_fft_mag[1:])) if len(gyro_fft_mag) > 1 else 0.0
    )

    return feat


def diagnose_component(fault_type: str, feat: dict) -> str:
    """Predicted fault ke saath exact component aur sensor reading ka detail deta hai."""
    if fault_type == "Normal":
        return "All subsystems nominal"

    if fault_type.startswith("Motor_"):
        motor_id = fault_type.replace("_Fault", "")
        key = f"{motor_id.lower()}_vs_others"
        delta = feat.get(key, 0.0)
        return (
            f"{motor_id} degradation (delta vs others: {delta:+.3f}, "
            f"vib RMS: {feat['acc_vib_rms']:.2f} m/s^2, "
            f"peak FFT: {feat['acc_fft_peak_freq_hz']:.1f} Hz)"
        )

    if fault_type == "Gyro_Fault":
        axes = {
            "Gyro_X": feat["gyro_x_std"],
            "Gyro_Y": feat["gyro_y_std"],
            "Gyro_Z": feat["gyro_z_std"],
        }
        worst_axis = max(axes, key=axes.get)
        return (
            f"IMU {worst_axis} anomaly (std={axes[worst_axis]:.2f} rad/s, "
            f"gyro RMS={feat['gyro_mag_rms']:.2f} rad/s)"
        )

    if fault_type == "Battery_Fault":
        return (
            f"Power rail sag (voltage={feat['bat_voltage_mean']:.2f} V, "
            f"current={feat['bat_current_mean']:.2f} A)"
        )

    return fault_type


if __name__ == "__main__":
    df = pd.read_csv("data/normal_data.csv")
    sample_win = df.iloc[500 : 500 + WINDOW_SIZE]
    feats = extract_window_features(sample_win)
    print(f"Total Features Extracted: {len(feats)}")
    print(f"Sample FFT Peak Freq: {feats['acc_fft_peak_freq_hz']:.2f} Hz")
    print(f"Sample Vib RMS: {feats['acc_vib_rms']:.3f} m/s^2")
    print("Motor symmetry deltas:", {f"M{i}": round(feats[f"motor_{i}_vs_others"], 4) for i in range(1, 5)})