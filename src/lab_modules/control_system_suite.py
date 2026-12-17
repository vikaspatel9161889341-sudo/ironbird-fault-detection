import argparse
import numpy as np
import pandas as pd


def analyze_imu_and_attitude(df: pd.DataFrame) -> dict:
    """IMU bias, thermal sensitivity aur reference vs estimator attitude tracking check."""
    faults = []
    res = {"test_name": "IMU Bias & Attitude Estimation Check"}

    if "gyro_z" in df.columns:
        gz = df["gyro_z"].to_numpy(dtype=float)
        gyro_bias = float(np.mean(gz))
        gyro_std = float(np.std(gz))
        res["gyro_bias_deg_s"] = round(gyro_bias, 3)
        res["gyro_noise_std"] = round(gyro_std, 3)
        if abs(gyro_bias) > 1.0:
            faults.append(f"HIGH_GYRO_BIAS ({gyro_bias:+.2f} deg/s - recalibrate IMU)")

    if "temp_c" in df.columns and "gyro_z" in df.columns:
        temp = df["temp_c"].to_numpy(dtype=float)
        if np.ptp(temp) > 1.0:
            drift_slope = float(np.polyfit(temp, df["gyro_z"].to_numpy(dtype=float), 1)[0])
            res["thermal_drift_deg_s_per_c"] = round(drift_slope, 4)
            if abs(drift_slope) > 0.08:
                faults.append(f"THERMAL_GYRO_DRIFT ({drift_slope:+.3f} deg/s per C)")

    if "ref_angle_deg" in df.columns and "est_angle_deg" in df.columns:
        ref = df["ref_angle_deg"].to_numpy(dtype=float)
        est = df["est_angle_deg"].to_numpy(dtype=float)
        err = est - ref
        rmse = float(np.sqrt(np.mean(err**2)))
        max_err = float(np.max(np.abs(err)))
        drift_end = float(abs(err[-1] - err[0]))
        res["attitude_rmse_deg"] = round(rmse, 2)
        res["attitude_max_err_deg"] = round(max_err, 2)
        res["attitude_drift_deg"] = round(drift_end, 2)
        if rmse > 2.5:
            faults.append(f"ESTIMATOR_TRACKING_ERROR (RMSE={rmse:.2f} deg)")
        if drift_end > 3.0:
            faults.append(f"ESTIMATOR_DRIFT ({drift_end:.2f} deg over run)")

    res["status"] = "FAULT" if faults else "PASS"
    res["faults"] = faults
    return res


def analyze_control_law_pid(df: pd.DataFrame) -> dict:
    """Closed-loop step response metrics aur PID gain sensitivity check."""
    groups = df.groupby("gain_id") if "gain_id" in df.columns else [("baseline", df)]
    summary_rows = []
    faults = []

    for gain_id, g in groups:
        t = g["time_sec"].to_numpy(dtype=float)
        cmd = g["command"].to_numpy(dtype=float)
        resp = g["response"].to_numpy(dtype=float)

        step_idx_arr = np.where(np.abs(cmd - cmd[0]) > 0.1 * max(abs(cmd[-1] - cmd[0]), 1e-6))[0]
        step_idx = int(step_idx_arr[0]) if len(step_idx_arr) > 0 else 0
        t_step = t[step_idx]
        target = float(cmd[-1])
        init_val = float(np.mean(resp[: max(1, step_idx)]))
        step_mag = max(abs(target - init_val), 1e-6)
        sign = 1.0 if (target - init_val) >= 0 else -1.0

        norm = (resp[step_idx:] - init_val) * sign / step_mag
        t_rel = t[step_idx:] - t_step

        idx_10 = np.where(norm >= 0.10)[0]
        idx_90 = np.where(norm >= 0.90)[0]
        rise_s = (
            float(t_rel[idx_90[0]] - t_rel[idx_10[0]])
            if (len(idx_10) > 0 and len(idx_90) > 0)
            else 0.0
        )
        overshoot_pct = float(max(0.0, (np.max(norm) - 1.0) * 100.0))

        tail_n = max(3, int(len(resp) * 0.15))
        ss_error = float(abs(target - np.mean(resp[-tail_n:])))
        outside = np.where(np.abs(norm - 1.0) > 0.05)[0]
        settling_s = (
            float(t_rel[min(len(t_rel) - 1, outside[-1] + 1)])
            if len(outside) > 0
            else 0.0
        )

        summary_rows.append(
            f"{gain_id}: rise={rise_s:.2f}s, overshoot={overshoot_pct:.1f}%, "
            f"settle={settling_s:.2f}s, ss_err={ss_error:.2f}"
        )

        if overshoot_pct > 25.0:
            faults.append(f"EXCESSIVE_OVERSHOOT in {gain_id} ({overshoot_pct:.1f}% - reduce Kp or add Kd)")
        if ss_error > 0.10 * step_mag:
            faults.append(f"HIGH_STEADY_STATE_ERROR in {gain_id} ({ss_error:.2f} - check Ki)")

    return {
        "test_name": "Control Law & PID Gain Check",
        "runs_analyzed": len(summary_rows),
        "metrics_summary": " | ".join(summary_rows),
        "status": "FAULT" if faults else "PASS",
        "faults": faults,
    }


def analyze_mode_and_hil(df: pd.DataFrame) -> dict:
    """Flight-mode transition spike detection + HIL hardware-vs-simulation validation."""
    faults = []
    res = {"test_name": "Flight Mode Transition & HIL Validation"}

    t = df["time_sec"].to_numpy(dtype=float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01

    if "mode" in df.columns and "actuator_cmd" in df.columns:
        modes = df["mode"].astype(str).to_numpy()
        act = df["actuator_cmd"].to_numpy(dtype=float)
        switches = np.where(modes[1:] != modes[:-1])[0] + 1
        max_spike = 0.0
        for s_idx in switches:
            lo = max(0, s_idx - 2)
            hi = min(len(act), s_idx + 4)
            window = act[lo:hi]
            spike = float(np.max(np.abs(np.diff(window)))) if len(window) > 1 else 0.0
            max_spike = max(max_spike, spike)
        res["mode_switches"] = int(len(switches))
        res["max_transition_spike"] = round(max_spike, 3)
        if max_spike > 0.25:
            faults.append(f"MODE_TRANSITION_SPIKE ({max_spike:.3f} sudden actuator jump)")

    if "sim_ref" in df.columns and "hw_output" in df.columns:
        sim = df["sim_ref"].to_numpy(dtype=float)
        hw = df["hw_output"].to_numpy(dtype=float)
        diff = hw - sim
        rms_err = float(np.sqrt(np.mean(diff**2)))
        peak_err = float(np.max(np.abs(diff)))

        sim_z = sim - np.mean(sim)
        hw_z = hw - np.mean(hw)
        corr = np.correlate(hw_z, sim_z, mode="full")
        lag_samples = int(np.argmax(corr) - (len(sim) - 1))
        delay_ms = float(max(0, lag_samples) * dt * 1000.0)

        res["hil_rms_error"] = round(rms_err, 3)
        res["hil_peak_error"] = round(peak_err, 3)
        res["hil_interface_delay_ms"] = round(delay_ms, 1)

        if rms_err > 1.5:
            faults.append(f"HIL_MODEL_MISMATCH (RMS error={rms_err:.2f})")
        if delay_ms > 50.0:
            faults.append(f"HIL_INTERFACE_LATENCY ({delay_ms:.1f} ms)")

    res["status"] = "FAULT" if faults else "PASS"
    res["faults"] = faults
    return res


def analyze_wing_and_repeatability(df: pd.DataFrame) -> dict:
    """High/Mid/Low wing configuration comparison + N-repeat uncertainty & outlier check."""
    faults = []
    res = {"test_name": "Wing Configuration & Repeatability Check"}

    if "config_id" in df.columns and "frame_rms" in df.columns:
        cfg_means = df.groupby("config_id")["frame_rms"].mean().round(3).to_dict()
        res["wing_cfg_rms_map"] = cfg_means
        if "CFG-M" in cfg_means:
            base = cfg_means["CFG-M"]
            for cfg, val in cfg_means.items():
                if cfg != "CFG-M" and val > 1.6 * max(base, 1e-6):
                    faults.append(
                        f"WING_CONFIG_VIBRATION_SHIFT ({cfg}={val:.2f} vs baseline CFG-M={base:.2f})"
                    )

    if "metric_value" in df.columns:
        vals = df["metric_value"].to_numpy(dtype=float)
        mean_v = float(np.mean(vals))
        sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rng_v = float(np.ptp(vals))
        cv_pct = float(sd_v / max(abs(mean_v), 1e-6) * 100.0)

        outliers = []
        if sd_v > 1e-9:
            z_scores = np.abs(vals - mean_v) / sd_v
            outliers = [int(i + 1) for i in np.where(z_scores > 2.5)[0]]

        res["repeat_count_n"] = int(len(vals))
        res["mean_sd"] = f"{mean_v:.3f} +/- {sd_v:.3f}"
        res["range"] = round(rng_v, 3)
        res["cv_pct"] = round(cv_pct, 2)
        res["flagged_outlier_runs"] = outliers

        if cv_pct > 8.0:
            faults.append(f"POOR_REPEATABILITY (CV={cv_pct:.1f}% - inspect loose mounts/DAQ)")

    res["status"] = "FAULT" if faults else "PASS"
    res["faults"] = faults
    return res


def analyze_degraded_and_integrated(df: pd.DataFrame) -> dict:
    """Degraded-actuator fault recovery + integrated end-to-end Ironbird rig audit."""
    faults = []
    res = {"test_name": "Degraded Fault Recovery & Integrated Rig Audit"}

    t = df["time_sec"].to_numpy(dtype=float)

    if {"fault_injected", "fault_detected", "recovered"}.issubset(df.columns):
        inj = np.where(df["fault_injected"].to_numpy(dtype=int) == 1)[0]
        det = np.where(df["fault_detected"].to_numpy(dtype=int) == 1)[0]
        rec = np.where(df["recovered"].to_numpy(dtype=int) == 1)[0]

        det_time = float(t[det[0]] - t[inj[0]]) if (len(inj) > 0 and len(det) > 0) else -1.0
        rec_time = float(t[rec[0]] - t[det[0]]) if (len(det) > 0 and len(rec) > 0) else -1.0
        res["detection_time_s"] = round(det_time, 2)
        res["recovery_time_s"] = round(rec_time, 2)

        if det_time < 0:
            faults.append("FAULT_NOT_DETECTED during degraded-mode test")
        elif det_time > 1.5:
            faults.append(f"SLOW_FAULT_DETECTION ({det_time:.2f} s)")

    if {"voltage_v", "current_a"}.issubset(df.columns):
        power = df["voltage_v"].to_numpy(dtype=float) * df["current_a"].to_numpy(dtype=float)
        min_v = float(df["voltage_v"].min())
        peak_w = float(np.max(power))
        res["min_voltage_v"] = round(min_v, 2)
        res["peak_power_w"] = round(peak_w, 1)
        if min_v < 20.5:
            faults.append(f"INTEGRATED_LOW_VOLTAGE ({min_v:.2f} V)")

    if "acc_rms" in df.columns:
        max_vib = float(df["acc_rms"].max())
        res["peak_vib_rms_m_s2"] = round(max_vib, 2)
        if max_vib > 6.0:
            faults.append(f"INTEGRATED_HIGH_VIBRATION ({max_vib:.2f} m/s^2)")

    if "tracking_err_deg" in df.columns:
        rms_trk = float(np.sqrt(np.mean(df["tracking_err_deg"].to_numpy(dtype=float) ** 2)))
        res["tracking_rmse_deg"] = round(rms_trk, 2)
        if rms_trk > 3.0:
            faults.append(f"INTEGRATED_TRACKING_DEVIATION (RMSE={rms_trk:.2f} deg)")

    res["status"] = "FAULT" if faults else "PASS"
    res["faults"] = faults
    return res


def make_demo_data(test_key: str) -> pd.DataFrame:
    """Har named test ke liye verification demo DataFrame generate karta hai."""
    rng = np.random.default_rng(21)

    if test_key == "imu-attitude":
        n = 200
        t = np.linspace(0.0, 10.0, n)
        ref_ang = 15.0 * np.sin(2 * np.pi * 0.2 * t)
        return pd.DataFrame({
            "gyro_z": rng.normal(0.12, 0.08, size=n),
            "temp_c": np.linspace(25.0, 31.0, n),
            "ref_angle_deg": ref_ang,
            "est_angle_deg": ref_ang + rng.normal(0.0, 0.4, size=n),
        })

    if test_key == "pid-control":
        t_pid = np.linspace(0.0, 2.0, 201)
        cmd = np.where(t_pid >= 0.2, 10.0, 0.0)
        tau = np.maximum(0.0, t_pid - 0.2)
        resp_base = np.where(t_pid >= 0.2, 10.0 * (1.0 - np.exp(-tau / 0.15) * np.cos(4.0 * tau)), 0.0)
        resp_high_kp = np.where(t_pid >= 0.2, 10.0 * (1.0 - np.exp(-tau / 0.25) * np.cos(14.0 * tau)), 0.0)
        return pd.concat([
            pd.DataFrame({"gain_id": "Kp_baseline", "time_sec": t_pid, "command": cmd, "response": resp_base}),
            pd.DataFrame({"gain_id": "Kp_high", "time_sec": t_pid, "command": cmd, "response": resp_high_kp}),
        ], ignore_index=True)

    if test_key == "mode-hil":
        t_m = np.linspace(0.0, 4.0, 401)
        modes = np.where(t_m < 2.0, "MANUAL", "STABILIZED")
        act = np.full(len(t_m), 0.30)
        act[200] = 0.72
        sim = 10.0 * np.sin(2 * np.pi * 0.5 * t_m)
        hw = np.roll(sim, 2) + rng.normal(0.0, 0.2, size=len(t_m))
        hw[:2] = sim[:2]
        return pd.DataFrame({
            "time_sec": t_m,
            "mode": modes,
            "actuator_cmd": act,
            "sim_ref": sim,
            "hw_output": hw,
        })

    if test_key == "wing-repeatability":
        return pd.DataFrame({
            "config_id": ["CFG-L", "CFG-L", "CFG-M", "CFG-M", "CFG-H", "CFG-H"],
            "frame_rms": [1.85, 1.92, 1.70, 1.74, 2.05, 2.10],
            "metric_value": [14.8, 15.1, 14.9, 15.0, 15.2, 14.9],
        })

    if test_key == "integrated-rig":
        t_int = np.linspace(0.0, 10.0, 101)
        return pd.DataFrame({
            "time_sec": t_int,
            "fault_injected": (t_int >= 4.0).astype(int),
            "fault_detected": (t_int >= 4.4).astype(int),
            "recovered": (t_int >= 5.2).astype(int),
            "voltage_v": np.full(len(t_int), 23.2),
            "current_a": np.full(len(t_int), 14.5),
            "acc_rms": rng.uniform(1.8, 2.6, size=len(t_int)),
            "tracking_err_deg": rng.normal(0.0, 0.9, size=len(t_int)),
        })

    raise ValueError(f"Unknown test key: {test_key}")


def print_report(res: dict):
    print(f"\n--- {res['test_name']} ---")
    for k, v in res.items():
        if k in ("test_name", "faults"):
            continue
        print(f"  {k:26s}: {v}")
    if res["faults"]:
        for f in res["faults"]:
            print(f"  [!] ALERT                 : {f}")


TESTS = {
    "imu-attitude": analyze_imu_and_attitude,
    "pid-control": analyze_control_law_pid,
    "mode-hil": analyze_mode_and_hil,
    "wing-repeatability": analyze_wing_and_repeatability,
    "integrated-rig": analyze_degraded_and_integrated,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ironbird Control, Sensor & Rig Diagnostics")
    parser.add_argument("--test", choices=list(TESTS.keys()), help="Named diagnostic test to run")
    parser.add_argument("--csv", help="Path to lab CSV file")
    parser.add_argument("--self-test", action="store_true", help="Run built-in verification tests")
    args = parser.parse_args()

    if args.self_test:
        keys = [args.test] if args.test else list(TESTS.keys())
        for key in keys:
            print_report(TESTS[key](make_demo_data(key)))
    elif args.test and args.csv:
        print_report(TESTS[args.test](pd.read_csv(args.csv)))
    else:
        parser.print_help()