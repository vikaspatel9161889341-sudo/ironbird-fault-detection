import argparse
import numpy as np
import pandas as pd


def analyze_actuator_calibration(df: pd.DataFrame) -> dict:
    """Static actuator calibration, deadband, hysteresis aur symmetry fault check."""
    cmd = df["command"].to_numpy(dtype=float)
    pos = df["position"].to_numpy(dtype=float)

    slope, intercept = np.polyfit(cmd, pos, 1)

    near_zero = np.abs(pos - intercept) <= 0.5
    deadband = float(np.max(np.abs(cmd[near_zero]))) if np.any(near_zero) else 0.0

    hysteresis_deg = 0.0
    if "direction" in df.columns:
        up = df[df["direction"] == "up"].sort_values("command")
        down = df[df["direction"] == "down"].sort_values("command")
        if len(up) >= 3 and len(down) >= 3:
            c_min = max(up["command"].min(), down["command"].min())
            c_max = min(up["command"].max(), down["command"].max())
            if c_max > c_min:
                grid = np.linspace(c_min, c_max, 50)
                pos_up = np.interp(grid, up["command"], up["position"])
                pos_down = np.interp(grid, down["command"], down["position"])
                hysteresis_deg = float(np.max(np.abs(pos_up - pos_down)))

    symmetry_err = float(abs(abs(np.max(pos)) - abs(np.min(pos))))

    faults = []
    if slope < 0:
        faults.append("DIRECTION_REVERSED (actuator command sign inverted)")
    if deadband > 0.08:
        faults.append(f"EXCESSIVE_DEADBAND ({deadband:.3f} normalized)")
    if hysteresis_deg > 2.5:
        faults.append(f"HIGH_HYSTERESIS ({hysteresis_deg:.2f} deg - check linkage play)")
    if symmetry_err > 2.0:
        faults.append(f"TRAVEL_ASYMMETRY ({symmetry_err:.2f} deg)")

    return {
        "test_name": "Actuator Calibration & Position Check",
        "slope_deg_per_cmd": round(float(slope), 2),
        "neutral_offset_deg": round(float(intercept), 2),
        "deadband_cmd": round(deadband, 3),
        "max_hysteresis_deg": round(hysteresis_deg, 2),
        "symmetry_error_deg": round(symmetry_err, 2),
        "status": "FAULT" if faults else "PASS",
        "faults": faults,
    }


def analyze_surface_dynamics(df: pd.DataFrame) -> dict:
    """Control-surface step response (delay, rise time, overshoot, settling, cross-coupling)."""
    t = df["time_sec"].to_numpy(dtype=float)
    cmd = df["command"].to_numpy(dtype=float)
    pos = df["position"].to_numpy(dtype=float)

    cmd_init, cmd_final = cmd[0], cmd[-1]
    cmd_step = cmd_final - cmd_init
    step_candidates = np.where(np.abs(cmd - cmd_init) > 0.1 * abs(cmd_step))[0]
    step_idx = int(step_candidates[0]) if len(step_candidates) > 0 else 0
    t_step = t[step_idx]

    pos_init = float(np.mean(pos[: max(1, step_idx)]))
    tail_n = max(3, int(len(pos) * 0.15))
    pos_final = float(np.mean(pos[-tail_n:]))
    delta = pos_final - pos_init
    sign = 1.0 if delta >= 0 else -1.0
    mag = max(abs(delta), 1e-6)

    norm_resp = (pos[step_idx:] - pos_init) * sign / mag
    t_rel = t[step_idx:] - t_step

    idx_05 = np.where(norm_resp >= 0.05)[0]
    idx_10 = np.where(norm_resp >= 0.10)[0]
    idx_90 = np.where(norm_resp >= 0.90)[0]

    delay_ms = float(t_rel[idx_05[0]] * 1000.0) if len(idx_05) > 0 else 0.0
    rise_ms = (
        float((t_rel[idx_90[0]] - t_rel[idx_10[0]]) * 1000.0)
        if (len(idx_10) > 0 and len(idx_90) > 0)
        else 0.0
    )
    overshoot_pct = float(max(0.0, (np.max(norm_resp) - 1.0) * 100.0))

    outside_5pct = np.where(np.abs(norm_resp - 1.0) > 0.05)[0]
    settling_ms = (
        float(t_rel[min(len(t_rel) - 1, outside_5pct[-1] + 1)] * 1000.0)
        if len(outside_5pct) > 0
        else 0.0
    )

    coupling_deg = 0.0
    if "coupled_position" in df.columns:
        c_pos = df["coupled_position"].to_numpy(dtype=float)
        coupling_deg = float(np.max(np.abs(c_pos - c_pos[0])))

    faults = []
    if delay_ms > 80.0:
        faults.append(f"HIGH_ACTUATOR_DELAY ({delay_ms:.1f} ms)")
    if rise_ms > 250.0:
        faults.append(f"SLOW_ACTUATOR_RESPONSE (rise={rise_ms:.1f} ms)")
    if overshoot_pct > 20.0:
        faults.append(f"ACTUATOR_OVERSHOOT_OSCILLATION ({overshoot_pct:.1f}%)")
    if coupling_deg > 1.5:
        faults.append(f"MECHANICAL_CROSS_COUPLING ({coupling_deg:.2f} deg on secondary surface)")

    return {
        "test_name": "Control Surface Dynamics & Coupling Check",
        "delay_ms": round(delay_ms, 1),
        "rise_time_ms": round(rise_ms, 1),
        "overshoot_pct": round(overshoot_pct, 1),
        "settling_time_ms": round(settling_ms, 1),
        "cross_coupling_deg": round(coupling_deg, 2),
        "status": "FAULT" if faults else "PASS",
        "faults": faults,
    }


def analyze_propulsion_curve(df: pd.DataFrame) -> dict:
    """Motor thrust curve, throttle mapping, power efficiency aur thermal fault check."""
    rpm = df["rpm"].to_numpy(dtype=float)
    thrust = df["thrust_n"].to_numpy(dtype=float)
    voltage = df["voltage_v"].to_numpy(dtype=float)
    current = df["current_a"].to_numpy(dtype=float)
    power = voltage * current

    rpm2 = rpm**2
    k_t = float(np.sum(rpm2 * thrust) / max(np.sum(rpm2**2), 1e-9))
    pred_thrust = k_t * rpm2
    max_thrust = float(np.max(thrust))
    max_residual_pct = float(np.max(np.abs(thrust - pred_thrust)) / max(max_thrust, 1e-6) * 100.0)

    peak_idx = int(np.argmax(thrust))
    eff_n_per_w = float(thrust[peak_idx] / max(power[peak_idx], 1e-6))
    voltage_sag = float(np.max(voltage) - np.min(voltage))
    max_temp = float(df["temp_c"].max()) if "temp_c" in df.columns else 0.0

    throttle_hyst_n = 0.0
    if "direction" in df.columns and "throttle" in df.columns:
        up = df[df["direction"] == "up"].sort_values("throttle")
        down = df[df["direction"] == "down"].sort_values("throttle")
        if len(up) >= 3 and len(down) >= 3:
            grid = np.linspace(
                max(up["throttle"].min(), down["throttle"].min()),
                min(up["throttle"].max(), down["throttle"].max()),
                30,
            )
            t_up = np.interp(grid, up["throttle"], up["thrust_n"])
            t_dn = np.interp(grid, down["throttle"], down["thrust_n"])
            throttle_hyst_n = float(np.max(np.abs(t_up - t_dn)))

    faults = []
    if max_residual_pct > 15.0:
        faults.append(f"THRUST_CURVE_ANOMALY (deviation={max_residual_pct:.1f}% from RPM^2 law)")
    if voltage_sag > 3.5:
        faults.append(f"POWER_BUS_SAG ({voltage_sag:.2f} V drop under load)")
    if max_temp > 75.0:
        faults.append(f"MOTOR_ESC_OVERTEMP ({max_temp:.1f} C exceeds 75 C limit)")
    if throttle_hyst_n > 0.15 * max(max_thrust, 1.0):
        faults.append(f"THROTTLE_HYSTERESIS ({throttle_hyst_n:.2f} N)")

    return {
        "test_name": "Motor Thrust, Throttle & Thermal Check",
        "max_thrust_n": round(max_thrust, 2),
        "max_rpm": round(float(np.max(rpm)), 0),
        "peak_power_w": round(float(np.max(power)), 1),
        "efficiency_n_per_w": round(eff_n_per_w, 4),
        "voltage_sag_v": round(voltage_sag, 2),
        "max_temp_c": round(max_temp, 1),
        "curve_deviation_pct": round(max_residual_pct, 1),
        "status": "FAULT" if faults else "PASS",
        "faults": faults,
    }


def analyze_vibration_resonance(df: pd.DataFrame) -> dict:
    """Motor vibration (RMS + FFT) aur structural frame resonance transmissibility check."""
    t = df["time_sec"].to_numpy(dtype=float)
    acc_ref = df["acc_ref"].to_numpy(dtype=float)
    dt = float(np.median(np.diff(t)))
    fs = 1.0 / max(dt, 1e-6)

    ref_ac = acc_ref - np.mean(acc_ref)
    ref_rms = float(np.sqrt(np.mean(ref_ac**2)))

    n = len(ref_ac)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    fft_ref = (2.0 / n) * np.abs(np.fft.rfft(ref_ac))
    peak_idx = int(np.argmax(fft_ref[1:])) + 1 if len(fft_ref) > 1 else 0
    peak_freq = float(freqs[peak_idx])
    peak_amp = float(fft_ref[peak_idx])

    shaft_hz = float(df["rpm"].mean() / 60.0) if "rpm" in df.columns else 0.0
    blade_pass_hz = 2.0 * shaft_hz

    remote_rms = 0.0
    transmissibility = 1.0
    if "acc_remote" in df.columns:
        acc_rem = df["acc_remote"].to_numpy(dtype=float)
        rem_ac = acc_rem - np.mean(acc_rem)
        remote_rms = float(np.sqrt(np.mean(rem_ac**2)))
        transmissibility = float(remote_rms / max(ref_rms, 1e-6))

    faults = []
    if ref_rms > 6.0:
        faults.append(f"EXCESSIVE_MOTOR_VIBRATION (RMS={ref_rms:.2f} m/s^2 - check prop balance)")
    if transmissibility > 2.0:
        faults.append(
            f"STRUCTURAL_RESONANCE_AMPLIFICATION (transmissibility={transmissibility:.2f}x at {peak_freq:.1f} Hz)"
        )

    return {
        "test_name": "Motor Vibration & Frame Resonance Check",
        "sample_rate_hz": round(fs, 1),
        "ref_rms_m_s2": round(ref_rms, 2),
        "remote_rms_m_s2": round(remote_rms, 2),
        "transmissibility": round(transmissibility, 2),
        "peak_freq_hz": round(peak_freq, 1),
        "peak_amp_m_s2": round(peak_amp, 2),
        "shaft_1p_hz": round(shaft_hz, 1),
        "blade_2p_hz": round(blade_pass_hz, 1),
        "status": "FAULT" if faults else "PASS",
        "faults": faults,
    }


def make_demo_data(test_key: str) -> pd.DataFrame:
    """Har named test ke liye verification demo DataFrame generate karta hai."""
    rng = np.random.default_rng(7)

    if test_key == "actuator-calibration":
        cmd_up = np.linspace(-1.0, 1.0, 25)
        cmd_dn = np.linspace(1.0, -1.0, 25)
        return pd.DataFrame({
            "command": np.concatenate([cmd_up, cmd_dn]),
            "position": np.concatenate([25.0 * cmd_up - 2.1, 25.0 * cmd_dn + 2.1]),
            "direction": ["up"] * 25 + ["down"] * 25,
        })

    if test_key == "surface-dynamics":
        t = np.linspace(0.0, 1.0, 201)
        cmd = np.where(t >= 0.2, 1.0, 0.0)
        pos = np.where(t >= 0.22, 20.0 * (1.0 - np.exp(-(t - 0.22) / 0.045)), 0.0)
        return pd.DataFrame({
            "time_sec": t,
            "command": cmd,
            "position": pos,
            "coupled_position": rng.normal(0.0, 0.15, size=len(t)),
        })

    if test_key == "motor-propulsion":
        thr = np.linspace(0.1, 1.0, 10)
        rpm = 1500.0 + 7500.0 * thr
        thrust = 2.2e-7 * (rpm**2)
        return pd.DataFrame({
            "throttle": thr,
            "rpm": rpm,
            "thrust_n": thrust,
            "voltage_v": 24.0 - 1.5 * thr,
            "current_a": 2.0 + 28.0 * (thr**2),
            "temp_c": 32.0 + 50.0 * (thr**2),
        })

    if test_key == "motor-vibration":
        t_vib = np.arange(0.0, 2.0, 1.0 / 500.0)
        rpm_val = 3600.0
        acc_ref = 3.2 * np.sin(2 * np.pi * 120.0 * t_vib) + rng.normal(0.0, 0.4, size=len(t_vib))
        acc_rem = 9.0 * np.sin(2 * np.pi * 120.0 * t_vib) + rng.normal(0.0, 0.6, size=len(t_vib))
        return pd.DataFrame({
            "time_sec": t_vib,
            "acc_ref": acc_ref,
            "acc_remote": acc_rem,
            "rpm": np.full(len(t_vib), rpm_val),
        })

    raise ValueError(f"Unknown test key: {test_key}")


def print_report(res: dict):
    print(f"\n--- {res['test_name']} ---")
    for k, v in res.items():
        if k in ("test_name", "faults"):
            continue
        print(f"  {k:22s}: {v}")
    if res["faults"]:
        for f in res["faults"]:
            print(f"  [!] ALERT             : {f}")


TESTS = {
    "actuator-calibration": analyze_actuator_calibration,
    "surface-dynamics": analyze_surface_dynamics,
    "motor-propulsion": analyze_propulsion_curve,
    "motor-vibration": analyze_vibration_resonance,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ironbird Actuators & Propulsion Diagnostics")
    parser.add_argument("--test", choices=list(TESTS.keys()), help="Named diagnostic test to run")
    parser.add_argument("--csv", help="Path to lab DAQ CSV file")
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