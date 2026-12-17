import argparse
import os
import joblib
import numpy as np
import pandas as pd
from pyulog import ULog
from feature_utils import STEP_SIZE, WINDOW_SIZE, diagnose_component, extract_window_features


def load_flight_data(file_path: str) -> pd.DataFrame:
    """Raw PX4 .ulg file ya aligned .csv file ko standard DataFrame mein load karta hai."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File nahi mili: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(file_path)

    if ext != ".ulg":
        raise ValueError("Sirf .ulg ya .csv files supported hain.")

    print(f"Loading raw PX4 log: {file_path} (10-15 seconds lag sakte hain)...")
    ulog = ULog(file_path)

    def get_df(topic_name, cols_map):
        data = ulog.get_dataset(topic_name).data
        df = pd.DataFrame({new_name: data[old_name] for old_name, new_name in cols_map.items()})
        df["timestamp"] = df["timestamp"].astype("int64")
        return df.sort_values("timestamp").reset_index(drop=True)

    imu = get_df("sensor_combined", {
        "timestamp": "timestamp",
        "gyro_rad[0]": "gyro_x",
        "gyro_rad[1]": "gyro_y",
        "gyro_rad[2]": "gyro_z",
        "accelerometer_m_s2[0]": "acc_x",
        "accelerometer_m_s2[1]": "acc_y",
        "accelerometer_m_s2[2]": "acc_z",
    })
    motors = get_df("actuator_motors", {
        "timestamp": "timestamp",
        "control[0]": "motor_1",
        "control[1]": "motor_2",
        "control[2]": "motor_3",
        "control[3]": "motor_4",
    }).fillna(0.0)
    battery = get_df("battery_status", {
        "timestamp": "timestamp",
        "voltage_v": "bat_voltage",
        "current_a": "bat_current",
    })
    attitude = get_df("vehicle_attitude", {
        "timestamp": "timestamp",
        "q[0]": "q0",
        "q[1]": "q1",
        "q[2]": "q2",
        "q[3]": "q3",
    })

    merged = pd.merge_asof(imu, motors, on="timestamp", direction="nearest")
    merged = pd.merge_asof(merged, battery, on="timestamp", direction="nearest")
    merged = pd.merge_asof(merged, attitude, on="timestamp", direction="nearest")
    merged["time_sec"] = (merged["timestamp"] - merged["timestamp"].iloc[0]) / 1e6
    return merged.ffill().bfill()


def inject_demo_scenario(df: pd.DataFrame) -> pd.DataFrame:
    """Testing ke liye flight timeline par 1 transient glitch aur 3 real faults inject karta hai."""
    demo = df.copy().reset_index(drop=True)
    rng = np.random.default_rng(123)
    n = len(demo)
    t = demo["time_sec"].to_numpy(dtype=float)

    # 1. Segment 1 (0-25%): Normal flight + 1 single-window momentary gyro glitch (filter test)
    glitch_start = int(n * 0.10)
    glitch_end = min(glitch_start + WINDOW_SIZE, int(n * 0.20))
    demo.loc[glitch_start:glitch_end, "gyro_x"] += rng.normal(1.2, 0.9, size=(glitch_end - glitch_start + 1))

    # 2. Segment 2 (25-50%): Motor_3_Fault
    s2, e2 = int(n * 0.25), int(n * 0.50)
    seg_len = e2 - s2
    demo.loc[s2 : e2 - 1, "motor_3"] = np.clip(demo.loc[s2 : e2 - 1, "motor_3"] * 0.45, 0.0, 1.0)
    for m in ["motor_1", "motor_2", "motor_4"]:
        demo.loc[s2 : e2 - 1, m] = np.clip(demo.loc[s2 : e2 - 1, m] * 1.12, 0.0, 1.0)
    demo.loc[s2 : e2 - 1, "acc_x"] += 1.5 * np.sin(2 * np.pi * 35.0 * t[s2:e2]) + rng.normal(0.0, 1.8, size=seg_len)
    demo.loc[s2 : e2 - 1, "acc_y"] += 1.5 * np.cos(2 * np.pi * 35.0 * t[s2:e2]) + rng.normal(0.0, 1.8, size=seg_len)

    # 3. Segment 3 (50-75%): Gyro_Fault
    s3, e3 = int(n * 0.50), int(n * 0.75)
    seg_len = e3 - s3
    demo.loc[s3 : e3 - 1, "gyro_x"] += rng.normal(0.5, 0.8, size=seg_len)
    demo.loc[s3 : e3 - 1, "gyro_y"] += rng.normal(-0.4, 0.8, size=seg_len)
    demo.loc[s3 : e3 - 1, "gyro_z"] += rng.normal(0.3, 0.6, size=seg_len)

    # 4. Segment 4 (75-100%): Battery_Fault
    s4, e4 = int(n * 0.75), n
    seg_len = e4 - s4
    demo.loc[s4 : e4 - 1, "bat_voltage"] = np.clip(
        demo.loc[s4 : e4 - 1, "bat_voltage"] - rng.uniform(3.0, 4.2, size=seg_len), 0.0, None
    )
    demo.loc[s4 : e4 - 1, "bat_current"] = (
        demo.loc[s4 : e4 - 1, "bat_current"] * 1.35 + rng.normal(0.0, 1.5, size=seg_len)
    )

    print("\n[DEMO MODE] Injected timeline on active flight:")
    print(f"  - {demo['time_sec'].iloc[glitch_start]:.1f}s: 1-window transient gyro glitch (should be IGNORED)")
    print(f"  - {demo['time_sec'].iloc[s2]:.1f}s to {demo['time_sec'].iloc[e2-1]:.1f}s: Motor_3_Fault")
    print(f"  - {demo['time_sec'].iloc[s3]:.1f}s to {demo['time_sec'].iloc[e3-1]:.1f}s: Gyro_Fault")
    print(f"  - {demo['time_sec'].iloc[s4]:.1f}s to {demo['time_sec'].iloc[e4-1]:.1f}s: Battery_Fault")
    return demo


def analyze_flight(file_path: str, model_path: str, persistence: int, min_conf: float, demo_faults: bool):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model nahi mila: {model_path}. Pehle 'python src\\train_model.py' run karo."
        )

    bundle = joblib.load(model_path)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    label_map = bundle["label_map"]
    win_size = bundle.get("window_size", WINDOW_SIZE)

    raw_df = load_flight_data(file_path)
    motor_cols = ["motor_1", "motor_2", "motor_3", "motor_4"]
    active_df = raw_df[raw_df[motor_cols].max(axis=1) > 0.05].copy().reset_index(drop=True)
    skipped_rows = len(raw_df) - len(active_df)

    if len(active_df) < win_size:
        print("Flight log mein sufficient active-motor rows nahi mile.")
        return

    if demo_faults:
        active_df = inject_demo_scenario(active_df)

    # 1. Sabhi sliding windows ke features extract karo
    windows_meta = []
    feature_rows = []
    for start in range(0, len(active_df) - win_size + 1, STEP_SIZE):
        win = active_df.iloc[start : start + win_size]
        feat = extract_window_features(win)
        feature_rows.append(feat)
        windows_meta.append({
            "time_start": float(win["time_sec"].iloc[0]),
            "time_end": float(win["time_sec"].iloc[-1]),
            "feat": feat,
        })

    # 2. Batch prediction + confidence nikalo
    X = pd.DataFrame(feature_rows)[feature_cols]
    probs = model.predict_proba(X)
    classes = model.classes_

    raw_fault_windows = 0
    window_results = []
    for i, meta in enumerate(windows_meta):
        best_idx = int(np.argmax(probs[i]))
        pred_label = int(classes[best_idx])
        pred_name = label_map[pred_label]
        conf = float(probs[i][best_idx])

        if pred_name != "Normal":
            raw_fault_windows += 1

        # Low-confidence suppression
        candidate = pred_name if (pred_name != "Normal" and conf >= min_conf) else "Normal"
        window_results.append({
            "time_start": meta["time_start"],
            "time_end": meta["time_end"],
            "raw_pred": pred_name,
            "candidate": candidate,
            "conf": conf,
            "feat": meta["feat"],
        })

    # 3. Persistence Filter: lagataar >= persistence windows same fault hone par hi confirm karo
    confirmed_events = []
    suppressed_glitches = 0

    i = 0
    while i < len(window_results):
        curr = window_results[i]["candidate"]
        j = i
        while j < len(window_results) and window_results[j]["candidate"] == curr:
            j += 1

        run = window_results[i:j]
        if curr != "Normal":
            if len(run) >= persistence:
                mid_feat = run[len(run) // 2]["feat"]
                confirmed_events.append({
                    "fault_type": curr,
                    "start_sec": run[0]["time_start"],
                    "end_sec": run[-1]["time_end"],
                    "duration_sec": run[-1]["time_end"] - run[0]["time_start"],
                    "windows": len(run),
                    "avg_conf": float(np.mean([r["conf"] for r in run])),
                    "diagnosis": diagnose_component(curr, mid_feat),
                })
            else:
                suppressed_glitches += len(run)
        i = j

    # 4. Final Diagnostic Report print karo
    print("\n================ IRONBIRD FAULT DIAGNOSTIC REPORT ================")
    print(f"Input File                 : {file_path}")
    print(f"Ground-Idle Rows Skipped   : {skipped_rows}")
    print(f"Active Windows Analyzed    : {len(window_results)}")
    print(f"Filter Settings            : persistence >= {persistence} windows, min_conf >= {min_conf:.2f}")
    print(f"Raw Non-Normal Windows     : {raw_fault_windows}")
    print(f"Transient Glitches Blocked : {suppressed_glitches}")
    print(f"Confirmed Fault Events     : {len(confirmed_events)}")
    print("------------------------------------------------------------------")

    if not confirmed_events:
        print("STATUS: HEALTHY - No persistent hardware faults detected.")
    else:
        print("STATUS: FAULT(S) DETECTED\n")
        for idx, ev in enumerate(confirmed_events, start=1):
            print(
                f"Event #{idx}: {ev['fault_type']} | "
                f"{ev['start_sec']:.1f}s -> {ev['end_sec']:.1f}s "
                f"({ev['duration_sec']:.1f}s, {ev['windows']} windows, conf={ev['avg_conf']*100:.1f}%)"
            )
            print(f"   Pinpoint -> {ev['diagnosis']}")
    print("==================================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ironbird Flight Log Fault Detector")
    parser.add_argument("input_file", help="Path to PX4 .ulg log or aligned .csv file")
    parser.add_argument("--model", default="models/fault_detector_rf.joblib", help="Path to trained model")
    parser.add_argument("--persistence", type=int, default=3, help="Consecutive windows required to confirm fault")
    parser.add_argument("--min-conf", type=float, default=0.65, help="Minimum confidence threshold (0-1)")
    parser.add_argument("--demo-faults", action="store_true", help="Inject demo mixed faults to verify pinpointing")
    args = parser.parse_args()

    analyze_flight(
        file_path=args.input_file,
        model_path=args.model,
        persistence=args.persistence,
        min_conf=args.min_conf,
        demo_faults=args.demo_faults,
    )