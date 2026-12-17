import argparse
import os
import threading
import time

import numpy as np
import pandas as pd
from pymavlink import mavutil

from realtime_monitor import RealTimeFaultMonitor


def _self_test_sender(csv_path: str, udp_port: int, done_event: threading.Event):
    """Local UDP loopback par real MAVLink packets bhej kar bridge ko test karta hai."""
    time.sleep(0.5)  # Listener socket bind hone ka wait

    df = pd.read_csv(csv_path)
    motor_cols = ["motor_1", "motor_2", "motor_3", "motor_4"]
    active = df[df[motor_cols].max(axis=1) > 0.05].copy().reset_index(drop=True)

    start_idx = 2000 if len(active) >= 2600 else 0
    seg = active.iloc[start_idx : start_idx + 600].copy().reset_index(drop=True)

    # Second half (rows 300..599) mein Motor_2_Fault inject karo
    rng = np.random.default_rng(99)
    half = len(seg) // 2
    t = seg["time_sec"].to_numpy(dtype=float)
    seg_len = len(seg) - half

    seg.loc[half:, "motor_2"] = np.clip(seg.loc[half:, "motor_2"] * 0.45, 0.0, 1.0)
    for m in ["motor_1", "motor_3", "motor_4"]:
        seg.loc[half:, m] = np.clip(seg.loc[half:, m] * 1.12, 0.0, 1.0)
    seg.loc[half:, "acc_x"] += (
        1.5 * np.sin(2 * np.pi * 35.0 * t[half:]) + rng.normal(0.0, 1.8, size=seg_len)
    )
    seg.loc[half:, "acc_y"] += (
        1.5 * np.cos(2 * np.pi * 35.0 * t[half:]) + rng.normal(0.0, 1.8, size=seg_len)
    )

    sender = mavutil.mavlink_connection(f"udpout:127.0.0.1:{udp_port}")
    t0 = float(seg["time_sec"].iloc[0])
    fault_t = float(seg["time_sec"].iloc[half]) - t0

    print(
        f"[SELF-TEST TX] Streaming {len(seg)} MAVLink samples to 127.0.0.1:{udp_port} "
        f"(Normal 0.0s -> {fault_t:.1f}s, Motor_2_Fault {fault_t:.1f}s -> end)..."
    )

    for idx, row in seg.iterrows():
        t_usec = int(max(0.0, float(row["time_sec"]) - t0) * 1e6)

        if idx % 10 == 0:
            v_mv = int(np.clip(float(row["bat_voltage"]) * 1000.0, 0, 65000))
            c_ca = int(np.clip(float(row["bat_current"]) * 100.0, 0, 32000))
            sender.mav.sys_status_send(0, 0, 0, 0, v_mv, c_ca, 100, 0, 0, 0, 0, 0, 0)

        pwms = [
            int(1000 + np.clip(float(row[f"motor_{i}"]), 0.0, 1.0) * 1000)
            for i in range(1, 5)
        ]
        sender.mav.servo_output_raw_send(
            t_usec & 0xFFFFFFFF, 0, pwms[0], pwms[1], pwms[2], pwms[3], 1000, 1000, 1000, 1000
        )

        sender.mav.highres_imu_send(
            t_usec,
            float(row["acc_x"]),
            float(row["acc_y"]),
            float(row["acc_z"]),
            float(row["gyro_x"]),
            float(row["gyro_y"]),
            float(row["gyro_z"]),
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 25.0, 63,
        )
        time.sleep(0.002)

    sender.close()
    print("[SELF-TEST TX] Stream finished.")
    done_event.set()


def run_mavlink_monitor(
    connection_str: str,
    baud: int,
    pwm_min: float,
    pwm_max: float,
    persistence: int,
    cooldown: int,
    self_test: bool,
    csv_path: str,
):
    monitor = RealTimeFaultMonitor(
        persistence=persistence,
        clear_cooldown=cooldown,
        log_csv="logs/mavlink_fault_events.csv",
    )

    done_event = threading.Event()
    tx_thread = None

    if self_test:
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Self-test CSV nahi mili: {csv_path}")
        udp_port = 14555
        connection_str = f"udpin:127.0.0.1:{udp_port}"
        tx_thread = threading.Thread(
            target=_self_test_sender, args=(csv_path, udp_port, done_event), daemon=True
        )
        tx_thread.start()

    print(f"[MAVLINK RX] Connecting to {connection_str} ...")
    master = mavutil.mavlink_connection(connection_str, baud=baud)

    if not self_test:
        print("[MAVLINK RX] Waiting for PX4 heartbeat (Press Ctrl+C to stop)...")
        hb = master.wait_heartbeat(timeout=20)
        if hb is None:
            print("Heartbeat nahi mila. Port/baud aur PX4 telemetry connection check karo.")
            return
        print(
            f"[MAVLINK RX] Connected! System ID={master.target_system}, "
            f"Component ID={master.target_component}"
        )

    state = {
        "time_sec": 0.0,
        "gyro_x": 0.0, "gyro_y": 0.0, "gyro_z": 0.0,
        "acc_x": 0.0, "acc_y": 0.0, "acc_z": 0.0,
        "motor_1": 0.0, "motor_2": 0.0, "motor_3": 0.0, "motor_4": 0.0,
        "bat_voltage": 23.0, "bat_current": 0.0,
    }

    pwm_span = max(1.0, pwm_max - pwm_min)
    t0_usec = None
    packets_rx = 0
    imu_rx = 0

    try:
        while True:
            msg = master.recv_match(
                type=["HIGHRES_IMU", "SERVO_OUTPUT_RAW", "SYS_STATUS", "BATTERY_STATUS"],
                blocking=True,
                timeout=1.0,
            )
            if msg is None:
                if self_test and done_event.is_set():
                    break
                continue

            packets_rx += 1
            mtype = msg.get_type()

            if mtype == "SERVO_OUTPUT_RAW":
                raw_pwms = [msg.servo1_raw, msg.servo2_raw, msg.servo3_raw, msg.servo4_raw]
                for i, pwm in enumerate(raw_pwms, start=1):
                    state[f"motor_{i}"] = float(np.clip((pwm - pwm_min) / pwm_span, 0.0, 1.0))

            elif mtype == "SYS_STATUS":
                if msg.voltage_battery != 65535 and msg.voltage_battery > 0:
                    state["bat_voltage"] = msg.voltage_battery / 1000.0
                if msg.current_battery >= 0:
                    state["bat_current"] = msg.current_battery / 100.0

            elif mtype == "BATTERY_STATUS":
                valid_cells = [v for v in msg.voltages if 0 < v < 65535]
                if valid_cells:
                    state["bat_voltage"] = sum(valid_cells) / 1000.0
                if msg.current_battery >= 0:
                    state["bat_current"] = msg.current_battery / 100.0

            elif mtype == "HIGHRES_IMU":
                if t0_usec is None:
                    t0_usec = msg.time_usec
                state["time_sec"] = (msg.time_usec - t0_usec) / 1e6
                state["gyro_x"] = float(msg.xgyro)
                state["gyro_y"] = float(msg.ygyro)
                state["gyro_z"] = float(msg.zgyro)
                state["acc_x"] = float(msg.xacc)
                state["acc_y"] = float(msg.yacc)
                state["acc_z"] = float(msg.zacc)
                imu_rx += 1
                monitor.process_sample(dict(state))

    except KeyboardInterrupt:
        print("\n[MAVLINK RX] Stopped by user.")
    finally:
        if tx_thread is not None:
            tx_thread.join(timeout=2.0)
        master.close()
        monitor.finalize()
        print(f"\n[MAVLINK RX] Total MAVLink packets: {packets_rx} | IMU frames: {imu_rx}")
        monitor.print_summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ironbird Live PX4 MAVLink Fault Monitor")
    parser.add_argument(
        "--connect",
        default="udpin:0.0.0.0:14540",
        help="MAVLink connection string (e.g., COM3, udpin:0.0.0.0:14540)",
    )
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate for COM port")
    parser.add_argument("--pwm-min", type=float, default=1000.0, help="Motor PWM minimum (us)")
    parser.add_argument("--pwm-max", type=float, default=2000.0, help="Motor PWM maximum (us)")
    parser.add_argument("--persistence", type=int, default=3, help="Consecutive windows to confirm fault")
    parser.add_argument("--cooldown", type=int, default=6, help="Consecutive normal windows to clear fault")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in local MAVLink UDP loopback test using normal_data.csv",
    )
    parser.add_argument(
        "--csv",
        default="data/normal_data.csv",
        help="CSV source for --self-test mode",
    )
    args = parser.parse_args()

    run_mavlink_monitor(
        connection_str=args.connect,
        baud=args.baud,
        pwm_min=args.pwm_min,
        pwm_max=args.pwm_max,
        persistence=args.persistence,
        cooldown=args.cooldown,
        self_test=args.self_test,
        csv_path=args.csv,
    )