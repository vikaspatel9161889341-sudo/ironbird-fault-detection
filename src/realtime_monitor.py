import argparse
import csv
import os
import time
from collections import deque
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from feature_utils import WINDOW_SIZE, diagnose_component, extract_window_features
from predict_log import inject_demo_scenario


class RealTimeFaultMonitor:
    """Ring-buffer, persistence aur clear-cooldown ke saath real-time fault detector."""

    def __init__(
        self,
        model_path: str = "models/fault_detector_rf.joblib",
        persistence: int = 3,
        clear_cooldown: int = 3,
        min_conf: float = 0.65,
        step_size: int = 25,
        log_csv: str = "logs/fault_events.csv",
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model nahi mila: {model_path}. Pehle 'python src\\train_model.py' run karo."
            )

        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        # Single-window real-time inference par parallel thread overhead hatane ke liye n_jobs=1
        self.model.n_jobs = 1
        self.feature_cols = bundle["feature_cols"]
        self.label_map = bundle["label_map"]
        self.window_size = int(bundle.get("window_size", WINDOW_SIZE))

        self.persistence = persistence
        self.clear_cooldown = clear_cooldown
        self.min_conf = min_conf
        self.step_size = step_size
        self.log_csv = log_csv

        self.buffer = deque(maxlen=self.window_size)
        self.samples_since_eval = 0
        self.windows_evaluated = 0
        self.latencies_ms = []

        # State machine variables
        self.active_fault = None
        self.pending_fault = None
        self.pending_count = 0
        self.pending_start_sec = 0.0
        self.normal_streak = 0
        self.completed_events = []

        self._init_log_file()

    def _init_log_file(self):
        log_dir = os.path.dirname(self.log_csv)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with open(self.log_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "wall_time",
                "fault_type",
                "start_sec",
                "end_sec",
                "duration_sec",
                "windows",
                "avg_conf_pct",
                "diagnosis",
            ])

    def _save_event(self, event: dict):
        duration = max(0.0, event["last_sec"] - event["start_sec"])
        avg_conf = float(np.mean(event["confs"])) * 100.0
        row = [
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            event["fault_type"],
            round(event["start_sec"], 2),
            round(event["last_sec"], 2),
            round(duration, 2),
            event["windows"],
            round(avg_conf, 1),
            event["diagnosis"],
        ]
        with open(self.log_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
        self.completed_events.append({
            **event,
            "duration_sec": duration,
            "avg_conf_pct": avg_conf,
        })

    def _open_fault(self, fault_type: str, start_sec: float, end_sec: float, conf: float, feat: dict):
        diagnosis = diagnose_component(fault_type, feat)
        self.active_fault = {
            "fault_type": fault_type,
            "start_sec": start_sec,
            "last_sec": end_sec,
            "windows": self.pending_count,
            "confs": [conf],
            "diagnosis": diagnosis,
        }
        print(
            f"[ALERT   t={end_sec:6.1f}s] {fault_type} CONFIRMED (conf={conf*100:.1f}%) | {diagnosis}"
        )

    def _close_active_fault(self, end_sec: float):
        if not self.active_fault:
            return
        ev = self.active_fault
        duration = max(0.0, ev["last_sec"] - ev["start_sec"])
        print(
            f"[CLEARED t={end_sec:6.1f}s] {ev['fault_type']} ended "
            f"(active {ev['start_sec']:.1f}s -> {ev['last_sec']:.1f}s, duration={duration:.1f}s)"
        )
        self._save_event(ev)
        self.active_fault = None
        self.normal_streak = 0

    def process_sample(self, sample: dict):
        """Ek single live sensor packet ko process karta hai."""
        # Disarmed / ground-idle rows skip karo taaki bench par idle drone false alert na de
        max_motor = max(
            float(sample["motor_1"]),
            float(sample["motor_2"]),
            float(sample["motor_3"]),
            float(sample["motor_4"]),
        )
        if max_motor <= 0.05:
            return None

        self.buffer.append(sample)
        self.samples_since_eval += 1

        if len(self.buffer) < self.window_size or self.samples_since_eval < self.step_size:
            return None

        self.samples_since_eval = 0
        return self._evaluate_window()

    def _evaluate_window(self):
        t0 = time.perf_counter()

        win_df = pd.DataFrame(list(self.buffer))
        feat = extract_window_features(win_df)
        X = pd.DataFrame([feat], columns=self.feature_cols)

        probs = self.model.predict_proba(X)[0]
        best_idx = int(np.argmax(probs))
        pred_label = int(self.model.classes_[best_idx])
        pred_name = self.label_map[pred_label]
        conf = float(probs[best_idx])

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.latencies_ms.append(latency_ms)
        self.windows_evaluated += 1

        t_start = float(win_df["time_sec"].iloc[0])
        t_end = float(win_df["time_sec"].iloc[-1])
        candidate = pred_name if (pred_name != "Normal" and conf >= self.min_conf) else "Normal"

        # State machine: persistence (trigger) + clear_cooldown (anti-split)
        if self.active_fault is None:
            if candidate == "Normal":
                self.pending_fault = None
                self.pending_count = 0
            else:
                if candidate == self.pending_fault:
                    self.pending_count += 1
                else:
                    self.pending_fault = candidate
                    self.pending_count = 1
                    self.pending_start_sec = t_start

                if self.pending_count >= self.persistence:
                    self._open_fault(candidate, self.pending_start_sec, t_end, conf, feat)
                    self.pending_fault = None
                    self.pending_count = 0
                    self.normal_streak = 0
        else:
            if candidate == self.active_fault["fault_type"]:
                self.active_fault["last_sec"] = t_end
                self.active_fault["windows"] += 1
                self.active_fault["confs"].append(conf)
                self.normal_streak = 0
                self.pending_fault = None
                self.pending_count = 0
            elif candidate == "Normal":
                self.normal_streak += 1
                self.pending_fault = None
                self.pending_count = 0
                if self.normal_streak >= self.clear_cooldown:
                    self._close_active_fault(t_end)
            else:
                # Koi naya alag fault start hua hai — confirm hone par switch karo
                if candidate == self.pending_fault:
                    self.pending_count += 1
                else:
                    self.pending_fault = candidate
                    self.pending_count = 1
                    self.pending_start_sec = t_start

                if self.pending_count >= self.persistence:
                    self._close_active_fault(t_start)
                    self._open_fault(candidate, self.pending_start_sec, t_end, conf, feat)
                    self.pending_fault = None
                    self.pending_count = 0
                    self.normal_streak = 0

        return {
            "time_sec": t_end,
            "pred": pred_name,
            "conf": conf,
            "latency_ms": latency_ms,
        }

    def finalize(self):
        if self.active_fault is not None:
            self._close_active_fault(self.active_fault["last_sec"])

    def print_summary(self):
        avg_ms = float(np.mean(self.latencies_ms)) if self.latencies_ms else 0.0
        p95_ms = float(np.percentile(self.latencies_ms, 95)) if self.latencies_ms else 0.0
        print("\n================ REAL-TIME MONITOR SUMMARY ================")
        print(f"Windows Evaluated  : {self.windows_evaluated}")
        print(f"Inference Latency  : avg={avg_ms:.2f} ms | p95={p95_ms:.2f} ms")
        print(f"Confirmed Events   : {len(self.completed_events)}")
        print(f"Alert Log Saved To : {self.log_csv}")
        print("===========================================================")


def run_replay(csv_path: str, speed: float, demo_faults: bool, persistence: int, cooldown: int):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file nahi mili: {csv_path}")

    df = pd.read_csv(csv_path)
    motor_cols = ["motor_1", "motor_2", "motor_3", "motor_4"]

    if demo_faults:
        active_df = df[df[motor_cols].max(axis=1) > 0.05].copy().reset_index(drop=True)
        df = inject_demo_scenario(active_df)

    monitor = RealTimeFaultMonitor(persistence=persistence, clear_cooldown=cooldown)
    records = df.to_dict(orient="records")

    mode_str = "MAX-SPEED BENCHMARK" if speed <= 0 else f"{speed:.1f}x LIVE REPLAY"
    print(f"\nStarting Ironbird Real-Time Monitor ({mode_str}) on {csv_path}...")

    prev_t = None
    for row in records:
        curr_t = float(row["time_sec"])
        if speed > 0 and prev_t is not None:
            dt = curr_t - prev_t
            if 0 < dt < 1.0:
                time.sleep(dt / speed)
        prev_t = curr_t
        monitor.process_sample(row)

    monitor.finalize()
    monitor.print_summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ironbird Real-Time Streaming Fault Monitor")
    parser.add_argument("csv_file", help="Aligned flight CSV file for replay")
    parser.add_argument("--speed", type=float, default=0.0, help="Replay speed (1.0=real-time, 15=fast, 0=instant)")
    parser.add_argument("--demo-faults", action="store_true", help="Inject mixed faults for live alert demo")
    parser.add_argument("--persistence", type=int, default=3, help="Consecutive windows to confirm fault")
    parser.add_argument("--cooldown", type=int, default=3, help="Consecutive normal windows to clear fault")
    args = parser.parse_args()

    run_replay(
        csv_path=args.csv_file,
        speed=args.speed,
        demo_faults=args.demo_faults,
        persistence=args.persistence,
        cooldown=args.cooldown,
    )