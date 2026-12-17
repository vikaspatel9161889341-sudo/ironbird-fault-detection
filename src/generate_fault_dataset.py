import os
import numpy as np
import pandas as pd

input_path = "data/normal_data.csv"
output_path = "data/labeled_dataset.csv"

if not os.path.exists(input_path):
    raise FileNotFoundError(
        "data/normal_data.csv nahi mili! Pehle 'python src\\extract_normal_data.py' run karo."
    )

df = pd.read_csv(input_path)

motor_cols = ["motor_1", "motor_2", "motor_3", "motor_4"]
active_df = df[df[motor_cols].max(axis=1) > 0.05].copy().reset_index(drop=True)
if len(active_df) < 1000:
    active_df = df.copy().reset_index(drop=True)

rng = np.random.default_rng(42)
n = len(active_df)
t = active_df["time_sec"].to_numpy(dtype=float)

datasets = []

# --- Class 0: Normal ---
normal_df = active_df.copy()
normal_df["run_id"] = 0
normal_df["label"] = 0
normal_df["fault_type"] = "Normal"
datasets.append(normal_df)

# --- Class 1: Gyro / IMU Sensor Fault (High noise + bias drift) ---
gyro_fault_df = active_df.copy()
gyro_fault_df["gyro_x"] += rng.normal(0.5, 0.8, size=n)
gyro_fault_df["gyro_y"] += rng.normal(-0.4, 0.8, size=n)
gyro_fault_df["gyro_z"] += rng.normal(0.3, 0.6, size=n)
gyro_fault_df["run_id"] = 1
gyro_fault_df["label"] = 1
gyro_fault_df["fault_type"] = "Gyro_Fault"
datasets.append(gyro_fault_df)

# --- Classes 2 to 5: Exact Motor Pinpointing (Motor_1 to Motor_4 Faults) ---
for idx, faulty_motor in enumerate(motor_cols, start=1):
    m_df = active_df.copy()
    # Failed motor power drop + healthy motors slight compensation
    m_df[faulty_motor] = np.clip(
        m_df[faulty_motor] * 0.45 + rng.normal(0.0, 0.02, size=n), 0.0, 1.0
    )
    for other_motor in motor_cols:
        if other_motor != faulty_motor:
            m_df[other_motor] = np.clip(m_df[other_motor] * 1.12, 0.0, 1.0)

    # Rotor imbalance vibration (35 Hz harmonic + broadband frame noise)
    m_df["acc_x"] += 1.5 * np.sin(2 * np.pi * 35.0 * t) + rng.normal(0.0, 1.8, size=n)
    m_df["acc_y"] += 1.5 * np.cos(2 * np.pi * 35.0 * t) + rng.normal(0.0, 1.8, size=n)

    m_df["run_id"] = idx + 1
    m_df["label"] = idx + 1
    m_df["fault_type"] = f"Motor_{idx}_Fault"
    datasets.append(m_df)

# --- Class 6: Battery / Power Rail Fault ---
battery_fault_df = active_df.copy()
battery_fault_df["bat_voltage"] = np.clip(
    battery_fault_df["bat_voltage"] - rng.uniform(2.5, 4.5, size=n), 0.0, None
)
battery_fault_df["bat_current"] = (
    battery_fault_df["bat_current"] * 1.35 + rng.normal(0.0, 1.5, size=n)
)
battery_fault_df["run_id"] = 6
battery_fault_df["label"] = 6
battery_fault_df["fault_type"] = "Battery_Fault"
datasets.append(battery_fault_df)

# Combine aur save karo
labeled_df = pd.concat(datasets, ignore_index=True)
labeled_df.to_csv(output_path, index=False)

print(f"7-Class labeled dataset saved to: {output_path}")
print("Total Shape (rows, cols):", labeled_df.shape)
print("\nClass Distribution:")
print(labeled_df["fault_type"].value_counts())