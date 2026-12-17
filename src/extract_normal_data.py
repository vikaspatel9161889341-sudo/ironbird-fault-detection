import pandas as pd
from pyulog import ULog

# 1. Flight log load karo
log_path = "data/sample_flight.ulg"
print("Loading flight log... (10-15 seconds lag sakte hain)")
ulog = ULog(log_path)

def get_df(topic_name, cols_map):
    data = ulog.get_dataset(topic_name).data
    df = pd.DataFrame({new_name: data[old_name] for old_name, new_name in cols_map.items()})
    df["timestamp"] = df["timestamp"].astype("int64")
    return df.sort_values("timestamp").reset_index(drop=True)

# 2. Har core sensor se zaroori columns nikalo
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

# 3. Sabhi sensors ko IMU timeline par nearest timestamp se align karo
merged = pd.merge_asof(imu, motors, on="timestamp", direction="nearest")
merged = pd.merge_asof(merged, battery, on="timestamp", direction="nearest")
merged = pd.merge_asof(merged, attitude, on="timestamp", direction="nearest")

# 4. Time ko seconds mein convert karo aur missing values clean karo
merged["time_sec"] = (merged["timestamp"] - merged["timestamp"].iloc[0]) / 1e6
merged = merged.ffill().bfill()

# 5. Clean Normal CSV save karo
output_path = "data/normal_data.csv"
merged.to_csv(output_path, index=False)

print(f"\nSaved successfully to {output_path}")
print("Shape (rows, cols):", merged.shape)
print("Total Missing Values:", int(merged.isna().sum().sum()))
print("Columns:", list(merged.columns))
print("\nFirst 5 Rows:")
print(merged[["time_sec", "gyro_x", "acc_z", "motor_1", "bat_voltage"]].head())