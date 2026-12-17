import pandas as pd
from pyulog import ULog

# 1. Flight log load karo
log_path = "data/sample_flight.ulg"
ulog = ULog(log_path)

# 2. Log mein maujood sensor topics ki list dikhao
topics = sorted(set(d.name for d in ulog.data_list))
print(f"Total Topics Found: {len(topics)}")
print("First 15 Topics:", topics[:15])

# 3. Important sensor topic (sensor_combined) ke columns aur data dekho
target_topic = None
for name in ["sensor_combined", "vehicle_attitude", "actuator_outputs"]:
    for d in ulog.data_list:
        if d.name == name:
            target_topic = d
            break
    if target_topic:
        break

if target_topic is None:
    target_topic = ulog.data_list[0]

df = pd.DataFrame(target_topic.data)
print(f"\n--- Selected Topic: {target_topic.name} ---")
print("Columns:", list(df.columns))
print("\nFirst 5 Rows:")
print(df.head())