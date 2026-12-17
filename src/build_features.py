import os
import pandas as pd
from feature_utils import STEP_SIZE, WINDOW_SIZE, extract_window_features

input_path = "data/labeled_dataset.csv"
output_path = "data/features.csv"

if not os.path.exists(input_path):
    raise FileNotFoundError(
        "data/labeled_dataset.csv nahi mili! Pehle 'python src\\generate_fault_dataset.py' run karo."
    )

df = pd.read_csv(input_path)
rows = []

for run_id, group in df.groupby("run_id"):
    group = group.reset_index(drop=True)
    label = int(group["label"].iloc[0])
    fault_type = group["fault_type"].iloc[0]

    window_idx = 0
    for start in range(0, len(group) - WINDOW_SIZE + 1, STEP_SIZE):
        win = group.iloc[start : start + WINDOW_SIZE]
        feat = {
            "run_id": int(run_id),
            "window_idx": window_idx,
            "time_start_sec": float(win["time_sec"].iloc[0]),
            "label": label,
            "fault_type": fault_type,
        }
        feat.update(extract_window_features(win))
        rows.append(feat)
        window_idx += 1

features_df = pd.DataFrame(rows)
features_df.to_csv(output_path, index=False)

print(f"Features saved successfully to: {output_path}")
print("Total Windows Shape (rows, cols):", features_df.shape)
print("\nWindows per Class:")
print(features_df["fault_type"].value_counts())