import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

input_path = "data/features.csv"
model_path = "models/fault_detector_rf.joblib"

if not os.path.exists(input_path):
    raise FileNotFoundError(
        "data/features.csv nahi mili! Pehle 'python src\\build_features.py' run karo."
    )

# 1. Feature dataset load karo
df = pd.read_csv(input_path)

meta_cols = ["run_id", "window_idx", "time_start_sec", "label", "fault_type"]
feature_cols = [c for c in df.columns if c not in meta_cols]

# 2. Leak-free chronological split (har run ka pehla 80% train, aakhri 20% test)
train_parts = []
test_parts = []

for _, group in df.groupby("run_id"):
    group = group.sort_values("window_idx").reset_index(drop=True)
    split_idx = int(len(group) * 0.8)
    train_parts.append(group.iloc[:split_idx])
    test_parts.append(group.iloc[split_idx:])

train_df = pd.concat(train_parts, ignore_index=True)
test_df = pd.concat(test_parts, ignore_index=True)

X_train, y_train = train_df[feature_cols], train_df["label"]
X_test, y_test = test_df[feature_cols], test_df["label"]

print(f"Train windows: {len(train_df)} | Test windows: {len(test_df)} | Features: {len(feature_cols)}")

# 3. Random Forest Classifier train karo
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# 4. Test set par evaluation karo
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

label_map = (
    df[["label", "fault_type"]]
    .drop_duplicates()
    .sort_values("label")
    .set_index("label")["fault_type"]
    .to_dict()
)
target_names = [label_map[i] for i in sorted(label_map.keys())]

print(f"\nTest Accuracy: {acc * 100:.2f}%")
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=target_names, digits=4))

print("--- Confusion Matrix (Rows=Actual, Cols=Predicted) ---")
cm_df = pd.DataFrame(
    confusion_matrix(y_test, y_pred),
    index=[f"Actual_{name}" for name in target_names],
    columns=[f"Pred_{name}" for name in target_names],
)
print(cm_df)

# 5. Top 10 most important features dikhao
importances = pd.Series(model.feature_importances_, index=feature_cols)
print("\n--- Top 10 Most Important Features ---")
print(importances.sort_values(ascending=False).head(10).round(4))

# 6. Trained model bundle save karo
os.makedirs("models", exist_ok=True)
bundle = {
    "model": model,
    "feature_cols": feature_cols,
    "label_map": label_map,
    "window_size": 50,
}
joblib.dump(bundle, model_path)
print(f"\nModel saved successfully to: {model_path}")