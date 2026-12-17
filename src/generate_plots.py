import os
import joblib
import matplotlib
matplotlib.use("Agg")  # Headless backend: bina popup window ke fast PNG save karega
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix

from predict_log import inject_demo_scenario

os.makedirs("reports", exist_ok=True)


def plot_confusion_and_features():
    bundle = joblib.load("models/fault_detector_rf.joblib")
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    label_map = bundle["label_map"]

    df = pd.read_csv("data/features.csv")
    test_parts = []
    for _, group in df.groupby("run_id"):
        group = group.sort_values("window_idx").reset_index(drop=True)
        split_idx = int(len(group) * 0.8)
        test_parts.append(group.iloc[split_idx:])
    test_df = pd.concat(test_parts, ignore_index=True)

    X_test = test_df[feature_cols]
    y_test = test_df["label"]
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred) * 100.0

    labels_sorted = sorted(label_map.keys())
    names = [label_map[i] for i in labels_sorted]
    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)

    # --- Plot 1: 7-Class Confusion Matrix ---
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("Actual Class", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Ironbird 7-Class Fault Pinpointing Confusion Matrix (Test Accuracy: {acc:.2f}%)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig("reports/01_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # --- Plot 2: Top 12 Feature Importances ---
    importances = pd.Series(model.feature_importances_, index=feature_cols)
    top12 = importances.sort_values(ascending=False).head(12).iloc[::-1]

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    bars = ax.barh(top12.index, top12.values, color="#1f77b4", edgecolor="black", alpha=0.88)
    ax.set_xlabel("Random Forest Feature Importance", fontsize=11, fontweight="bold")
    ax.set_title("Top 12 Diagnostic Features (All-Motor Symmetry, Power & IMU)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    for bar, val in zip(bars, top12.values):
        ax.text(val + 0.0015, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.5)
    ax.set_xlim(0, top12.max() * 1.18)
    plt.tight_layout()
    plt.savefig("reports/02_top_features.png", dpi=150)
    plt.close(fig)


def plot_fft_and_timeline():
    raw_df = pd.read_csv("data/normal_data.csv")
    motor_cols = ["motor_1", "motor_2", "motor_3", "motor_4"]
    active = raw_df[raw_df[motor_cols].max(axis=1) > 0.05].copy().reset_index(drop=True)

    # --- Plot 3: Normal vs Faulty Motor Vibration FFT Spectrum (Exp 07-08 style) ---
    start_idx = 2000 if len(active) >= 2512 else 0
    seg = active.iloc[start_idx : start_idx + 512].copy().reset_index(drop=True)
    t = seg["time_sec"].to_numpy(dtype=float)
    dt = float(np.median(np.diff(t)))
    fs = 1.0 / max(dt, 1e-6)
    n = len(t)

    rng = np.random.default_rng(42)
    ax_norm = seg["acc_x"].to_numpy(dtype=float)
    ax_fault = ax_norm + 1.5 * np.sin(2 * np.pi * 35.0 * t) + rng.normal(0.0, 1.8, size=n)

    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    fft_norm = (2.0 / n) * np.abs(np.fft.rfft(ax_norm - np.mean(ax_norm)))
    fft_fault = (2.0 / n) * np.abs(np.fft.rfft(ax_fault - np.mean(ax_fault)))

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(freqs[1:], fft_norm[1:], label="Normal Flight", color="#2ca02c", linewidth=1.6)
    ax.plot(freqs[1:], fft_fault[1:], label="Motor Fault (35 Hz Imbalance + Noise)", color="#d62728", linewidth=1.3, alpha=0.88)
    ax.axvline(35.0, color="black", linestyle="--", linewidth=1.0, label="Injected 35 Hz Rotor Harmonic")
    ax.set_xlabel("Frequency (Hz)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Acceleration Amplitude (m/s^2)", fontsize=11, fontweight="bold")
    ax.set_title("Vibration FFT Spectrum: Healthy Flight vs Degraded Motor", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig("reports/03_vibration_fft_comparison.png", dpi=150)
    plt.close(fig)

    # --- Plot 4: Multi-Fault Scenario Timeline ---
    demo = inject_demo_scenario(active)
    n_demo = len(demo)
    t_all = demo["time_sec"].to_numpy(dtype=float)
    t_glitch = t_all[int(n_demo * 0.10)]
    t_m3 = t_all[int(n_demo * 0.25)]
    t_gyro = t_all[int(n_demo * 0.50)]
    t_bat = t_all[int(n_demo * 0.75)]
    t_end = t_all[-1]

    sub = demo.iloc[::5]
    ts = sub["time_sec"].to_numpy(dtype=float)

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.5), sharex=True)

    # Panel 1: Motors
    axes[0].plot(ts, sub["motor_1"], label="Motor 1", alpha=0.7, linewidth=1.0)
    axes[0].plot(ts, sub["motor_2"], label="Motor 2", alpha=0.7, linewidth=1.0)
    axes[0].plot(ts, sub["motor_3"], label="Motor 3 (Faulted)", color="#d62728", linewidth=1.5)
    axes[0].plot(ts, sub["motor_4"], label="Motor 4", alpha=0.7, linewidth=1.0)
    axes[0].set_ylabel("Motor Cmd (0-1)", fontweight="bold")
    axes[0].legend(loc="upper right", ncol=4, fontsize=8)
    axes[0].set_title("Ironbird Multi-Fault Injection & Pinpointing Timeline", fontsize=12, fontweight="bold")

    # Panel 2: Gyro X
    axes[1].plot(ts, sub["gyro_x"], color="#9467bd", linewidth=1.0, label="Gyro X")
    axes[1].set_ylabel("Gyro X (rad/s)", fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=8)

    # Panel 3: Battery Voltage
    axes[2].plot(ts, sub["bat_voltage"], color="#ff7f0e", linewidth=1.2, label="Battery Voltage")
    axes[2].set_ylabel("Voltage (V)", fontweight="bold")
    axes[2].set_xlabel("Flight Time (seconds)", fontsize=11, fontweight="bold")
    axes[2].legend(loc="upper right", fontsize=8)

    for ax in axes:
        ax.axvline(t_glitch, color="gray", linestyle=":", linewidth=1.2)
        ax.axvspan(t_m3, t_gyro, color="#ffcccc", alpha=0.35)
        ax.axvspan(t_gyro, t_bat, color="#e6ccff", alpha=0.35)
        ax.axvspan(t_bat, t_end, color="#ffe5cc", alpha=0.40)
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].text(t_glitch + 0.5, 0.92, "Glitch\n(Ignored)", fontsize=8, color="gray")
    axes[0].text((t_m3 + t_gyro) / 2, 0.92, "Motor_3_Fault", ha="center", fontsize=9, fontweight="bold", color="#b30000")
    axes[1].text((t_gyro + t_bat) / 2, axes[1].get_ylim()[1] * 0.78, "Gyro_Fault", ha="center", fontsize=9, fontweight="bold", color="#5b2c6f")
    axes[2].text((t_bat + t_end) / 2, 22.8, "Battery_Fault", ha="center", fontsize=9, fontweight="bold", color="#b35900")

    plt.tight_layout()
    plt.savefig("reports/04_demo_fault_timeline.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot_confusion_and_features()
    plot_fft_and_timeline()
    print("All 4 publication-ready plots saved to reports/:")
    for fname in sorted(os.listdir("reports")):
        print("  -", os.path.join("reports", fname))