# Ironbird AI Fault Detection & Lab Diagnostics Suite

An end-to-end Machine Learning and laboratory diagnostics platform for **Ironbird flight-test rigs** running PX4 flight controllers and external DAQ instrumentation. The system detects, pinpoints, and logs hardware faults offline (`.ulg`/`.csv`), in real-time streaming replay, and over live **PX4 MAVLink** telemetry, alongside a unified name-based diagnostic runner (`src/diagnose.py`) covering actuators, propulsion, vibration, IMU, PID control, HIL, wing configuration, and integrated rig audits.

---

## Key Highlights & Performance

| Metric | Result |
| :--- | :--- |
| **ML Model** | Random Forest Classifier (`n_estimators=100`, 60 engineered features) |
| **Fault Classes (7)** | `Normal`, `Gyro_Fault`, `Motor_1_Fault`, `Motor_2_Fault`, `Motor_3_Fault`, `Motor_4_Fault`, `Battery_Fault` |
| **Chronological Test Accuracy** | **96.83%** (leak-free 80/20 time-ordered split) |
| **Missed Fault Rate** | **0.0%** (`Normal` precision = `1.0000`) |
| **Real-Time Inference Latency** | **5.87 ms** average (`6.36 ms` p95) per 50-sample sliding window |
| **False-Alarm Control** | Confidence gating (`>= 0.65`) + persistence (`>= 3` windows) + clear-cooldown hysteresis |
| **Subsystem Lab Diagnostics** | Unified name-based CLI (`src/diagnose.py`) across 9 Ironbird diagnostic test suites |

---

## Visual Reports

| 7-Class Confusion Matrix | Top 12 Diagnostic Features |
| :---: | :---: |
| ![Confusion Matrix](reports/01_confusion_matrix.png) | ![Top Features](reports/02_top_features.png) |

| Vibration FFT Spectrum | Multi-Fault Pinpointing Timeline |
| :---: | :---: |
| ![Vibration FFT](reports/03_vibration_fft_comparison.png) | ![Fault Timeline](reports/04_demo_fault_timeline.png) |

---

## Repository Structure

```text
ironbird-fault-detection/
├── src/
│   ├── extract_normal_data.py        # PX4 .ulg parser & timestamp aligner
│   ├── generate_fault_dataset.py     # 7-class realistic fault injector
│   ├── feature_utils.py              # 60 sliding-window, motor-symmetry & FFT features
│   ├── build_features.py             # Windowed feature dataset generator
│   ├── train_model.py                # Leak-free Random Forest trainer & evaluator
│   ├── predict_log.py                # Offline .ulg / .csv fault diagnostic CLI
│   ├── realtime_monitor.py           # Sub-10ms streaming ring-buffer monitor + CSV alert logger
│   ├── mavlink_live.py               # Live PX4 MAVLink (USB/UDP) telemetry bridge
│   ├── diagnose.py                   # Unified name-based subsystem diagnostic runner
│   ├── generate_plots.py             # Publication-ready report plot generator
│   └── lab_modules/
│       ├── actuators_propulsion.py   # Actuator calibration, surface dynamics, motor propulsion & vibration
│       └── control_system_suite.py   # IMU attitude, PID control, mode/HIL, wing config & integrated rig
├── reports/                          # Generated PNG diagnostic graphs
├── data/                             # Local flight logs & CSVs (gitignored)
├── models/                           # Trained .joblib model bundles (gitignored)
├── logs/                             # Real-time fault alert CSV logs (gitignored)
└── requirements.txt