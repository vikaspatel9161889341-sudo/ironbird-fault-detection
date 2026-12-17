import argparse
import pandas as pd

from lab_modules import actuators_propulsion as ap
from lab_modules import control_system_suite as cs

REGISTRY = {
    "motor-propulsion": {
        "fn": ap.analyze_propulsion_curve,
        "demo": lambda: ap.make_demo_data("motor-propulsion"),
        "desc": "Motor thrust curve, RPM efficiency, voltage sag & motor/ESC overheating",
    },
    "motor-vibration": {
        "fn": ap.analyze_vibration_resonance,
        "demo": lambda: ap.make_demo_data("motor-vibration"),
        "desc": "Motor vibration RMS, FFT peak frequency & structural frame resonance",
    },
    "actuator-calibration": {
        "fn": ap.analyze_actuator_calibration,
        "demo": lambda: ap.make_demo_data("actuator-calibration"),
        "desc": "Servo/actuator deadband, hysteresis, travel symmetry & reversed direction",
    },
    "surface-dynamics": {
        "fn": ap.analyze_surface_dynamics,
        "demo": lambda: ap.make_demo_data("surface-dynamics"),
        "desc": "Control-surface delay, rise time, overshoot, settling & cross-coupling",
    },
    "imu-attitude": {
        "fn": cs.analyze_imu_and_attitude,
        "demo": lambda: cs.make_demo_data("imu-attitude"),
        "desc": "IMU gyro bias, thermal drift & attitude estimator tracking error",
    },
    "pid-control": {
        "fn": cs.analyze_control_law_pid,
        "demo": lambda: cs.make_demo_data("pid-control"),
        "desc": "Closed-loop step response, overshoot & PID gain sensitivity",
    },
    "mode-hil": {
        "fn": cs.analyze_mode_and_hil,
        "demo": lambda: cs.make_demo_data("mode-hil"),
        "desc": "Flight-mode switch actuator spikes & HIL hardware-vs-sim delay",
    },
    "wing-repeatability": {
        "fn": cs.analyze_wing_and_repeatability,
        "demo": lambda: cs.make_demo_data("wing-repeatability"),
        "desc": "Wing height configuration vibration comparison & repeatability outliers",
    },
    "integrated-rig": {
        "fn": cs.analyze_degraded_and_integrated,
        "demo": lambda: cs.make_demo_data("integrated-rig"),
        "desc": "Degraded-fault detection/recovery time & full rig power/vibration audit",
    },
}


def print_result(res: dict):
    print(f"\n================ {res['test_name']} ================")
    for k, v in res.items():
        if k in ("test_name", "faults"):
            continue
        print(f"  {k:26s}: {v}")
    if res["faults"]:
        for f in res["faults"]:
            print(f"  [!] FAULT DETECTED        : {f}")
    else:
        print("  [OK] RESULT               : Subsystem healthy (no faults)")


def list_tests():
    print("\nAvailable Ironbird Named Diagnostics (Use with --test <name>):\n")
    for name, info in REGISTRY.items():
        print(f"  {name:22s} -> {info['desc']}")
    print("\nPX4 Flight-Log / Live Telemetry AI Pinpointing (Motor 1-4, Gyro, Battery):")
    print("  python src\\predict_log.py <file.ulg>        -> Offline flight log fault pinpointing")
    print("  python src\\mavlink_live.py --connect COM3   -> Live PX4 MAVLink fault monitor\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ironbird Name-Based Fault Diagnostic Runner (No Experiment Numbers Needed)"
    )
    parser.add_argument("--list", action="store_true", help="Show all available named diagnostic tests")
    parser.add_argument("--test", choices=list(REGISTRY.keys()), help="Subsystem/fault test name to run")
    parser.add_argument("--csv", help="Path to sensor/DAQ CSV file")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in demo test (single --test or all tests if --test is omitted)",
    )
    args = parser.parse_args()

    if args.list:
        list_tests()
    elif args.self_test:
        targets = [args.test] if args.test else list(REGISTRY.keys())
        for name in targets:
            entry = REGISTRY[name]
            print_result(entry["fn"](entry["demo"]()))
    elif args.test and args.csv:
        entry = REGISTRY[args.test]
        df = pd.read_csv(args.csv)
        print_result(entry["fn"](df))
    else:
        list_tests()