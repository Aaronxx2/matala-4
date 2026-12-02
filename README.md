# Ex4 — The Amazing Race: Autonomous Control of a Mini WiFi FPV RC Car

A lightweight, **KISS** (CPU-only, pure Python + OpenCV + NumPy) end-to-end autonomous driving framework for a 1:36 WiFi FPV RC car. Given **only the monocular FPV camera feed**, the system detects the drivable lane and its yellow centerline, estimates vehicle motion and 3D looming obstacles, compensates for WiFi RTSP latency, and steers the car autonomously around tracks without leaving the lane.

---

## Key Results at a Glance
- **60-second autonomous race (hardened 3D simulator):** **2.74 full laps** (`34.4 m`, `0.57 m/s`), **0 collisions**, **0 off-track**, **0 reverses** under `200 +/- 80 ms` variable RTSP latency, fisheye distortion, JPEG/motion blur, specular floor glare, UDP drops, and uncalibrated steering trim/deadzone/battery drag.
- **Full Monaco circuit (hardened 3D simulator):** **1.00 lap** (`64.5 m`), **0 collisions**, **0 off-track**.
- **Real FPV video real-time overlay (`20260629103348.mp4`):** **~50 FPS on CPU** (`20.3 ms/frame` avg vs `40 ms` budget at `25 FPS`), generating the yellow centerline, `Wheel: XX%` / `Speed: XX%` HUD, and `time,frame,wheel,speed` CSV.
- **Automated verification:** `test_regression.py --integration` — all unit & integration regression tests passing.

---

## Repository Structure

```text
voiture/
├── README.md                              # Project overview & quick start (this file)
├── docs/
│   ├── SRS.md                             # Software Requirements Specification (To Do #2)
│   ├── sim_review.md                      # Technical review of FPV simulators (To Do #3)
│   └── testing_and_benchmarks.md          # Tuning, testing strategy, benchmarks & conclusion (#7, #8, #11)
├── repo/my-car-control/                   # Starter manual WiFi RC controller + real FPV video
│   ├── beginner_car_control.py            # Manual keyboard driving (RTSP + 16-byte UDP)
│   └── video/20260629103348.mp4           # Real FPV car footage
└── perception/                            # Autonomous driving stack & 3D simulator
    ├── requirements.txt                   # Only 2 packages: opencv-python, numpy
    ├── perception.py                      # Undistort, Lab floor/lane centerline, 3-DOF optical flow, looming
    ├── autopilot.py                       # Smith-predictor latency comp, Tentacles/Disparity planner, sim runner
    ├── video_control_overlay.py           # Req 2a / To Do #6: yellow centerline + Wheel/Speed % on any video
    ├── drive_auto.py                      # Guideline 4: real-car autonomous RTSP/UDP runner + safety watchdog
    ├── calibrate_car.py                   # Real-car calibration (checkerboard camera, RTSP latency, UDP drive)
    ├── simulator.py                       # Realistic 1:36 FPV simulator (fisheye, jitter, glare, overhangs, actuators)
    ├── fps_physics_bridge.py              # Pipelined bridge to Rust Rapier3D physics engine (1:36 Froude)
    ├── validate_sim.py                    # Perception vs ground-truth validation script
    ├── test_regression.py                 # Automated unit & integration regression test suite
    └── outputs/                           # Timestamped recordings (.mp4, .png, .csv — gitignored)
```

---

## Quick Start (3 Steps)

### 1. Install dependencies (Python 3.10+)
```bash
pip install -r perception/requirements.txt
```

### 2. Run the Ex4 Preliminary Overlay on Real FPV Video (Req 2a / To Do #6 & #9)
Computes the **yellow lane centerline**, **`Wheel: XX%`** (`50%` = straight, `>50%` = right, `<50%` = left), and **`Speed: XX%`** in real time, and writes timestamped overlay video + `time,frame,wheel,speed` CSV:
```bash
cd perception
python video_control_overlay.py ../repo/my-car-control/video/20260629103348.mp4 \
    --out outputs/real_fpv_overlay.mp4 --csv outputs/real_fpv_commands.csv
```

### 3. Run a Full 60-Second Autonomous Race in the Hardened Simulator (Req 2b / To Do #5 & #9)
Records **original raw video**, **overlay video**, **CSV (`time,frame,wheel,speed`)**, and **top-down trajectory map** (all sharing the same `_YYYY-MM-DD_HH-MM-SS` timestamp):
```bash
cd perception
python autopilot.py --world track --seconds 60 \
    --raw-out outputs/race_track_60s_raw.mp4 \
    --out outputs/race_track_60s_overlay.mp4 \
    --csv outputs/race_track_60s_commands.csv \
    --map outputs/race_track_60s_map.png
```
Available worlds: `track`, `suzuka`, `monaco`, `lab` (add `--camo` for floor-colored poles, or `--clean` to disable camera/actuator impairments).

---

## Deploying to the Physical RC Car (TA Sessions & Live Demo)

### Step A — Calibrate the physical car once (`calib.json`)
```bash
cd perception
python calibrate_car.py camera  rtsp://172.16.11.1/live/ch00_1 --out calib.json
python calibrate_car.py latency rtsp://172.16.11.1/live/ch00_1 --out calib.json
python calibrate_car.py drive   --ip 172.16.11.1 --port 23458  --out calib.json
```

### Step B — Run autonomous 1-minute race with full recording & safety interlocks
```bash
cd perception
python drive_auto.py --calib calib.json --race-seconds 60 --record-prefix outputs/live_race
```
- Starts in **SAFE MANUAL STANDBY**.
- Press **`M`** to engage autonomous driving (`AUTO`), **`SPACE`/`X`** for instant emergency stop, **`Q`/`ESC`** to stop safely and quit.
- Automatic RTSP stall watchdog (`> 0.6 s`) stops the car if WiFi drops.

---

## Running Automated Tests
```bash
cd perception
python test_regression.py                 # Fast unit tests (~3.5 s)
python test_regression.py --integration   # Full unit + 3D simulator integration benchmarks (~80 s)
```

---

## Documentation Links
- [Software Requirements Specification (SRS)](docs/SRS.md)
- [Technical Review of FPV RC Simulators](docs/sim_review.md)
- [Tuning, Testing Strategy, Benchmarks & Conclusion](docs/testing_and_benchmarks.md)
- [Manual WiFi Car Control Guide](repo/my-car-control/README.md)
