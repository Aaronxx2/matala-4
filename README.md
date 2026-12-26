# Ex4 — The Amazing Race: Autonomous Control of a Mini WiFi FPV RC Car

A lightweight, **KISS** (CPU-only, pure Python + OpenCV + NumPy) end-to-end autonomous driving framework for a mini WiFi FPV RC car (`7.0 x 3.0 cm`, `4.0 cm` wheelbase, `3.3 cm` roof lens, 1:67.5 Froude scale). Given **only the monocular FPV camera feed**, the system detects the drivable lane and its yellow centerline, estimates vehicle motion and 3D looming obstacles, compensates for WiFi RTSP latency, and steers the car autonomously around tracks without leaving the lane.

---

## Key Results at a Glance
- **60-second autonomous race (hardened 3D simulator, 1:67.5 real-car calib):** **4.18 full laps** (`49.5 m`, `0.83 m/s`), **0 collisions**, **0 off-track**, **0 reverses** under `130 +/- 25 ms` variable RTSP latency, fisheye (`0.50`), JPEG/motion blur, specular floor glare, UDP drops, `15`-byte motor deadzone (`0.020 m/s/unit`), L/R steer asymmetry (`21.8° / 27.3°`), and uncalibrated trim/battery drag.
- **Full Monaco circuit (hardened 3D simulator):** **1.00 lap in 63 s** (`62.1 m`, `0.98 m/s`), **0 collisions**, **0 off-track**.
- **Real FPV video real-time overlay (`20260629103348.mp4`):** **~50 FPS on CPU** (`20.3 ms/frame` avg vs `40 ms` budget at `25 FPS`), generating the yellow centerline, `Wheel: XX%` / `Speed: XX%` HUD, and `time,frame,wheel,speed` CSV.
- **Multi-seed benchmark (40 unseen runs, 10 worlds):** mean speed `0.56 -> 0.70 m/s`, time off the drivable area `9.8 % -> 1.4 %`, steering jitter halved (see `docs/testing_and_benchmarks.md`, 3.4).
- **Physical car:** measured automatically (57 runs), then 5 autonomous runs of 15 s and one of 60 s on a mat, stopping at the edges in front of it (see `docs/testing_and_benchmarks.md`, 3.5 and 3.6). Laps on a real circuit are still to be done.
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
├── demo/                                  # Recorded demos: raw video, overlay video, CSV and map (see below)
├── repo/my-car-control/                   # Starter manual WiFi RC controller + real FPV video
│   ├── beginner_car_control.py            # Manual keyboard driving (RTSP + 16-byte UDP)
│   └── video/20260629103348.mp4           # Real FPV car footage
└── perception/                            # Autonomous driving stack & 3D simulator
    ├── requirements.txt                   # Only 2 packages: opencv-python, numpy
    ├── perception.py                      # Undistort, Lab floor/lane centerline, 3-DOF optical flow, looming
    ├── autopilot.py                       # Smith-predictor latency comp, Tentacles/Disparity planner, sim runner
    ├── video_control_overlay.py           # Req 2a / To Do #6: yellow centerline + Wheel/Speed % on any video
    ├── drive_auto.py                      # Guideline 4: real-car autonomous RTSP/UDP runner + safety watchdog
    ├── real_car_calib.json                # Measured values of our car, loaded by default by drive_auto.py
    ├── calibrate_car.py                   # Real-car calibration (checkerboard camera, RTSP latency, UDP drive)
    ├── simulator.py                       # Realistic 1:67.5 FPV simulator (fisheye, jitter, glare, overhangs, actuators)
    ├── fps_physics_bridge.py              # Pipelined bridge to Rust Rapier3D physics engine (1:67.5 Froude)
    ├── validate_sim.py                    # Perception vs ground-truth validation script
    ├── bench_autopilot.py                 # Multi-seed, parallel closed-loop benchmark (compare two versions)
    ├── test_regression.py                 # Automated unit & integration regression test suite
    ├── fps-physics/                       # Physics engine: Windows binary + Rust sources (MIT)
    └── outputs/                           # Timestamped recordings (.mp4, .png, .csv — gitignored)
```

---

## Recorded Demos (`demo/`)
- **60 s autonomous race in the simulator:** `race_track_60s_raw.mp4` (original video), `race_track_60s_overlay.mp4` (centerline, `Wheel %`, `Speed %`), `race_track_60s_commands.csv` (`time,frame,wheel,speed`), `race_track_60s_map.png` (driven path).
- **Overlay on the real FPV video of the starter project:** `starter_video_overlay.mp4`, `starter_video_commands.csv`.

---

## Quick Start (3 Steps)

### 1. Install dependencies (Python 3.10+)
```bash
pip install -r perception/requirements.txt
```
The simulator uses the physics engine in `perception/fps-physics`. The Windows binary is included. On Linux or macOS, build it once (needs [Rust](https://rustup.rs)):
```bash
cd perception/fps-physics && cargo build --release --bin agent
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
Available worlds: `track`, `suzuka`, `monaco`, `tapis`, `lab`, `desk` (plain dark mat on a desk, as in the real recordings) (add `--camo` for floor-colored poles, or `--clean` to disable camera/actuator impairments).

---

## Deploying to the Physical RC Car (TA Sessions & Live Demo)

The measured values of our car are in `perception/real_car_calib.json` and are loaded by default: there is nothing to calibrate.

1. Switch the car on and connect the computer to its Wi-Fi (`WL_FPV_CAR_...`).
2. Run the autonomous 1-minute race with full recording and safety interlocks:
```bash
cd perception
python drive_auto.py --race-seconds 60 --record-prefix outputs/live_race
```
- Starts in **SAFE MANUAL STANDBY**.
- Press **`M`** to engage autonomous driving (`AUTO`), **`SPACE`/`X`** for instant emergency stop, **`Q`/`ESC`** to stop safely and quit.
- Automatic RTSP stall watchdog (`> 0.6 s`) stops the car if WiFi drops.
- `--max-throttle 26` for a careful first run, up to `48` for more speed (default `30`).

For **another car**, measure it first, then pass the file with `--calib calib.json`:
```bash
python calibrate_car.py camera  rtsp://172.16.11.1/live/ch00_1 --out calib.json
python calibrate_car.py latency rtsp://172.16.11.1/live/ch00_1 --out calib.json
python calibrate_car.py drive   --ip 172.16.11.1 --port 23458  --out calib.json
```

---

## Running Automated Tests
```bash
cd perception
python test_regression.py                 # Fast unit tests (~3.5 s)
python test_regression.py --integration   # Full unit + 3D simulator integration benchmarks
python bench_autopilot.py --seeds 4       # Closed-loop benchmark over many worlds and seeds
```

---

## Documentation Links
- [Software Requirements Specification (SRS)](docs/SRS.md)
- [Technical Review of FPV RC Simulators](docs/sim_review.md)
- [Tuning, Testing Strategy, Benchmarks & Conclusion](docs/testing_and_benchmarks.md)
- [Manual WiFi Car Control Guide](repo/my-car-control/README.md)
