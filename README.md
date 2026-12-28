# Ex4 — The Amazing Race: Autonomous Control of a Mini WiFi FPV RC Car

A lightweight, **KISS** (CPU-only, pure Python + OpenCV + NumPy) end-to-end autonomous driving framework for a mini WiFi FPV RC car (`7.0 x 3.0 cm`, `4.0 cm` wheelbase, `3.3 cm` roof lens, 1:67.5 Froude scale). Given **only the monocular FPV camera feed**, the system detects the drivable lane and its yellow centerline, estimates vehicle motion and 3D looming obstacles, compensates for WiFi RTSP latency, and steers the car autonomously around tracks without leaving the lane.

---

## Result: 5.64 Laps in 1 Minute, Real Car, Lab Circuit
On 28 December 2026, in one run of 60 seconds, the real car drove **5.64 laps of the white winding board of the lab** (5 full laps, about 10.4 s each), by itself, without leaving the lane.

[![The race filmed from above, and what the car sees at the same moment](demo/race_lab_circuit_60s.jpg)](demo/race_lab_circuit_60s.mp4)

Click the picture for the video of the whole race: filmed from above on the left; on the right, the camera of the car with what the program detects, the wheel and the speed. The room is blurred to hide the people. How the laps were measured: `docs/testing_and_benchmarks.md`, 3.9.

---

## The Problem
A 7 cm toy car sends the video of its small camera over Wi-Fi. A computer must turn this video into steering and throttle, fast enough to drive **as many laps as possible in 1 minute without leaving the lane**, with nobody touching the controls.

It is hard because the picture arrives about 0.18 s late, the car has no other sensor, and this toy does not steer the same way on both sides (`10.5°` to the left, `27.3°` to the right).

## Scope
| In scope | Out of scope |
|---|---|
| Finding the road and its center line in the video, in real time | Traffic, traffic signs, several cars at once |
| Steering and speed computed on a laptop, without a GPU | Computing on the car itself |
| A simulator close to the real car, to develop without it | Photo-realistic simulation |
| Driving the real car, with automatic safety stops | Other car models without measuring them first |
| A phone page to run the race or drive by hand | An app to install from a store |

## Where We Stand
| Goal | State |
|---|---|
| Center line, wheel and speed drawn on a real video | Done |
| Autonomous laps in the simulator, on wide tracks (45-55 cm) | Done, see the results below |
| Real car driving by itself | Done on a plain mat (5 x 15 s and 1 x 60 s) |
| Phone app | Done, tested with the simulator and with recorded video |
| **Laps with the real car, on the winding white board of the lab** | **Done on 28 December 2026: 5.64 laps in 60 s**, without leaving the lane. See `docs/testing_and_benchmarks.md`, 3.9 |
| **Laps with the real car, on a white board with a dashed line (simple loop)** | **Done on 27 December 2026: 10 laps, then 12 laps, in two runs of 60 s**, without leaving the lane. See `docs/testing_and_benchmarks.md`, 3.8 |
| **One lap of the class play mat (15 cm road, hairpins) in under 1 minute** | **Done in the simulator: 16 cars out of 16**, 31 to 54 s per lap, 14 of them without touching a border. On the real mat: one try of a few seconds, no lap yet. See `docs/testing_and_benchmarks.md`, 3.7 |

---

## Key Results at a Glance
- **Real car on the lab circuit (winding white board, bends on both sides, dashed line):** **5.64 laps in 60 s**, 10.2 to 10.6 s per lap, never out of the lane, with `python web_app.py --dashes`.
- **Real car on a real circuit (white board, simple loop, dashed line):** two autonomous runs of 60 s in a row, **10 laps (5.7 s each) and 12 laps (4.8 s each)**, never out of the lane, with `python web_app.py --dashes`. A winding circuit with hairpins is not solved with this pilot.
- **Class play mat (copy of the mat in the simulator, measured car, leaning camera):** full lap in under 60 s for **16 of 16** simulated cars never used during development, average **43 s**. The car is not given a map: it draws the ground while it drives, reads the borders, and finds its own moves, reverse included. All 16 paths: `demo/class_mat_16_races.jpg`.
- **60-second autonomous race (hardened 3D simulator, wide `track`):** **4.18 full laps** (`49.5 m`, `0.83 m/s`), **0 collisions**, **0 off-track**, **0 reverses** under `130 +/- 25 ms` variable RTSP latency, fisheye (`0.50`), JPEG/motion blur, specular floor glare, UDP drops, `15`-byte motor deadzone (`0.020 m/s/unit`), L/R steer asymmetry (`21.8° / 27.3°`), and uncalibrated trim/battery drag.
- **Full Monaco circuit (hardened 3D simulator):** **1.00 lap in 63 s** (`62.1 m`, `0.98 m/s`), **0 collisions**, **0 off-track**.
- **Real FPV video real-time overlay (`20260629103348.mp4`):** **~50 FPS on CPU** (`20.3 ms/frame` avg vs `40 ms` budget at `25 FPS`), generating the yellow centerline, `Wheel: XX%` / `Speed: XX%` HUD, and `time,frame,wheel,speed` CSV.
- **Multi-seed benchmark (40 unseen runs, 10 worlds):** mean speed `0.56 -> 0.70 m/s`, time off the drivable area `9.8 % -> 1.4 %`, steering jitter halved (see `docs/testing_and_benchmarks.md`, 3.4).
- **Physical car:** measured automatically (57 runs), then 5 autonomous runs of 15 s and one of 60 s on a mat, stopping at the edges in front of it (see `docs/testing_and_benchmarks.md`, 3.5 and 3.6). Laps on a real circuit: first line of this list.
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
    ├── autopilot.py                       # Pilot for wide tracks and rooms: latency compensation, arcs, sim runner
    ├── video_control_overlay.py           # Req 2a / To Do #6: yellow centerline + Wheel/Speed % on any video
    ├── lane_pilot.py                      # Pilot for narrow roads with borders, like the class mat (default on the car)
    ├── dash_pilot.py                      # Simple pilot: follows the dashed line in the middle of the road (--dashes)
    ├── ground_map.py                      # Used by both pilots above: ground drawn from the video, position, borders, camera tilt
    ├── drive_auto.py                      # Guideline 4: real-car autonomous RTSP/UDP runner + safety watchdog
    ├── real_car_calib.json                # Measured values of our car, loaded by default by drive_auto.py
    ├── web_app.py + web_app.html          # Phone app: run and watch the race, or drive by hand
    ├── demo_video.py                      # Demo video: race filmed with a phone next to what the car sees and detects
    ├── calibrate_car.py                   # Real-car calibration (checkerboard camera, RTSP latency, UDP drive)
    ├── class_mat.png                      # Play mat of the course, from the photo of the assignment ("tapis" world)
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
- **Real car, 60 s on the lab circuit (5.64 laps):** `race_lab_circuit_60s.mp4` (from above + camera of the car, room blurred), `race_lab_circuit_60s_commands.csv` (`time,frame,wheel,speed`). The original videos are kept and not published: they show people.
- **60 s on the class play mat in the simulator (1.6 laps, never out of the lane):** `race_class_mat_60s_raw.mp4`, `race_class_mat_60s_overlay.mp4`, `race_class_mat_60s_commands.csv`. Paths of 16 other races: `class_mat_16_races.jpg` (yellow = forward, red = reverse).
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
Available worlds: `track`, `suzuka`, `monaco`, `tapis` (the play mat of the course), `lab`, `desk` (plain dark mat on a desk, as in the real recordings) (add `--camo` for floor-colored poles, or `--clean` to disable camera/actuator impairments).

---

## Phone App
Nothing to install, on the phone or on the computer. Try it without a car, on the play mat of the course:
```bash
cd perception
python web_app.py --sim tapis
```
The page opens on the computer with a QR code. Scan it with a phone **on the same network**. If Windows asks, allow Python on this network.

The simulated car has the measured defects of our car. Other worlds: `--sim track`, `suzuka`, `monaco`, `lab`, `desk`.

- **Race:** choose 15, 30 or 60 s and press **Start race**. The computer does all the driving; the phone shows the video, the time left, the wheel and the speed, and can stop the car.
- **Drive:** you drive, with four buttons. Refused during a race.
- With `--dashes`, when no image comes for `0.3 s` during a race, the car waits, then goes on by itself when the video is back. After `4 s`, the race ends.
- The car stops by itself when the time is up, when the video is lost (`> 0.6 s`, with the other pilots or in Drive), and when the phone is gone (`> 2.5 s`, or `0.4 s` after releasing a button in Drive).
- Every race is saved in `perception/outputs/`: raw video, overlay video and CSV.

With the real car, connect the computer to the car's Wi-Fi and run `python web_app.py --dashes` (road with a dashed line) or `python web_app.py` (class mat). The phone must reach the computer: use a second network of the computer (cable or another Wi-Fi), or join the car's Wi-Fi with the phone (not tried yet).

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
- Put the car on the road, facing the way to go. On the class mat, do a **first run of 30 s, then the race without closing the program**: the car learns how its camera leans, its battery and its steering, and keeps them for the next run.
- **Road with a dashed line in the middle: add `--dashes`.** Put the car on the dashes, straight. This is the pilot of our real laps. Without it, the car uses the pilot for the class mat, which did not manage a lap on the real boards.
- Plug the computer in and close the other heavy programs: a slow computer reacts too late in the bends.
- `--debug` also shows the ground drawn by the car and the moves it plans.
- `--wide` uses the other pilot, for a wide track or a room without painted borders (with `--max-throttle 26` for a careful run, up to `48`; default `30`).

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
python test_regression.py                 # Unit tests (~40 s)
python test_regression.py --integration   # Full unit + 3D simulator integration benchmarks
python bench_autopilot.py --seeds 4       # Closed-loop benchmark over many worlds and seeds
```

---

## Documentation Links
- [Software Requirements Specification (SRS)](docs/SRS.md)
- [Technical Review of FPV RC Simulators](docs/sim_review.md)
- [Tuning, Testing Strategy, Benchmarks & Conclusion](docs/testing_and_benchmarks.md)
- [Manual WiFi Car Control Guide](repo/my-car-control/README.md)
