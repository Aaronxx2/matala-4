# Software Requirements Specification (SRS)
## Ex4 — The Amazing Race: Real-Time Autonomous Control of a Mini FPV RC Car

## 1. Purpose & Scope
This document specifies the requirements for an end-to-end, camera-only autonomous driving framework for a budget WiFi FPV mini RC car (1:67.5 Froude scale, `7.0 x 3.0 cm` chassis, `4.0 cm` wheelbase, single roof-mounted RTSP camera at `3.3 cm` height / `2.0 cm` behind front bumper, 16-byte UDP control protocol).

**Primary objective:** Given only the live monocular FPV video stream, compute and execute real-time steering and speed commands so the car completes **at least one full lap in under 60 seconds** without leaving the lane, and maximizes total laps within 1 minute — with **zero human in the loop** during autonomous runs.

**Current state:** reached **with the real car on the winding white board of the lab: 5.64 laps in 60 s** without leaving the lane (28 December 2026, `testing_and_benchmarks.md`, 3.9). Also reached in the simulator, on wide tracks (45-55 cm) and on a copy of the class play mat (15 cm road with hairpins: 16 cars out of 16). No lap yet with the real car on the real play mat (3.7).

**Target audience (KISS):** Designed to be understandable, reproducible, and runnable by any engineering or science student using standard Python (`opencv-python`, `numpy`) without heavy robotics middleware (no ROS or GPU required).

---

## 2. System Overview

```
[Real FPV Car or 3D Simulator]
       │  RTSP video (25 fps, fisheye, latency + jitter, JPEG/blur)
       ▼
[CameraUndistorter]          Rectify lens barrel distortion -> pinhole (F_PX, CX, CY)
       │
       ▼
[Perception Pipeline]        1. FloorDetector (Lab region-growing -> drivable mask + yellow lane center)
                             2. MotionEstimator (3-DOF Lucas-Kanade optical flow: speed, yaw, pitch + looming)
                             3. ObstacleFusion (2D cluster + 2-frame temporal confirmation)
                             4. StateFilter (bicycle model state estimation)
       │
       ▼
[Autopilot Controller]       Smith-predictor pose rollout over RTSP latency window
                             + Vectorized Tentacles (or F1TENTH Disparity Extender)
                             + Lateral-acceleration & time-to-edge speed profile
       │  Wheel (0..100%) & Speed (0..100%)  ->  16-byte UDP packet (>= 20 Hz heartbeat)
       ▼
[Recorder & Telemetry]       Timestamped raw .mp4 + overlay .mp4 + CSV (time,frame,wheel,speed)
```

---

## 3. Functional Requirements

| ID | Requirement | Verification |
|---|---|---|
| **FR-1** | **Lane & Centerline Detection:** Segment the drivable floor below the horizon from each RGB frame and extract a smooth yellow lane centerline (`lane_centerline`). | Visual inspection on real FPV footage & simulated worlds + unit tests. |
| **FR-2** | **Control Overlay (Req 2a / To Do 6):** Render the yellow centerline and real-time `Wheel: XX%` (`50%` = straight, `<50%` = left, `>50%` = right) and `Speed: XX%` (`0..100%`, forward-only mode supported) on any input FPV video. | `video_control_overlay.py` run on `20260629103348.mp4`. |
| **FR-3** | **Monocular Odometry & Obstacle Looming:** Estimate vehicle speed, yaw rate, chassis pitch rate, and 3D looming obstacles (including floor-colored poles and low overhangs) from sparse optical flow. | `validate_sim.py` ground-truth correlation/RMSE & `lab --camo` collision test. |
| **FR-4** | **Autonomous Closed-Loop Driving (Req 1 & 2b):** Drive autonomously on arbitrary tracks (`track`, `suzuka`, `monaco`) and obstacle rooms (`lab`) without human intervention, staying inside lane boundaries. On narrow roads with borders (`tapis`, the class mat), without a map of the track (`lane_pilot.py`), or by following the dashed line in the middle of the road (`dash_pilot.py`). | `autopilot.py` 60 s race (`>= 1` full lap, `0` off-track, `0` collisions); full lap of the class mat in `test_regression.py --integration`. |
| **FR-5** | **Realistic FPV Simulation (To Do 4):** Provide a physics-backed 3D simulator replicating real FPV car impairments: fisheye barrel distortion, RTSP latency with causal jitter, frame drops, motion blur/JPEG degradation, actuator trim/backlash/deadzone/battery drag, UDP drops, floor glare/seams/shadows, and 3D overhangs. | `simulator.py` + `fps_physics_bridge.py` + `test_regression.py`. |
| **FR-6** | **Full Race Recording (To Do 9):** Record original raw video (`.mp4`), overlay video (`.mp4`), and exact per-frame CSV (`time,frame,wheel,speed`) at the original video frame rate, automatically timestamped (`_YYYY-MM-DD_HH-MM-SS`). | Verify all 3 output files and CSV schema/row count on every run. |
| **FR-7** | **Real-Car Calibration & Autonomous Runner (Guideline 4):** Provide a calibration tool (`calibrate_car.py`: OpenCV checkerboard, RTSP flash latency, guided UDP deadzone/trim/speed) and a real-car controller (`drive_auto.py`) with a UDP heartbeat of at least 20 Hz, using the measured values of the car (`real_car_calib.json`). | Unit tests (`TestCalibrationToolUnit`, `TestCarDriverUnit`, watchdog tests) + runs on the physical car. |
| **FR-8** | **Phone App:** Web page served by the computer, nothing to install: start, stop and watch an autonomous race, or drive by hand in a separate mode that is refused during a race. Works with the car and with the simulator. | `TestWebAppUnit` + full scenario with a recorded video (stop, phone lost, video lost, time up). |

---

## 4. Non-Functional Requirements

| ID | Category | Target |
|---|---|---|
| **NFR-1** | **Real-Time Performance** | Perception + planning compute time must stay below `40 ms/frame` (`>= 25 FPS`) on a standard laptop CPU so the control loop runs in real time without GPU. |
| **NFR-2** | **Latency & Miscalibration Robustness** | Must stay on track under calibrated `130 +/- 25 ms` (and up to `200 +/- 80 ms`) variable RTSP latency and tolerate calibration errors (non-oracle test: wrong fisheye `0.35` vs `0.50` and wrong latency estimate). |
| **NFR-3** | **Safety (Physical Car)** | `drive_auto.py` must start in safe MANUAL standby, support instant single-key emergency stop (`SPACE` / `X`), auto-stop via watchdog if RTSP stalls `> 0.6 s`, and send 10 stop-and-center packets on exit. |
| **NFR-4** | **Simplicity & Portability (KISS)** | Pure Python 3.10+ with only 2 pip dependencies (`opencv-python`, `numpy`); single-command runs and self-contained documentation. |
| **NFR-5** | **Reproducibility & Traceability** | Deterministic RNG seeds in simulation, automated unit + integration regression tests (`test_regression.py`), and timestamped output artifacts. |

---

## 5. External Interfaces
- **Video Input:** Any OpenCV-readable `.mp4` file or live `rtsp://<car_ip>/live/ch00_1` stream (resized internally to `960x540`).
- **UDP Control Output:** Fixed 16-byte packet (`ca 47 d5 00 00 00 00 00 66 <steer> <throttle> 80 00 00 <xor_cs> 99`) sent to `<car_ip>:23458` at 20 Hz or more.
  - `steer`: `0x40` (`0%`, full left) .. `0x80` (`50%`, straight) .. `0xC0` (`100%`, full right) nominal span (`+/-64`; physical car accepts up to `+/-74`, measured `L=10.5° / R=27.3°`).
  - `throttle`: `0x80` (`0%`, stop), `> 0x80` forward (simulator: deadzone `15` bytes, gain `0.020 m/s` per unit; physical car, measured: `16.7` bytes, `0.033 m/s`).
  - `xor_cs = packet[9] ^ packet[10] ^ packet[11]`.
- **Calibration File (`perception/real_car_calib.json`, loaded by default):** JSON storing the measured camera matrix and distortion, video latency and command delay, motor deadzone, gain and rise / stop times, and the steering angle for each byte. `drive_auto.py --calib` also accepts the simpler file written by `calibrate_car.py`.
- **Race Telemetry CSV:** UTF-8 CSV with header `time,frame,wheel,speed` (`time` in seconds, 0-indexed `frame`, `wheel` in `0..100`, `speed` in `0..100`).

---

## 6. Acceptance Criteria (Course Pass Conditions)
1. **Preliminary Gate (to receive physical RC car):**
   - Demonstrate `video_control_overlay.py` in real time on the provided FPV video showing the yellow lane centerline and `Wheel %` / `Speed %`.
   - Demonstrate closed-loop autonomous racing on the realistic FPV simulator.
2. **Final Race & Submission:**
   - Complete `>= 1` full lap in `< 60 s` without leaving the lane (`0` off-track frames).
   - Provide complete repository documentation (README, SRS, sim review, testing & benchmarks, conclusion) and full race recordings (raw video, overlay video, CSV).
