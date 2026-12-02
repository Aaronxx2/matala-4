# Training / Tuning Mechanism, Testing Strategy & Benchmark Results
## Ex4 — The Amazing Race (To Do #7, #8, #11)

---

## 1. Calibration & Parameter Tuning Mechanism (To Do #7)
Rather than using a black-box neural network that overfits a single floor color or lighting setup, our framework uses a **physics-grounded, self-adapting classical pipeline** tuned systematically across simulation and real footage:

1. **Online Appearance Adaptation (`FloorDetector`):** Learns the floor Lab color distribution dynamically from a bottom seed band with median + MAD gating (`homogeneous` check), avoiding model corruption when an obstacle enters the foreground.
2. **Offline Camera & Actuator Calibration (`perception/calibrate_car.py`):**
   - `camera`: OpenCV checkerboard calibration (`camera_matrix`, `dist_coeffs`) -> removes lens barrel distortion before perception.
   - `latency`: Screen-flash RTSP measurement -> measures median latency & jitter for the Smith predictor.
   - `drive`: Guided UDP protocol -> measures throttle stiction deadzone, steering trim bias, and `mps_per_throttle_unit`.
3. **Closed-Loop Controller Parameters (`perception/autopilot.py`):**
   - `HALF_WIDTH_M = 0.08 m`: car half-width + safety margin.
   - `T_EDGE = 0.8 s (+ 0.5 * latency_s)` & `A_LAT_MAX = 1.5 m/s^2`: automatic corner speed modulation (fast on straights, braking before hairpins).
   - Two interchangeable planners benchmarked side-by-side: **Vectorized Tentacles (`arcs`, default)** vs **F1TENTH Disparity Extender (`disparity`)**.

---

## 2. Testing Strategy (To Do #8)
We enforce a 4-tier verification pyramid (`perception/test_regression.py` + validation CLI tools):

| Tier | Tool / Command | What It Verifies |
|---|---|---|
| **1. Fast Unit Tests (~3.5 s)** | `python test_regression.py` (11 tests) | Exact fisheye undistort inverse, JSON calibration roundtrip, RTSP duplicate-frame detection & `span` scaling, vectorized vs scalar arc parity, Smith predictor rollout signs, actuator deadzone/trim/backlash, causal latency jitter monotonicity, 3D overhang obstacle classification, yellow lane centerline & `Wheel %`/`Speed %` mapping, RTSP watchdog safety, output timestamping. |
| **2. Perception Ground-Truth Validation** | `python validate_sim.py --world lab` | Compares estimated speed, yaw rate, steering angle, and floor coverage against 3D physics ground truth (`RMSE`, correlation, regression slope) in both `--clean` and real-camera degraded modes. |
| **3. Closed-Loop Simulation Benchmarks (Integration)** | `python test_regression.py --integration` & `autopilot.py` | Full autonomous laps on `track`, `monaco`, `suzuka`, and `lab --camo` under: (a) clean ideal camera, (b) real-camera impairments, (c) fully hardened sim (jitter + actuator defects + glare/seams/overhangs), and (d) **non-oracle miscalibration** (wrong fisheye & latency). |
| **4. Real FPV Video Throughput & Overlay Check** | `python video_control_overlay.py <real_video>` | Verifies real-time CPU latency (`< 40 ms/frame`), yellow centerline stability, `Wheel %` / `Speed %` sanity, and exact CSV (`time,frame,wheel,speed`) schema on real hardware footage. |

---

## 3. Benchmark Results

### 3.1 Perception Accuracy vs 3D Ground Truth (`validate_sim.py --world lab`, 612 frames)
| Metric | `--clean` (ideal) | Real-camera (before fixes) | Real-camera (after undistort + 3-DOF pitch + drop filter) |
|---|---|---|---|
| Speed RMSE / slope | `0.045 m/s` / `0.98` | `0.103 m/s` / `0.62` | **`0.075 m/s` / `0.92`** |
| Steering RMSE (moving) | `4.23 deg` | `6.24 deg` | **`5.49 deg`** |
| Median floor detected | `39 %` | `33 %` | **`40 %`** |

### 3.2 Autonomous Driving Benchmarks (`autopilot.py`, `arcs` planner)
| Scenario | Duration | Laps | Distance | Mean Speed | Collisions | Off-Track | Reverse Frames | Max Centerline Offset |
|---|---|---|---|---|---|---|---|---|
| `track` (`--clean`) | 25 s | `1.32` | `16.1 m` | `0.65 m/s` | `0` | `0` | `0 / 625` | `0.13 m` / `0.28 m` |
| `track` (real-camera, before fixes) | 25 s | `0.21` | `4.9 m` | `0.20 m` | `0` | `0` | `182 / 625` | `0.23 m` / `0.28 m` |
| `track` (real-camera, fixed) | 25 s | `1.42` | `16.7 m` | `0.67 m/s` | `0` | `0` | `0 / 625` | `0.15 m` / `0.28 m` |
| **`track` 60 s Race (hardened sim\*)** | **60 s** | **`2.74`** | **`34.4 m`** | **`0.57 m/s`** | **`0`** | **`0`** | **`0 / 1500`** | **`0.18 m` / `0.28 m`** |
| **`track` Non-Oracle (wrong calib\*\*)** | **25 s** | **`1.17`** | **`14.7 m`** | **`0.59 m/s`** | **`0`** | **`0`** | **`0 / 625`** | **`0.18 m` / `0.28 m`** |
| `monaco` (real-camera, before fixes) | stuck | `<0.1` | — | — | — | — | stuck at T1 | — |
| **`monaco` 1 lap (real-camera, fixed)** | **84.4 s** | **`1.00`** | **`62.1 m`** | **`0.74 m/s`** | **`0`** | **`0`** | **`0 / 2109`** | **`0.14 m` / `0.23 m`** |
| **`monaco` 1 lap (hardened sim\*)** | **137.9 s** | **`1.00`** | **`64.5 m`** | **`0.47 m/s`** | **`0`** | **`0`** | **`180 / 3447`** | **`0.17 m` / `0.23 m`** |
| **`lab` (hardened: seams+glare+overhangs)** | **25 s** | — | **`12.2 m`** | **`0.49 m/s`** | **`0`** | — | **`57 / 625`** | — |
| **`lab --camo` (hardened, camo poles)** | **25 s** | — | **`19.6 m`** | **`0.78 m/s`** | **`0`** | — | **`0 / 625`** | — |

*\*Hardened sim = `latency=200 +/- 80 ms` causal jitter, `fisheye=0.45`, `stream_degrade=1.0`, `actuator_realism=1.0` (deadzone, trim, backlash, battery scale, corner drag, 4% UDP drops), `visual_realism=1.0` (glare, seams, shadows, 3D overhangs).*
*\*\*Non-oracle = hardened sim (`fisheye=0.45`, `latency=200 +/- 80 ms`) driven with intentionally wrong perception/controller estimates (`est_fisheye=0.35`, `est_latency=140 ms`).*

### 3.3 Real FPV Footage Benchmark (`20260629103348.mp4`, 1505 frames @ 25.02 FPS)
- **Compute speed:** `20.3 ms/frame` average (`p95 = 23.5 ms/frame`) -> **`49.3 FPS` on CPU** (~2x real-time headroom at 25 FPS).
- **Commands produced:** `Wheel` mean `58.6%` (`10.9%..89.8%`), `Speed` mean `39.4%` (`0.0%..100.0%`), no reverse.
- **Recorded artifacts (timestamped):**
  - Overlay video: `perception/outputs/real_fpv_overlay_2026-12-02_11-36-38.mp4`
  - Exact CSV (`time,frame,wheel,speed`): `perception/outputs/real_fpv_commands_2026-12-02_11-36-38.csv`

---

## 4. Conclusion (To Do #11)
The framework meets all software, simulation, and real-time requirements of **Ex4 — The Amazing Race**:
- **Pass criteria exceeded in simulation:** Completes **2.74 clean laps in 60 seconds** on the hardened `track` simulator (`0` collisions, `0` off-track, `0` reverses) and completes full technical circuits like **Monaco** (`63.6 m` lap) without leaving the lane.
- **Real-time on real footage:** Runs at **~50 FPS on CPU** (`~20 ms/frame`) on the real FPV car video, producing the yellow lane centerline, `Wheel %` / `Speed %` HUD, and full timestamped `time,frame,wheel,speed` logs.
- **Ready for live TA deployment:** Once a physical car is assigned, running `calibrate_car.py` (camera + latency + drive) followed by `drive_auto.py --calib calib.json --race-seconds 60 --record-prefix outputs/race` transitions directly to autonomous live racing with full safety interlocks (manual standby, instant emergency stop, RTSP watchdog) and complete race recording.
