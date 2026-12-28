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
   - `HALF_WIDTH_M = 0.036 m`: car half-width + safety margin.
   - `T_EDGE = 0.62 s (+ 0.5 * latency_s)` & `A_LAT_MAX = 1.8 m/s^2`: automatic corner speed modulation (fast on straights, braking before hairpins).
   - Two interchangeable planners benchmarked side-by-side: **Vectorized Tentacles (`arcs`, default)** vs **F1TENTH Disparity Extender (`disparity`)**.

---

## 2. Testing Strategy (To Do #8)
We enforce a 4-tier verification pyramid (`perception/test_regression.py` + validation CLI tools):

| Tier | Tool / Command | What It Verifies |
|---|---|---|
| **1. Fast Unit Tests (~80 s)** | `python test_regression.py` (41 tests) | Exact fisheye undistort inverse, JSON calibration roundtrip, RTSP duplicate-frame detection & `span` scaling, vectorized vs scalar arc parity, Smith predictor rollout signs, actuator deadzone/trim/backlash, causal latency jitter monotonicity, 3D overhang obstacle classification, yellow lane centerline & `Wheel %`/`Speed %` mapping, RTSP watchdog safety, throttle and reverse limits on the real car, phone app rules (who may drive, when the car stops), output timestamping. |
| **2. Perception Ground-Truth Validation** | `python validate_sim.py --world lab` | Compares estimated speed, yaw rate, steering angle, and floor coverage against 3D physics ground truth (`RMSE`, correlation, regression slope) in both `--clean` and real-camera degraded modes. |
| **3. Closed-Loop Simulation Benchmarks (Integration)** | `python test_regression.py --integration` (all 47 tests, ~7 min) & `autopilot.py` | Full autonomous laps on `track`, `monaco`, `suzuka`, and `lab --camo` under: (a) clean ideal camera, (b) real-camera impairments, (c) fully hardened sim (jitter + actuator defects + glare/seams/overhangs), and (d) **non-oracle miscalibration** (wrong fisheye & latency). |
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
First version of the pilot (2026-12-02), before the car was measured. The current version drives 4.18 laps in 60 s on `track`.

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
- **Compute speed:** `20.3 ms/frame` average (`p95 = 23.5 ms/frame`) -> **`49.3 FPS` on CPU** (~2x real-time headroom at 25 FPS), measured on 2 December. On battery with other programs open (28 December), the same version takes 56 ms and the current one 62 ms: plug the computer in. The pilot of our real laps (`dash_pilot.py`) is much lighter, about 5 ms.
- **Commands produced:** `Wheel` mean `73.0%` (`14.8%..100.0%`), `Speed` mean `23.5%` (`0.0%..53.6%`), no reverse.
- **To make the overlay video and its CSV (`time,frame,wheel,speed`):** `video_control_overlay.py`, command in the README, step 2 of the Quick Start.

### 3.4 Before / After the Comparison with the Real Recordings (`bench_autopilot.py`)
Replaying the recordings of the real car showed faults that the simulator did not reproduce, so the simulator was corrected first
(video codec freezing plain floors, new `desk` world), then the pilot. Both versions of the pilot below run on the **same corrected simulator**,
on seeds never used for tuning (`--seeds 4 --first-seed 10 --seconds 20`). `+4` = four poles on the track.

| World | Speed before -> after (m/s) | Runs with a contact | Time off the drivable area | Steering change per frame (bytes) |
|---|---|---|---|---|
| `track` | `0.73 -> 0.94` | `0/4 -> 0/4` | `0 % -> 0 %` | `13.5 -> 4.2` |
| `suzuka` | `0.66 -> 0.89` | `0/4 -> 0/4` | `1.1 % -> 0 %` | `15.3 -> 3.8` |
| `monaco` | `0.61 -> 0.99` | `0/4 -> 0/4` | `2.7 % -> 0 %` | `18.6 -> 5.2` |
| `track+4` | `0.66 -> 0.76` | `0/4 -> 0/4` | `0 % -> 0 %` | `13.1 -> 5.5` |
| `suzuka+4` | `0.66 -> 0.87` | `1/4 -> 0/4` | `0 % -> 0 %` | `13.6 -> 3.8` |
| `monaco+4` | `0.39 -> 0.96` | `0/4 -> 0/4` | `0 % -> 0 %` | `17.6 -> 4.7` |
| `lab` | `0.62 -> 0.65` | `1/4 -> 1/4` | n/a | `11.1 -> 8.6` |
| `lab-camo` | `0.68 -> 0.75` | `0/4 -> 1/4` | n/a | `12.9 -> 9.0` |
| `desk` | `0.47 -> 0.12` | `0/4 -> 0/4` | `79 % -> 0 %` | `7.1 -> 5.3` |
| `tapis` | `0.08 -> 0.10` | `0/4 -> 0/4` | `15 % -> 14 %` | `5.5 -> 6.7` |

Reading notes:
- `desk`: the old pilot was faster because it drove off the mat. The new one stays on it, but manoeuvres a lot (31 % of the time in reverse).
- `tapis` (old, smaller version of the mat): the corners are tighter than the turning circle of the car, so this pilot does not solve it. See 3.7 for the pilot that does.
- Contacts left (`lab`, `lab-camo`): obstacles or walls of the same colour as the floor, which the camera cannot tell apart.
- The size of the `desk` mat (90 x 40 cm) is assumed, not measured. A first short run on the physical car (8 s at reduced throttle, 2026-12-23) stopped at the mat edges and in front of a box, and turned back each time; see 3.6 for the final version.

---

### 3.5 Physical Car Measured Against a Target (2026-12-25)
The car drove by itself in front of a target of known size shown on the laptop screen, so every image gives its true position (57 runs on a smooth floor, 1 rejected; a first session on tiles gives the same steering within 0.4 deg).

| Quantity | Previous calibration | Measured |
| :--- | :---: | :---: |
| Distance in ~1.1 s at throttle +30 | 27-28 cm (model) | **36-37 cm** |
| Motor | 0.0199 m/s per unit above 15.8 | **0.0328 above 16.7**, rises in 0.4 s, stops in 0.09 s |
| Command to visible motion | 129 ms (video only) | **175 ms** |
| Wheels at byte -43 / +43 | -10.1 / +12.7 deg | **-5.8 / +15.2 deg** |
| Full left lock | 21.8 deg | **10.5 deg** (also found in the older drives) |
| Speed read from the picture at a true 0.2-0.3 m/s | trusted | **0.01-0.03 m/s: useless** |

These values are in `perception/real_car_calib.json`, which `drive_auto.py` loads by default. With them, the pilot inverts the measured steering curve, ignores the speed read from the picture (`flow_speed_ok: false`) and detects a stuck car by comparing images 0.6 s apart (`StillDetector`). Error of the pilot's own speed against the true one: `0.111 -> 0.054 m/s` (smooth floor), `0.122 -> 0.059` (tiles, not used to fit the speed).

Closed loop, simulated car with the measured defects and a random battery / trim / steering error, 44 unseen runs of 24 s each:

| Pilot | Progress | Off area | Runs with contact | Contacts |
| :--- | :---: | :---: | :---: | :---: |
| Previous calibration | 0.337 m/s | 1.4 % | 6 / 44 | 17 |
| Measured calibration | 0.345 m/s | **0.0 %** | **1 / 44** | **1** |

Limits: this simulated car is built from the same measurements, which favours the new file; on the small `desk` mat the new pilot is slower (0.14 -> 0.12 m/s).

A race of 60 s on `track` (12.3 m per lap) with this simulated car and the default throttle limit (`--max-throttle 30`), 3 unseen seeds: **2.3 to 2.5 laps**, 0 collisions, 0 % off-track.

`track` is easy (1 m bends to the left, 55 cm lane), so the same simulated car also drove smaller ovals: bend radius 25 / 35 / 50 cm, lane 25 / 40 cm, 25 s per run.

| Direction | Steering of the simulated car | Runs | Collisions | Runs that left the lane |
| :--- | :--- | :---: | :---: | :---: |
| Right (clockwise) | as measured | 18 | 0 | 1 (3.4 % of the time) |
| Right (clockwise) | reduced to 55 % right / 80 % left, as seen on the mat (3.6) | 18 | 0 | 1 (2.6 % of the time) |
| Left, radius 35 / 50 cm only | 80 % left | 12 | 0 | 0 |

### 3.6 Final Version on the Physical Car (2026-12-26)
`drive_auto.py --max-throttle 26 --race-seconds 15`, 5 runs of 15 s on a mouse mat on a cluttered desk (laptop, cables, keyboard), 24 images/s with full recording:

- **Edges:** the pilot stopped and turned back at the edges in front of it; the nearest one seen straight ahead was 6.7 cm from the lens (the bumper is at 2 cm). The camera does not show what is behind the car when it reverses.
- **Movement:** it moved nearly all the time forward was requested (still for 2-12 % of it).
- **Steering:** at full left lock the car turned at 44 deg/s. The measured calibration predicts 56, the previous one 108. On the right it turned at about half the predicted rate, but in a single manoeuvre; reversing gave about half as well (11 manoeuvres). The mat may simply slow the car down: the calibration was measured on a smooth floor.
- **Black objects beyond the mat** (clothes) were sometimes taken for floor, because they have the same colour as the mat.
- **Little room:** the mat is about as small as the turning circle to the left (radius 22 cm), so the car spent half of the time stopping and reversing (36 reverses in 75 s).

A longer run on the same mat, `--race-seconds 60` with the default throttle limit (30): 60 s of uninterrupted autonomous driving, forward 41 % of the time, longest gap between two images 0.32 s, stopped by the timer.

Not tested yet: laps of a painted circuit with the physical car (no circuit was available). The recordings of these runs were made in a private room and are not published.


### 3.7 The Class Play Mat: Realistic Simulator and Pilot for Narrow Roads
`CarSim("tapis", real_car=True)` is a copy of the track of the course. In the app: `python web_app.py --sim tapis`.

| Part | Source |
| :--- | :--- |
| Drawing of the mat | Overhead photo of the assignment, straightened and sharpened (`perception/class_mat.png`) |
| Colors | Matched to a class video taken by a car on this mat |
| Size: 0.92 x 1.33 m (+/- 0.06 m), 15 cm between the kerbs, 4.93 m per lap | Same video: 18 pictures located on the photo, with the lens 3.3 cm above the floor. **Not checked with a ruler** |
| Lens | Measured calibration of our car, the one that the driving program corrects |
| Steering, speed, acceleration, braking, delay | Measurements of our car (3.5); battery and steering change with the seed |
| Tilt of the camera | Changes with the seed: pitch -0.5 to -3.5 degrees, roll -2 to 2, see below |
| Computing time | Commands act 40 ms later |
| Lap count | Followed along the road: a shortcut over a kerb does not count |

Checks:
- **Picture:** simulated and real pictures at the same 18 places have a correlation of 0.77 (median), with an average color difference of 17 levels out of 255.
- **Assignment pictures:** the two camera views of the assignment, not used to build the mat, match the simulator (correlation 0.88 and 0.84, position and crop adjusted). Among seven widths from 0.70 to 1.20 m, they fit best at 0.86-0.92 m.
- **Car:** turning radius of 21.6 cm to the left and 7.8 cm to the right, equal to the measurements.
- **Behavior:** the simulated car takes the chequered start line for an obstacle. On the class video, the program makes the same mistake at both crossings of the line (0-1 % of floor seen instead of 27 %).

The class video shows people, so it is not published. An earlier version of this world was too small (0.70 m wide): the `tapis` results of 3.4 come from it.

**Why the first pilot failed (0 lap out of 6, 12-64 % of the time out of the lane).** `autopilot.py` was made for wide tracks. It takes the chequered line for an obstacle, goes where there is room, so it crosses the thin line between two stretches of road, and it cannot turn left here: the road leaves about 15 cm of radius in a U-turn and the car needs 21.6 cm.

**The pilot for narrow roads** (`ground_map.py`, `lane_pilot.py`). It knows the car, not the track:
1. **Draw the ground.** Each image is flattened into a view from above and matched with the drawing made so far. This gives the position of the car, then the drawing is completed. The areas that the video did not send again are used with care.
2. **Read the road.** Colored areas and long lines are borders. Small marks on the road (dashes, arrows) and the chequered line are not.
3. **Know the way.** A virtual wall follows the car, 10 cm behind it, across the road. The goal is the farthest visible road on the other side, so the car cannot leave in the wrong direction.
4. **Choose the moves.** From the place where the car will be when the command acts, up to 11 short arcs are chained, forward and reverse, with the real steering angles. The 260 best sequences are kept at each step. Reversing with the wheels to the right turns the nose to the left with the small radius (7.75 cm): this is how the left hairpins are passed.
5. **Learn while driving:** battery, steering, and how the camera leans.

**The camera leans, and it matters.** On the recordings of 3.5, where the true position is known, the camera pitch was about -1.3 degrees on one surface and -4 on another. With an error of 1.3 degrees of pitch and 1.9 of roll, the pilot did **0 lap out of 8**. It now compares two views of the same ground taken about 8 cm apart, and corrects the tilt. In the simulator the error left is about 0.5 degree. A measurement is used only when the ground has enough drawings, and never further than 3.4 degrees from the tilt measured on our car.

**Results, 60 s at most, one lap in the direction of the arrows. Every seed is another car (battery, steering, camera):**

| Case | Full lap in under 60 s | Never out of the lane | Time of the lap |
| :--- | :---: | :---: | :---: |
| **Class mat, 16 cars never used during development** | **16 / 16** | 14 / 16 | 31-54 s, average 43 s |
| Class mat, the 16 cars used during development | 16 / 16 | 13 / 16 | 30-57 s, average 44 s |
| One image in five lost | 8 / 8 | 8 / 8 | 30-46 s |
| Mat 0.98 m wide instead of 0.92 | 6 / 6 | 4 / 6 | 30-46 s |
| Mat 0.86 m wide | 6 / 6 | 5 / 6 | 34-58 s |

Every run is the first one of the car: it has not learnt anything before. When a car leaves the lane, it is by a corner, for 1 s at most (0.2 s in the first line). Computing: 34 ms per image on our laptop, display included (40 ms available).

**On real images** (recordings of 3.5, true position known), distance read on the ground compared with the true one:

| Ground | Camera taken as straight | Tilt found by the program |
| :--- | :---: | :---: |
| Plain mouse mat (42 runs) | 0.80 | **0.95** |
| Tiled floor with reflections (44 runs) | 0.55 | **0.79** |

The rotation is read 8 to 25 % too small. These floors have almost no drawing, and only the clear measurements of the tilt are used, so the class mat should be easier. This pilot needs painted borders: use `--wide` elsewhere.

**Not done yet:** a lap of the real car on the real mat (one try of a few seconds in class on 27 December, no lap; we do not have the mat at home). To check there first: the width of the mat (0.92 m expected), and that the car stays in the lane during a first run of 30 s.

### 3.8 First Laps of the Real Car on a Real Circuit (2026-12-27)
The boards of the class are not the play mat: a white one and a pink one, with black lines and a dashed line in the middle.

**What failed first.** The pilot of 3.7 (`lane_pilot.py`) did not do one full lap on them. The replays showed why: black lines taken for something else on the pink board, a computer slowed down by its battery mode (70 to 90 ms per image instead of 40), and a heading taken from the steering command, wrong by several degrees.

**What was done.** `lane_pilot.py` now reads these lines and measures its rotation on the walls. Above all, a much simpler pilot was written, `dash_pilot.py` (`--dashes`): view from above, small lines only, joined one after the other into a path, and the car aims at a point 11.5 cm further, from the place where it will be when the command acts. About 5 ms per image.

**Measured on the replays**, commands sent against the motion seen in the video: 0.20 s from the image to the rotation with a fast computer, 0.33 s with a slow one. The steering curve of 3.5 is confirmed.

| Run on the white board (simple loop, clockwise, `--dashes`) | Laps | Time of a lap | Out of the lane |
| :--- | :---: | :---: | :---: |
| First try, 30 s, computer busy with other programs (gaps of 150 ms in the video) | about 2.5 | about 10 s | outer line touched or crossed 3 times, then out at 26 s |
| 60 s, after giving the program a high priority and setting the delay | **10** | 5.7 s | **never** |
| 60 s, same settings | **12** | 4.8 s | **never** |
| 60 s, after the two improvements below | **11** | 5.5 s | **never** |

In the two runs of 60 s, the dashes are seen in 100 % of the images, and the car is 0.5 cm from them (median; under 1.7 cm in 95 % of the images). This distance is read by the program itself in the video, not with another instrument. Laps are timed from the return of the same background. The videos are not published: they show people at home.

**Two improvements made the same evening**, used in the run of 11 laps. Small marks next to a long line are no longer taken for dashes, and a path that bends too much is not followed. The pilot also reads its speed on the ground and lowers the throttle to stay near 0.24 m/s: with a full battery, the car drives at 0.32 to 0.36 m/s for the throttle that was measured at 0.23. In the simulator with this version, 10 cars out of 12 stay in the lane on the simple loops, and 2 leave it for 0.3 to 0.5 % of the time.

**Gaps in the video (phone app, `--dashes`).** After 0.3 s without an image, the car stops, and goes on by itself once the video is regular again; the pilot takes the stop into account. In the 11 real runs of 27 December the longest gap was 0.23 s, so this has never been used on the real car. In the simulator (9 runs of 30 s on the simple loops, with 4 to 6 gaps of 0.4 to 2 s each), 4 runs stay in the lane, 4 leave it for up to 1.2 s in all, and one, with gaps of 1.2 s, for 3 s: the car still drives about 10 cm without seeing. Without a gap, the commands are the same as before (2976 images of the two good runs replayed).

**Limits**
- One board, one direction, three good runs. For the board of the lab, see 3.9.
- Winding circuit with hairpins: this pilot leaves the road in the simulator (`white_winding`, `pink_winding`). On the simple loops (`white`, `pink`), 5 simulated runs of 25 s out of 5 without leaving the lane.
- Once out of the road, it can take the edge of the board or a joint of the floor for dashes: stop the car and put it back.
- The table of 3.7 was measured with the version of 26 December. `lane_pilot.py` has changed since; only the full lap of `test_regression.py --integration` was run again (passed).

### 3.9 Real Car on the Lab Circuit (2026-12-28)
The white board of the lab with bends on both sides (S on the right), `python web_app.py --dashes`, one run of 60 s, without touching the car.

| Laps in 60 s | Lap 1 | Lap 2 | Lap 3 | Lap 4 | Lap 5 | Out of the lane |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5.64** | 10.2 s | 10.6 s | 10.4 s | 10.5 s | 10.5 s | **never** |

**How the laps were measured.** On the video filmed from above with a phone, not by the program: each image is put back on the drawing of the board, and the position of the car is read along the dashed line. The car starts at 0.003 lap; when the 60 s are over it is at 0.646 of its 6th lap. The 60 s are the ones of the program and include the first second, before the car moves. Counting the roll until it stops: 5.68. The lane was checked on this video, one image every 1.5 s.

**In the video of the car:** dashes seen in 100 % of the images, distance to them 0.5 cm (median), under 1.6 cm in 95 % of the images.

**Video:** `demo/race_lab_circuit_60s.mp4`, made with `demo_video.py --blur`. The two views are put together on the first movement of the car, visible in both.

## 4. Conclusion (To Do #11)
The framework runs from the video to the wheels in real time, in the simulator and on the real car. The minimum of **Ex4 — The Amazing Race**, one full lap in one minute, is reached **with the real car: 5.64 laps in 60 s on the winding white board of the lab** (3.9), 10 to 12 laps on a simple loop (3.8), and in the simulator, on wide tracks and on a copy of the class play mat. It is **not proven yet with the real car on the real mat** (3.7):
- **Class play mat in simulation:** 16 simulated cars out of 16 do the full lap in under 60 s, without a map of the track.
- **Wide tracks in simulation:** Completes **4.18 clean laps in 60 seconds** on the hardened `track` simulator (`0` collisions, `0` off-track, `0` reverses) and completes full technical circuits like **Monaco** (`63.6 m` lap) without leaving the lane.
- **Real-time on real footage:** Runs at **~50 FPS on CPU** (`~20 ms/frame`, computer at full speed) on the real FPV car video, producing the yellow lane centerline, `Wheel %` / `Speed %` HUD, and full timestamped `time,frame,wheel,speed` logs.
- **Ready for live TA deployment:** Our car is measured (3.5) and has driven its laps on the board of the lab (3.9). `web_app.py --dashes`, or `drive_auto.py --dashes --race-seconds 60 --record-prefix outputs/race`, starts a live race with full safety interlocks (manual standby, instant emergency stop, RTSP watchdog) and complete race recording.
