# Technical Review of FPV RC Car Simulators

## 1. Objective
To develop and validate an autonomous controller for our mini WiFi FPV RC car (`7.0 x 3.0 cm`, `4.0 cm` wheelbase, 1:67.5 Froude scale) before testing on the real hardware (To Do #3 & #4), we evaluated existing open-source autonomous driving simulators against four project-specific criteria:
1. **Scale & Dynamics Fidelity:** Accurate mini-car turning radius (`4.0 cm` wheelbase, `L=21.8° / R=27.3°`, `R≈10.0 / 7.75 cm`), tire slip, suspension pitch, and low-height FPV camera (`3.3 cm` above floor, `2.0 cm` behind front bumper).
2. **Real-Camera & Network Realism:** Ability to replicate cheap WiFi FPV artifacts — fisheye barrel distortion (`fisheye=0.50` / `fx=448.9 px`, `HFOV=93.84°` pinhole), `130 +/- 25 ms` variable RTSP latency (with FFmpeg `N_THREADS=1`), frame drops, motion blur, JPEG compression, floor glare, and open-loop actuator deadzone (`15` bytes, `0.020 m/s/unit`), asymmetry, and trim.
3. **KISS / Setup Effort:** Easy installation and fast headless execution on a standard Windows/Linux student laptop without requiring a dedicated GPU or ROS stack.
4. **Custom Track Authoring:** Fast creation of painted indoor circuits (ovals, hairpins, chicanes) and cluttered rooms with floor-colored or overhanging obstacles.

---

## 2. Comparative Survey

| Simulator | Physics Engine | Rendering | Setup / Hardware | Pros | Cons for Mini FPV RC Car |
|---|---|---|---|---|---|
| **CARLA** | Unreal Engine (PhysX / Chaos) | Photorealistic 3D | Heavy (~20 GB, dedicated GPU required) | Rich urban traffic, sensors, weather | Full-size cars only; massive overkill for a 7.0 cm indoor toy; slow on student laptops. |
| **Gazebo + ROS 2** | ODE / Bullet / DART | OGRE 3D | Moderate–Heavy (Linux/WSL2 + ROS 2 stack) | Industry-standard robotics middleware, realistic URDF physics | Steep learning curve for non-CS students; tedious to simulate cheap RTSP/JPEG/actuator quirks. |
| **Webots** | ODE | OpenGL 3D | Moderate (cross-platform GUI) | Clean GUI, Python API, supports small robots | Camera pipeline lacks native WiFi RTSP latency/jitter/JPEG degradation; slower headless batching. |
| **DonkeyCar Gym (Unity)** | Unity PhysX | Unity 3D | Light–Moderate (binary download) | Popular for 1:10 RC car behavioral cloning, simple Python socket API | Fixed tracks, limited physics customization (no Froude 1:67.5 Pacejka or actuator backlash/trim), low visual flexibility. |
| **F1TENTH Gym** | 2D Single-Track Bicycle | 2D top-down + 2D LiDAR | Very Light (pure Python) | Extremely fast RL/planning benchmarks | **No FPV camera** (LiDAR-only); cannot test monocular vision, floor segmentation, or optical flow. |
| **Custom `CarSim` + `fps-physics` (Chosen)** | **Rapier3D (`fps-physics` Rust engine, 1:67.5 Froude-scaled Pacejka AWD + raycast suspension)** | **Python/OpenCV homography + 3D panels + calibrated real-camera degradation pipeline** | **Very Light (`opencv-python` + `numpy`, CPU-only)** | Exact RC interface (same 16-byte UDP bytes as real car); built-in fisheye, causal RTSP jitter, JPEG/blur, chassis pitch, actuator trim/deadzone/asymmetry/backlash, glare/seams/overhangs; headless & reproducible | Stylized 2.5D rendering (no full raytraced global illumination or complex 3D mesh clutter like chairs). |

---

## 3. Justification of Selected Architecture
We built a **hybrid simulator** (`perception/simulator.py` + `perception/fps_physics_bridge.py`) combining:
- **3D rigid-body vehicle dynamics** via the Rust `fps-physics` engine (Rapier3D at 120 Hz), using **Froude scaling** (`length x 67.5`, `time x sqrt(67.5) ≈ 8.216`, `velocity x 8.216`, preserving `1G` gravity, tire grip, load transfer, and collisions).
- **Calibrated FPV camera & network pipeline** matched directly to our real car (`perception/real_car_calib.json` & `repo/my-car-control/video/20260629103348.mp4`):
  - `25 FPS`, `93.84°` pinhole HFOV (`fx=448.9 px`), lens height `3.3 cm` (`2.0 cm` behind front bumper), ground horizon `0.50 H`.
  - Barrel fisheye distortion (`fisheye=0.50`), chassis suspension pitch coupling, directional motion blur, sensor softness, auto-exposure drift, radial vignetting, JPEG Q=33 macroblocking, and RTSP frame drops.
  - Causal variable RTSP latency (`130 +/- 25 ms` bounded random walk + stalls, measured with FFmpeg `N_THREADS=1`).
  - Open-loop RC actuator defects: measured throttle stiction deadzone (`15` bytes, `0.020 m/s` per unit), battery speed variation (`0.82x–1.15x`), cornering drag, L/R steering asymmetry (`21.8°` left / `27.3°` right), trim bias (`+/- 3°`), mechanical backlash (`1.5°`), and `4%` UDP packet drops.
  - Real indoor visual hazards: concrete floor expansion joints, specular fluorescent/window glare patches, cast pole shadows, floor-colored ("camo") poles, and 3D low overhang bars (`1.2–4.5 cm` above floor, physically colliding with the car).
- **Identical control interface:** `sim.step(steer_byte, throttle_byte)` accepts the exact same byte values (`0x40..0xC0`, `0x80` center/stop) as `beginner_car_control.py`, ensuring zero glue-code translation when moving from simulation to the physical car.

---

## 4. Known Limitations (Sim-to-Real Gap)
Even with domain randomization, some physical realities remain harder than simulation:
1. Complex 3D indoor geometry (rolling office chairs, cables, reflective chrome legs) is only approximated by poles and overhang bars.
2. Real WiFi latency spikes (`> 400 ms`) and battery voltage drop during a 1-minute race require empirical calibration on the physical car before racing — addressed by our companion tool `perception/calibrate_car.py`.
3. The H.264 encoder of the car skips blocks that hardly change, so the grain of a plain dark floor stays frozen while the car moves (14-53 % of the floor blocks in the recordings). The simulator now reproduces it, and the `desk` world copies the brightness of the recorded mat and desk.
4. Throttle response compared with the four calibration pulses of 1 s (one real measurement each): `2.8 / 8.2 / 30 / 18 cm` real against about `1.8 / 13 / 20 / 15.5 cm` simulated at `+16 / +22 / +30 / -24`. Same order of magnitude; more real measurements are needed before changing the physics.
