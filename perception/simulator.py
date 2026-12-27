"""
Simulator for the FPV car: same interface as the real one.

    sim = CarSim(world="lab")             # or "track", "suzuka", "monaco", "tapis", "desk"
    frame = sim.step(steer_byte, throttle_byte)   # bytes as in beginner_car_control.py
    sim.truth                              # ground truth: speed, yaw rate, steering, pose

Keyboard driving (same keys as the repo script):
    python simulator.py --world track
    python simulator.py --world lab --perception      # with the perception.py overlay
    python simulator.py --export-maps maps            # export all worlds for fps-physics playground.exe

Model: 3D rigid-body vehicle dynamics via `fps-physics` (`agent.exe`, Froude-scaled
1:67.5 with Pacejka tires, raycast suspensions, AWD traction and Rapier collisions).
Rendering: textured floor projected with a homography, walls and poles as vertical panels.

"tapis" is the track of the course: the real mat (photo, size, colours) seen through the measured lens
of the car. CarSim("tapis", real_car=True) also takes the bytes sent to the real car and moves like it.
"""
from __future__ import annotations

import argparse
from collections import deque
import math
from pathlib import Path

import cv2
import numpy as np

from fps_physics_bridge import FpsPhysicsWorld, PHYS_MAX_STEER_DEG, build_world_blueprint, export_playground_map
from perception import (CAM_HEIGHT_M, CAM_TO_FRONT_M, CAM_TO_REAR_M, CAR_LENGTH_M, CAR_WIDTH_M,
                        CX, CY, F_PX, H, HFOV_DEG, MAX_STEER_DEG, W, WHEELBASE_M, level_rotation, load_calib_flat)

PPM = 300                    # texture pixels per metre
ROOM_M = 7.0                 # square room
SPEED_PER_UNIT = 0.020       # measured m/s per effective throttle unit above deadzone
THR_DEADZONE = 15.0          # measured motor stiction deadzone (bytes around 128)
TAU_SPEED, TAU_STEER = 0.25, 0.10
WALL_H, POLE_H, POLE_R = 1.2, 0.7, 0.03
CAR_R = 0.5 * CAR_LENGTH_M   # 0.035 m half-length
CAM_OFFSET_FWD = 0.5 * CAR_LENGTH_M - CAM_TO_FRONT_M  # +0.015 m ahead of car center (2.0 cm behind bumper)
TRACK_W = 0.55

# Default real-camera/RTSP/RC-actuator impairments calibrated to the WiFi FPV RC car.
# Measured glass-to-glass RTSP latency on real car with FFmpeg N_THREADS=1 + nobuffer: 129 ms (118..158 ms).
DEFAULT_LATENCY_MS = 130.0
DEFAULT_LATENCY_JITTER_MS = 25.0
DEFAULT_FISHEYE = 0.50
DEFAULT_STREAM_DEGRADE = 1.0
DEFAULT_ACTUATOR_REALISM = 1.0
DEFAULT_VISUAL_REALISM = 1.0


# Centreline of the "suzuka" world, traced by hand from a circuit map (image pixels,
# in driving order, starting on the main straight). The real circuit crosses itself
# with a bridge; here the crossing is a flat intersection.
SUZUKA_PX = [
    (920, 322), (1000, 424), (1080, 527), (1118, 572), (1132, 600), (1125, 628), (1100, 645),
    (1075, 640), (1055, 618), (1035, 585), (1012, 558), (985, 548), (960, 545), (942, 530),
    (932, 505), (922, 478), (900, 460), (870, 455), (845, 445), (830, 425), (828, 400),
    (838, 372), (848, 345), (838, 318), (810, 302), (770, 296), (730, 298), (695, 312),
    (665, 340), (635, 375), (608, 405), (570, 418), (530, 420), (510, 405), (508, 372),
    (509, 330), (506, 285), (500, 240), (512, 195), (515, 172), (500, 160), (485, 172), (478, 200),
    (460, 235), (435, 255), (400, 262), (360, 262), (320, 255), (285, 240), (255, 218),
    (235, 190), (218, 155), (200, 118), (180, 100), (150, 97), (120, 103), (105, 122),
    (110, 148), (135, 178), (175, 215), (230, 250), (290, 283), (350, 308), (420, 332),
    (480, 350), (520, 360), (550, 362), (580, 352), (610, 335), (645, 305), (685, 270),
    (715, 248), (730, 250), (742, 263), (757, 262), (772, 247), (800, 237), (830, 240),
    (858, 255), (885, 280),
]


# Centreline of the "monaco" world, traced by hand from a map of the Monaco Grand Prix
# circuit (image pixels, in driving order, starting on the pit straight). The hairpin
# (turn 6) and the last corners are slightly opened up so that they suit this car,
# and the run from turn 11 to turn 12 is moved away from the sector 1 straight.
MONACO_PX = [
    (70, 505), (90, 450), (120, 380), (170, 300), (230, 230), (290, 185), (345, 152), (365, 137),
    (380, 137), (398, 150), (440, 180), (500, 210), (560, 245), (610, 280), (660, 302), (700, 325),
    (735, 350), (770, 375), (805, 387), (840, 385), (865, 360), (875, 320), (878, 285), (895, 262),
    (930, 250), (1000, 242), (1060, 235), (1095, 233), (1110, 245), (1105, 262), (1085, 280),
    (1070, 305), (1066, 335), (1075, 352), (1090, 358), (1104, 350), (1108, 325), (1112, 300),
    (1135, 295), (1165, 308), (1185, 325), (1175, 345), (1140, 375), (1080, 420), (1010, 455),
    (950, 472), (910, 472), (860, 460), (790, 435), (715, 410), (660, 378), (625, 352), (610, 342),
    (598, 348), (585, 340), (572, 326), (534, 308), (482, 272), (430, 230), (400, 208), (382, 204),
    (352, 210), (318, 226), (285, 250), (270, 274), (268, 297), (255, 320), (225, 360), (200, 395),
    (190, 405), (175, 400), (165, 405), (150, 430), (135, 465), (128, 490), (127, 530), (130, 560),
    (122, 578), (100, 572), (78, 552), (66, 530),
]

# "tapis" world: the play mat of the course. class_mat.png is the overhead photo of the assignment, straightened
# and sharpened, in the colours that the car's camera gives; its alpha channel is the road (between the kerbs).
# One pixel is 1/1000 of the mat width. The width comes from a video of a car on this mat, located on the photo
# image by image: the lens is 3.3 cm above the floor, hence a mat of 0.92 x 1.33 m (+-0.06). Not measured with a ruler.
MAT_IMAGE = Path(__file__).with_name("class_mat.png")
MAT_WIDTH_M = 0.92
MAT_MARGIN_M = 0.8                    # floor around the mat
MAT_MIPS = (1, 3, 8, 24)              # reductions of the picture, against flicker far from the car
# its dashed centre line, in the direction of the arrows, from the chequered line (pixels of class_mat.png)
MAT_PX = [
    (137, 584), (138, 779), (139, 969), (138, 1154), (139, 1248), (157, 1277), (176, 1297), (201, 1307), (231, 1316),
    (275, 1305), (324, 1278), (376, 1260), (430, 1246), (482, 1241), (534, 1241), (574, 1247), (618, 1257), (661, 1271),
    (701, 1291), (734, 1304), (763, 1310), (793, 1303), (824, 1286), (846, 1258), (858, 1221), (854, 1185), (856, 1143),
    (852, 1033), (834, 1013), (815, 991), (792, 974), (764, 966), (669, 966), (573, 967), (476, 968), (380, 968),
    (349, 968), (325, 951), (316, 918), (317, 892), (318, 863), (315, 836), (329, 810), (355, 795), (382, 796),
    (407, 797), (479, 795), (576, 794), (669, 792), (697, 794), (729, 792), (756, 768), (760, 736), (757, 700),
    (757, 671), (759, 637), (756, 605), (741, 573), (703, 569), (675, 569), (598, 570), (532, 569), (459, 569),
    (421, 569), (397, 540), (394, 498), (397, 456), (395, 422), (395, 380), (393, 337), (425, 309), (460, 308),
    (492, 309), (554, 317), (621, 333), (692, 353), (763, 388), (785, 404), (811, 404), (843, 390), (850, 349),
    (849, 314), (851, 282), (849, 248), (846, 211), (833, 183), (814, 163), (794, 148), (770, 139), (693, 133),
    (557, 136), (421, 135), (303, 136), (203, 137), (183, 156), (165, 176), (146, 198), (135, 225), (136, 384),
]
MAT_START_PX = (137, 508)              # centre of the car on the start line
REAL_CALIB = Path(__file__).with_name("real_car_calib.json")

# Boards used in class on 2026-12-27: a plain colour, black lines, dashed centre line. Colours, width of the road, lines
# and dashes come from the video of our car. The whole boards were never filmed: their size and their shape are guesses.
# name -> (colour BGR, width of the road, width of the lines, dash, gap, in metres, same way round as the mat?)
BOARDS = {
    "pink": ((135, 88, 200), 0.144, 0.004, 0.045, 0.025, False),
    "white": ((188, 188, 184), 0.106, 0.003, 0.025, 0.018, False),
    "white_winding": ((188, 188, 184), 0.106, 0.003, 0.025, 0.018, True),
    "pink_winding": ((135, 88, 200), 0.144, 0.004, 0.045, 0.025, True),
}
BOARD_LOOP_M = (0.98, 0.74, 0.15)      # length and width of the board, radius of the corners of the centre line

# "desk" world: the plain dark desk mat of the real test drives (outputs/reel/classic_*). The mat is the
# drivable area, the lighter desk around it is not. Size assumed (standard 90 x 40 cm mat), not measured.
DESK_MAT_M = (0.90, 0.40)
DESK_ROOM_M = (1.75, 1.25)
DESK_PPM = 600

# Video codec: a block that barely changes is not sent again, the previous one stays on screen. On the
# real car 14-53 % of the floor blocks are frozen that way while driving.
CODEC_BLOCK_PX = 20
CODEC_SKIP_DIFF = 2.2                 # mean grey-level change below which a block is skipped

# world name -> (traced points, metres per image pixel, texture pixels per metre, track width in metres)
TRACED_WORLDS = {
    "suzuka": (SUZUKA_PX, 0.02, 200, 0.45),
    "monaco": (MONACO_PX, 0.02, 200, 0.45),
}


def smooth_closed(p: np.ndarray, passes: int = 4) -> np.ndarray:
    for _ in range(passes):                              # Chaikin corner cutting = smooth closed curve
        q = np.roll(p, -1, axis=0)
        p = np.stack([0.75 * p + 0.25 * q, 0.25 * p + 0.75 * q], 1).reshape(-1, 2)
    return p


def resample_closed(p: np.ndarray, step: float) -> np.ndarray:
    """One point every `step` metres along the closed curve."""
    pc = np.vstack([p, p[:1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pc, axis=0).T))])
    t = np.arange(0, s[-1], step)
    return np.stack([np.interp(t, s, pc[:, 0]), np.interp(t, s, pc[:, 1])], 1)


def traced_centreline(points, scale, margin=1.0, step=0.02):
    """-> (centreline points in metres, room width, room height)."""
    p = smooth_closed(np.array(points, float))
    p[:, 1] = p[:, 1].max() - p[:, 1]                    # image y goes down, world y goes up
    p = p * scale
    p -= p.min(0) - margin
    line = resample_closed(p, step)
    w, h = np.ceil((p.max(0) + margin) * 4) / 4
    return line, float(w), float(h)


def _floor_texture(rng, base_bgr, w_m=ROOM_M, h_m=ROOM_M, ppm=PPM):
    nx, ny = int(w_m * ppm), int(h_m * ppm)
    tex = np.zeros((ny, nx, 3), np.float32) + np.array(base_bgr, np.float32)
    for scale, amp in ((4, 5), (16, 6), (64, 8), (400, 14)):        # multi-scale noise
        kx, ky = max(nx // scale, 2), max(ny // scale, 2)
        tex += cv2.resize(rng.normal(0, amp, (ky, kx, 1)).astype(np.float32), (nx, ny),
                          interpolation=cv2.INTER_CUBIC)[:, :, None]
    area = w_m * h_m
    for _ in range(int(18 * area)):                                  # scratches and spots
        p = rng.integers(0, (nx, ny))
        q = p + rng.integers(-60, 60, 2)
        c = float(rng.choice([-22, -15, 15]))
        cv2.line(tex, tuple(int(v) for v in p), tuple(int(v) for v in q), (c + base_bgr[0],) * 3, 1)
    for _ in range(int(51 * area)):
        p = rng.integers(0, (nx, ny))
        cv2.circle(tex, tuple(int(v) for v in p), int(rng.integers(1, 3)), (float(rng.integers(85, 110)),) * 3, -1)
    return tex


def real_lens_rays(calib: str | Path = REAL_CALIB) -> tuple[np.ndarray, np.ndarray]:
    """What each pixel of the real camera looks at: (right, down) at depth 1, for a level camera.

    Inverse of the correction made by perception.CameraUndistorter with the same file. The measured lens
    formula stops making sense near the corners (beyond 52 degrees): there, the angle goes on growing evenly.
    """
    cfg = load_calib_flat(calib)
    K, D = np.asarray(cfg["camera_matrix"], float), np.asarray(cfg["dist_coeffs"], float).ravel()
    k1, k2, p1, p2, k3 = D[:5]
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    xd, yd = (xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1]
    ru = np.linspace(0.0, 1.3, 500)
    rd = ru * (1 + k1 * ru ** 2 + k2 * ru ** 4 + k3 * ru ** 6)
    slope = (math.atan(ru[-1]) - math.atan(ru[-20])) / (rd[-1] - rd[-20])
    x, y = xd, yd
    for _ in range(10):                                  # remove the small tangential part, then the radial one
        xt, yt = np.clip(x, -1.2, 1.2), np.clip(y, -1.2, 1.2)
        r2 = xt * xt + yt * yt
        xr, yr = xd - (2 * p1 * xt * yt + p2 * (r2 + 2 * xt * xt)), yd - (p1 * (r2 + 2 * yt * yt) + 2 * p2 * xt * yt)
        r = np.hypot(xr, yr)
        angle = np.where(r < rd[-1], np.arctan(np.interp(r, rd, ru)), math.atan(ru[-1]) + slope * (r - rd[-1]))
        k = np.tan(np.minimum(angle, math.radians(74.0))) / np.maximum(r, 1e-9)
        x, y = xr * k, yr * k
    d = np.stack([x, y, np.ones_like(x)], -1) @ level_rotation(K, D).T
    z = np.maximum(d[..., 2], 0.2)
    return (d[..., 0] / z).astype(np.float32), (d[..., 1] / z).astype(np.float32)


class MeasuredCar:
    """The real car, as measured on 24 and 25 December 2026 (docs/testing_and_benchmarks.md, 3.5).

    Takes the two bytes sent to the car, returns those that make the physics engine move like it. Battery,
    steering trim and locks change a little with the seed, within what was measured.
    """

    def __init__(self, calib: str | Path = REAL_CALIB, seed: int = 0):
        cfg = load_calib_flat(calib)
        self.offsets, self.degrees = np.array(cfg["steer_map"], float).T
        self.deadzone, self.mps_per_unit = float(cfg["throttle_deadzone"]), float(cfg["mps_per_throttle_unit"])
        rng = self.rng = np.random.default_rng(1000 + seed)
        self.battery, self.trim_deg = float(rng.uniform(0.85, 1.15)), float(rng.uniform(-1.0, 1.0))
        self.left_scale, self.right_scale = float(rng.uniform(0.85, 1.2)), float(rng.uniform(0.85, 1.1))
        self.acc_rate, self.brake_tau = float(cfg["motor_acc_rate"]), float(cfg["motor_brake_tau_s"])
        # the camera leans a little: -1.3 degrees of pitch on one surface, -4 on another
        self.camera_lean = tuple(float(v) for v in np.radians((cfg["pitch_deg"] + rng.uniform(-1.5, 1.5), cfg["roll_deg"] + rng.uniform(-2.0, 2.0))))
        self.speed = 0.0                                          # what the real car would do now (m/s)
        self.wheel_deg = 0.0
        # seen on the boards on 27 December 2026: the wheels take up to 0.1 s to turn, and the car slows down at full right
        self.wheel_lag, self.load = float(rng.uniform(0.02, 0.12)), float(rng.uniform(0.5, 4.5))
        self.last = (128, 128)
        # commands act 80 ms later: 40 ms to reach the wheels (170 ms with the video, 175 measured) and 40 ms of computing
        self.queue = deque([self.last] * 2)

    def __call__(self, steer_byte: int, throttle_byte: int, engine_speed: float, dt: float) -> tuple[float, float]:
        if self.rng.random() > 0.04:                              # otherwise a lost packet: the previous one stays
            self.last = (steer_byte, throttle_byte)
        self.queue.append(self.last)
        steer, thr = self.queue.popleft()
        deg = float(np.interp(steer - 128, self.offsets, self.degrees))           # < 0 = left
        deg = deg * (self.left_scale if deg < 0 else self.right_scale) + self.trim_deg
        self.wheel_deg += (deg - self.wheel_deg) * min(1.0, dt / self.wheel_lag)
        deg = self.wheel_deg
        load = self.load * (deg / 27.3) ** 2
        target = max(0.0, abs(thr - 128) - self.deadzone - load) * self.mps_per_unit * self.battery
        target = math.copysign(target, thr - 128)
        speeding_up = abs(target) > abs(self.speed) and target * self.speed >= 0
        rate = self.acc_rate if speeding_up else 1.0 / self.brake_tau
        self.speed += (target - self.speed) * min(1.0, rate * dt)
        push = self.speed + 4.0 * (self.speed - engine_speed)     # the engine is slower than the real motor
        if push * self.speed <= 0.0:
            push = 0.0
        lock = PHYS_MAX_STEER_DEG
        return 128 + float(np.clip(deg, -lock, lock)) / MAX_STEER_DEG * 64, 128 + float(np.clip(push / SPEED_PER_UNIT, -128, 127))


class CarSim:
    def __init__(
        self,
        world="lab",
        seed=0,
        fps=25.0,
        camo=False,
        engine_dir=None,
        init_physics=True,
        latency_ms=DEFAULT_LATENCY_MS,
        latency_jitter_ms=DEFAULT_LATENCY_JITTER_MS,
        fisheye=DEFAULT_FISHEYE,
        stream_degrade=DEFAULT_STREAM_DEGRADE,
        actuator_realism=DEFAULT_ACTUATOR_REALISM,
        visual_realism=DEFAULT_VISUAL_REALISM,
        steer_trim_deg=None,
        speed_scale=None,
        real_car=False,
    ):
        self.camo = camo          # poles painted like the floor, without the dark base ring
        self.dt = 1.0 / fps
        rng = np.random.default_rng(seed)
        self.world = world
        self.poles = []
        self.overhangs = []       # list of (p1, p2, base_m, top_m) low horizontal bars
        self.track = None
        self.mat = None           # (x0, y0, x1, y1) of the desk mat, "desk" world only
        self.road = None          # road of the class mat, one cell per texture pixel, "tapis" world only
        self.calib = None         # calibration file of the simulated lens, when it is the real one
        self.car = MeasuredCar(seed=seed) if real_car else None
        self.camera_lean = self.car.camera_lean if real_car else (0.0, 0.0)       # pitch, roll of the camera (rad)
        if real_car:              # the measurements already contain these defects
            actuator_realism, steer_trim_deg, speed_scale = 0.0, 0.0, 1.0
        self.track_w = TRACK_W
        self.w = self.h = ROOM_M
        self.ppm = PPM
        self.visual_realism = float(np.clip(visual_realism, 0.0, 1.5))
        self.actuator_realism = float(np.clip(actuator_realism, 0.0, 1.5))
        line = None

        if world in TRACED_WORLDS:
            points, scale, self.ppm, self.track_w = TRACED_WORLDS[world]
            line, self.w, self.h = traced_centreline(points, scale)
        elif world == "track":
            # stadium shape: two 3 m straights joined by two half-circles of radius 1 m
            c = ROOM_M / 2
            a = np.linspace(-math.pi / 2, math.pi / 2, 160)
            sx = np.linspace(-1.5, 1.5, 150, endpoint=False)
            line = np.concatenate([
                np.stack([c + sx, np.full_like(sx, c - 1.0)], 1),
                np.stack([c + 1.5 + np.cos(a), c + np.sin(a)], 1),
                np.stack([c - sx, np.full_like(sx, c + 1.0)], 1),
                np.stack([c - 1.5 - np.cos(a), c - np.sin(a)], 1)])

        elif world == "tapis":
            tex, line = self._class_mat(rng)

        elif world in BOARDS:
            tex, line = self._board(rng, *BOARDS[world])

        elif world == "desk":
            (self.w, self.h), self.ppm = DESK_ROOM_M, DESK_PPM
            mw, mh = DESK_MAT_M
            self.mat = ((self.w - mw) / 2, (self.h - mh) / 2, (self.w + mw) / 2, (self.h + mh) / 2)

        centre = np.array([self.w / 2, self.h / 2])
        self.x, self.y, self.theta = centre[0], centre[1], 0.0
        if self.road is not None:
            self.track = line
        elif line is not None:
            # coloured outer ground, grey track with white borders
            tex = _floor_texture(rng, (70, 110, 60), self.w, self.h, self.ppm)
            self.track = line
            pts = (line * self.ppm).astype(np.int32).reshape(-1, 1, 2)
            grey = _floor_texture(rng, (125, 125, 122), self.w, self.h, self.ppm)
            m = np.zeros(tex.shape[:2], np.uint8)
            border_w = min(0.06, 0.18 * self.track_w)
            cv2.polylines(m, [pts], True, 255, int((self.track_w + border_w) * self.ppm), cv2.LINE_AA)
            tex[m > 0] = (235, 235, 235)
            m[:] = 0
            cv2.polylines(m, [pts], True, 255, int(self.track_w * self.ppm), cv2.LINE_AA)
            tex[m > 0] = grey[m > 0]
            del grey
        elif self.mat is not None:
            tex = self._desk_texture(rng)
            self.x, self.y = self.mat[0] + 0.12, centre[1]
            for fx, fy in ((rng.uniform(0.45, 0.65), 0.08), (rng.uniform(0.75, 0.90), 0.92)):   # mouse, bottle
                self.poles.append(np.array([self.mat[0] + fx * DESK_MAT_M[0], self.mat[1] + fy * DESK_MAT_M[1]]))
        else:
            tex = _floor_texture(rng, (125, 125, 122))
            for gx in np.arange(0.7, ROOM_M, 1.2):
                for gy in np.arange(0.7, ROOM_M, 1.2):
                    p = np.array([gx, gy]) + rng.uniform(-0.25, 0.25, 2)
                    if np.hypot(*(p - centre)) > 0.9:                # clear start area
                        self.poles.append(p)
            if self.visual_realism > 0.0:
                self._add_lab_overhangs(rng, centre)
        if line is not None:                                          # start line
            self.x, self.y = line[0]
            d = line[3] - line[0]
            self.theta = math.atan2(d[1], d[0])
        # non-uniform lighting, as in the real video
        ny, nx = tex.shape[:2]
        gx = np.linspace(0.8, 1.15, nx, dtype=np.float32)
        gy = np.linspace(1.15, 0.8, ny, dtype=np.float32)
        tex *= np.sqrt(gx[None, :] * gy[:, None])[:, :, None]
        if self.visual_realism > 0.0 and self.mat is None and self.road is None:
            self._apply_floor_realism(tex, rng, has_track=line is not None)
        self.tex = np.clip(tex, 0, 255).astype(np.uint8)
        del tex
        self.tex_lo = cv2.resize(self.tex, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)
        if self.road is not None:
            self.mips = [cv2.resize(self.tex, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) for k in MAT_MIPS]

        # walls: 0.25 m panels in varied colours (landmarks for rotation)
        self.panels = []
        segs = []
        for a in np.arange(0, self.w, 0.25):
            segs += [((a, 0), (a + .25, 0)), ((a, self.h), (a + .25, self.h))]
        for a in np.arange(0, self.h, 0.25):
            segs += [((0, a), (0, a + .25)), ((self.w, a), (self.w, a + .25))]
        for p1, p2 in segs:
            col = tuple(int(v) for v in rng.integers(60, 230, 3))
            if self.road is not None:                                 # classroom: plain walls, some wood and dark objects
                col = [(170, 190, 200), (165, 184, 194), (160, 178, 188), (95, 140, 185), (55, 55, 55)][rng.choice(5, p=(.35, .25, .2, .1, .1))]
            self.panels.append((np.array(p1, float), np.array(p2, float), col))

        self.speed = 0.0
        self.steer = 0.0          # rad, >0 = left
        self.yaw_rate = 0.0
        self.collided = False
        self.rng = rng
        self.latency_ms = max(0.0, float(latency_ms))
        self.latency_jitter_ms = max(0.0, float(latency_jitter_ms)) if self.latency_ms > 0.0 else 0.0
        self.fisheye = float(np.clip(fisheye, 0.0, 1.0))
        self.stream_degrade = float(np.clip(stream_degrade, 0.0, 1.5))
        self._stream_rng = np.random.default_rng(seed + 10007)
        self._act_rng = np.random.default_rng(seed + 20011)
        self._exp_gain = 1.0
        self._last_stream_frame: np.ndarray | None = None

        # Causal RTSP latency buffer (base delay + bounded jitter random walk).
        self._base_delay_f = (self.latency_ms / 1000.0) / self.dt
        self._jitter_f = (self.latency_jitter_ms / 1000.0) / self.dt
        self._cur_delay_f = self._base_delay_f
        self._max_delay_f = int(math.ceil(self._base_delay_f + self._jitter_f)) + 4
        self._frame_buf: deque[tuple[int, np.ndarray]] = deque(maxlen=max(2, self._max_delay_f + 2))
        self._render_idx = 0
        self._last_sent_idx = -1

        # Realistic RC actuator impairments (trim, backlash, deadzone, battery gain, UDP drops).
        ar = self.actuator_realism
        self._steer_trim_deg = (
            float(steer_trim_deg) if steer_trim_deg is not None
            else (float(self._act_rng.uniform(-3.0, 3.0)) * ar if ar > 0.0 else 0.0)
        )
        self._speed_scale = (
            float(speed_scale) if speed_scale is not None
            else (float(self._act_rng.uniform(0.82, 1.15)) if ar > 0.0 else 1.0)
        )
        self._thr_deadzone = THR_DEADZONE * ar
        self._steer_backlash_deg = 1.5 * ar
        # Measured locks: left 21.8 deg (R=10.0 cm), right 27.3 deg (R=7.75 cm) vs mean 24.55 deg.
        # Compensate half-backlash at lock so full-lock commands reproduce measured turning radii.
        self._steer_left_scale = 1.0 + ar * ((21.8 + 0.5 * 1.5) / MAX_STEER_DEG - 1.0)
        self._steer_right_scale = 1.0 + ar * ((27.3 + 0.5 * 1.5) / MAX_STEER_DEG - 1.0)
        self._udp_drop_prob = 0.04 * ar
        self._corner_drag = 0.18 * ar
        self._eff_steer_deg = 0.0
        self._last_rx_cmd = (128, 128)
        self.actuator_info = dict(
            trim_deg=self._steer_trim_deg,
            speed_scale=self._speed_scale,
            deadzone=self._thr_deadzone,
            backlash_deg=self._steer_backlash_deg,
            udp_drop_prob=self._udp_drop_prob,
        )

        # Precompute fisheye barrel LUT and vignetting mask once.
        if self.road is not None:
            self._build_mat_view()
        else:
            self._f_render, self._dist_maps = self._build_fisheye_lut(self.fisheye)
        if self.stream_degrade > 0.0:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            r2 = ((xx - CX) / (0.5 * W)) ** 2 + ((yy - CY) / (0.5 * H)) ** 2
            self._vignette = np.clip(1.0 - 0.16 * self.stream_degrade * r2, 0.55, 1.0)
            self._vignette = np.repeat(self._vignette[:, :, None], 3, axis=2).astype(np.float32)
        else:
            self._vignette = None

        # camera noise: a small pool of frames made once (drawing fresh noise for every
        # image was the slowest part of the rendering)
        noise_sigma = 2.0 + 2.8 * self.stream_degrade
        self._noise = []
        for _ in range(12):
            n = np.rint(rng.normal(0, noise_sigma, (H, W, 3))).astype(np.int16)
            self._noise.append((np.clip(n, 0, 255).astype(np.uint8), np.clip(-n, 0, 255).astype(np.uint8)))
        self._idx = 0             # nearest centreline point, followed along the lap
        self._progress = 0        # centreline points travelled since the start
        self._start_pose = (float(self.x), float(self.y), float(self.theta))
        self._physics: FpsPhysicsWorld | None = None
        if init_physics:
            self._physics = FpsPhysicsWorld(
                name=world,
                w_rc=self.w,
                h_rc=self.h,
                start_x=float(self.x),
                start_y=float(self.y),
                start_theta=float(self.theta),
                dt_rc=self.dt,
                track_rc=self.track if self.road is None else None,     # the class mat is flat, with the same grip everywhere
                track_w_rc=self.track_w,
                poles_rc=self.poles,
                pole_r_rc=POLE_R,
                overhangs_rc=self.overhangs,
                camo=self.camo,
                engine_dir=engine_dir,
            )
            self._sync_from_physics(self._physics.read_rc_state())
            if self._base_delay_f > 0.0 or self._jitter_f > 0.0:
                init_frame = self._render_stream()
                n_init = max(1, int(round(self._base_delay_f)))
                for k in range(n_init):
                    self._frame_buf.append((k, init_frame.copy()))
                self._render_idx = n_init
                self._last_sent_idx = 0

    def _class_mat(self, rng) -> tuple[np.ndarray, np.ndarray]:
        """The play mat of the course on a tiled floor: sets the room and the road -> (texture, centre line)."""
        img = cv2.imread(str(MAT_IMAGE), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(MAT_IMAGE)
        mh, mw = img.shape[:2]
        self.ppm = mw / MAT_WIDTH_M
        b = int(MAT_MARGIN_M * self.ppm)
        ny, nx = mh + 2 * b, mw + 2 * b
        self.w, self.h = nx / self.ppm, ny / self.ppm
        tex = np.zeros((ny, nx, 3), np.float32) + np.array((135, 158, 172), np.float32)
        tex += cv2.resize(rng.normal(0, 5, (ny // 30, nx // 30, 1)).astype(np.float32), (nx, ny))[:, :, None]
        tile = int(0.27 * self.ppm)                               # floor tiles, same scale as the mat on the photo
        for k in range(tile // 2, max(nx, ny), tile):
            tex[k:k + 3] *= 0.85
            tex[:, k:k + 3] *= 0.85
        inside = np.s_[b:b + mh, b:b + mw]
        tex[inside] = img[::-1, :, :3]                            # image y goes down, world y goes up
        self.road = np.zeros((ny, nx), bool)
        self.road[inside] = img[::-1, :, 3] > 127
        self.track_w = 0.15                                       # usual width between the kerbs
        p = np.array(MAT_PX, float)
        p = np.stack([p[:, 0] + b, mh - 1 - p[:, 1] + b], 1) / self.ppm
        line = resample_closed(smooth_closed(p, 2), 0.01)
        # start with the front bumper on the chequered line
        start = np.array([MAT_START_PX[0] + b, mh - 1 - MAT_START_PX[1] + b]) / self.ppm
        return tex, np.roll(line, -int(np.hypot(*(line - start).T).argmin()), axis=0)

    def _board(self, rng, color, road_m, line_m, dash_m, gap_m, winding) -> tuple[np.ndarray, np.ndarray]:
        """Plain board with a road drawn in black: a loop near the edge, or the road of the mat, narrower."""
        self.ppm, self.track_w = 1000.0, road_m
        if winding:
            line = resample_closed(smooth_closed(np.array(MAT_PX, float) / 1000 * MAT_WIDTH_M, 2), 0.01)
            bw, bh = line.max(axis=0) + line.min(axis=0)
            line[:, 1] = bh - line[:, 1]                          # image y goes down, world y goes up
            if self.world.startswith("pink"):                     # driven the other way in class: edge on the left
                line = np.roll(line[::-1], 130, axis=0)
        else:                                                     # clockwise from the middle of the left side
            bh, bw, r = BOARD_LOOP_M
            e = 0.5 * road_m + 0.012
            corners = ((e + r, bh - e - r, 180), (bw - e - r, bh - e - r, 90), (bw - e - r, e + r, 0), (e + r, e + r, -90))
            arcs = [(x + r * math.cos(a), y + r * math.sin(a)) for x, y, d in corners for a in np.radians(np.linspace(d, d - 90, 24))]
            line = resample_closed(np.array([(e, 0.35 * bh), *arcs]), 0.01)
        m, k = MAT_MARGIN_M, self.ppm
        line = line + m
        self.w, self.h = bw + 2 * m, bh + 2 * m
        nx, ny = int(self.w * k), int(self.h * k)
        tex = np.zeros((ny, nx, 3), np.float32) + np.array((108, 118, 120), np.float32)
        tex += cv2.resize(rng.normal(0, 5, (ny // 30, nx // 30, 1)).astype(np.float32), (nx, ny))[:, :, None]
        inside = np.s_[int(m * k):int((m + bh) * k), int(m * k):int((m + bw) * k)]
        tex[inside] = np.array(color, np.float32) + cv2.resize(
            rng.normal(0, 4, (24, 20, 1)).astype(np.float32), (inside[1].stop - inside[1].start, inside[0].stop - inside[0].start))[:, :, None]
        pts = (line * k).astype(np.int32).reshape(-1, 1, 2)
        wide, road = np.zeros((ny, nx), np.uint8), np.zeros((ny, nx), np.uint8)
        cv2.polylines(wide, [pts], True, 255, int((road_m + line_m) * k))
        cv2.polylines(road, [pts], True, 255, int((road_m - line_m) * k))
        tex[(wide > 0) & (road == 0)] = 16
        fine, period = resample_closed(line, 0.002), dash_m + gap_m
        for i in range(len(fine)):
            if (i * 0.002) % period < dash_m:
                cv2.line(tex, *(tuple(int(v * k) for v in fine[j % len(fine)]) for j in (i, i + 1)), (16, 16, 16), int(line_m * k))
        self.road = road > 0
        return tex, line

    def _build_mat_view(self) -> None:
        """Tables for `_render_mat`: direction seen by each pixel, picture reduction to use, map of the walls."""
        if self.fisheye > 0.0:
            self.calib = str(REAL_CALIB)
            self._ray_x, self._ray_y = real_lens_rays(self.calib)
        else:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            self._ray_x, self._ray_y = (xx - CX) / F_PX, (yy - CY) / F_PX
        ax, ay = self._ray_x, self._ray_y
        f = self._f_render = 0.98 * min(CX / float(np.abs(ax).max()), CY / float(np.abs(ay).max()), F_PX)
        self._dist_maps = cv2.convertMaps(CX + f * ax, CY + f * ay, cv2.CV_16SC2)
        ay = ay + self.camera_lean[0] + self.camera_lean[1] * ax
        self._floor_top = int(np.argmax((ay > 0.004).any(axis=1)))         # first row that can show the floor
        self._floor_down = ay[self._floor_top:].astype(np.float32)
        depth = CAM_HEIGHT_M / np.maximum(self._floor_down, 1e-3)
        want = np.log(np.maximum(self.ppm * depth ** 1.5 / (F_PX * math.sqrt(CAM_HEIGHT_M)), 1.0))
        logs = np.log(MAT_MIPS)
        level = np.interp(want, logs, np.arange(len(logs)))
        self._mip_bands = []                                      # (reduction, rows, weight of this reduction there)
        for i, k in enumerate(MAT_MIPS):
            weight = np.clip(1.0 - np.abs(level - i), 0.0, 1.0).astype(np.float32)
            rows = np.nonzero(weight.max(axis=1) > 0)[0]
            if len(rows):
                band = slice(int(rows[0]), int(rows[-1]) + 1)
                self._mip_bands.append((i, k, band, cv2.merge([weight[band]] * 3)))

    def _desk_texture(self, rng) -> np.ndarray:
        """Plain dark mat (L ~ 40, almost no texture) with a rim, on a grey desk (L ~ 85), as recorded."""
        nx, ny = int(self.w * self.ppm), int(self.h * self.ppm)
        tex = np.zeros((ny, nx, 3), np.float32) + np.array((85, 82, 80), np.float32)
        tex += cv2.resize(rng.normal(0, 4, (ny // 40, nx // 40, 1)).astype(np.float32), (nx, ny))[:, :, None]
        x0, y0, x1, y1 = (int(v * self.ppm) for v in self.mat)
        rim = max(2, int(0.004 * self.ppm))
        tex[y0 - rim:y1 + rim, x0 - rim:x1 + rim] = (62, 60, 58)
        tex[y0:y1, x0:x1] = np.array((42, 39, 39), np.float32) + rng.normal(0, 1.5, (y1 - y0, x1 - x0, 1))
        return tex

    def _add_lab_overhangs(self, rng, centre: np.ndarray) -> None:
        """Attach low horizontal bars (1.2-4.5 cm above floor) to a few poles so the 1.99 cm
        Rapier3D cabin collider and 3.3 cm roof camera physically collide with overhangs."""
        for p in self.poles:
            if len(self.overhangs) >= 4:
                break
            if np.hypot(*(p - centre)) < 1.35:
                continue
            if rng.random() > 0.30:
                continue
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            d = np.array([math.cos(ang), math.sin(ang)])
            p1 = p + d * (POLE_R + 0.01)
            p2 = p1 + d * 0.34
            if 0.3 < p2[0] < self.w - 0.3 and 0.3 < p2[1] < self.h - 0.3:
                self.overhangs.append((p1, p2, 0.012, 0.045))

    def _apply_floor_realism(self, tex: np.ndarray, rng, *, has_track: bool) -> None:
        """Paint concrete expansion joints, specular ceiling/window glare, and pole cast shadows."""
        ny, nx = tex.shape[:2]
        vr = self.visual_realism
        # 1. Floor expansion joints (concrete slabs in lab, matching real floor footage).
        if not has_track:
            seam_step = int(1.8 * self.ppm)
            seam_col = (float(max(35.0, 125.0 - 65.0 * vr)),) * 3
            for x in range(seam_step // 2, nx, seam_step):
                cv2.line(tex, (x, 0), (x, ny - 1), seam_col, max(1, int(0.006 * self.ppm)))
            for y in range(seam_step // 2, ny, seam_step):
                cv2.line(tex, (0, y), (nx - 1, y), seam_col, max(1, int(0.006 * self.ppm)))

        # 2. Soft specular glare patches (fluorescent lights / window reflections on the floor).
        glare = np.zeros((ny, nx), np.float32)
        n_glare = max(2, int(round(0.18 * self.w * self.h)))
        for _ in range(min(n_glare, 12)):
            cx = int(rng.integers(int(0.08 * nx), int(0.92 * nx)))
            cy = int(rng.integers(int(0.08 * ny), int(0.92 * ny)))
            rx = int(rng.uniform(0.25, 0.65) * self.ppm)
            ry = int(rng.uniform(0.12, 0.30) * self.ppm)
            ang = float(rng.uniform(0.0, 180.0))
            amp = float(rng.uniform(22.0, 42.0)) * vr
            cv2.ellipse(glare, (cx, cy), (rx, ry), ang, 0, 360, amp, -1)
        glare = cv2.GaussianBlur(glare, (0, 0), sigmaX=max(3.0, 0.08 * self.ppm))
        tex += glare[:, :, None]

        # 3. Directional cast shadows around poles in lab.
        if self.poles:
            shad = np.zeros((ny, nx), np.float32)
            s_dir = np.array([0.35, -0.22])
            for p in self.poles:
                p0 = (int(p[0] * self.ppm), int(p[1] * self.ppm))
                p1 = (int((p[0] + s_dir[0]) * self.ppm), int((p[1] + s_dir[1]) * self.ppm))
                cv2.line(shad, p0, p1, 30.0 * vr, max(3, int(0.09 * self.ppm)))
            shad = cv2.GaussianBlur(shad, (0, 0), sigmaX=max(2.0, 0.04 * self.ppm))
            tex -= shad[:, :, None]

    @staticmethod
    def _build_fisheye_lut(fisheye: float):
        if fisheye <= 1e-4:
            return F_PX, None
        # FOV/atan barrel model preserving HFOV_DEG across the width while bulging the centre.
        half_hfov = math.radians(HFOV_DEG * 0.5)
        alpha = 1.0 - 0.85 * fisheye
        t_edge = math.tan(alpha * half_hfov)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        dx = xx - CX
        dy = yy - CY
        r_px = np.hypot(dx, dy)
        theta = np.arctan(r_px * (t_edge / (0.5 * W))) / alpha
        theta = np.minimum(theta, math.pi * 0.5 - 0.05)
        r_u = np.tan(theta)
        inv_r = np.where(r_px > 1e-6, r_u / np.maximum(r_px, 1e-6), 0.0)
        x_u = dx * inv_r
        y_u = dy * inv_r
        max_xu = float(np.max(np.abs(x_u)))
        max_yp = float(np.max(y_u))
        max_yn = float(np.max(-y_u))
        f_fit = min((W - 2.0 - CX) / max_xu, (CX - 1.0) / max_xu,
                    (H - 2.0 - CY) / max_yp, (CY - 1.0) / max_yn)
        f_render = min(F_PX, f_fit * 0.98)
        map_x = (CX + f_render * x_u).astype(np.float32)
        map_y = (CY + f_render * y_u).astype(np.float32)
        return f_render, cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)

    def _sync_from_physics(self, state: dict) -> None:
        self.x = state["x"]
        self.y = state["y"]
        self.theta = state["theta"]
        self.speed = state["speed"]
        self.yaw_rate = state["yaw_rate"]
        self.steer = state["steer"]
        self.collided = bool(state["collided"])

    def close(self) -> None:
        if self._physics is not None:
            self._physics.close()
            self._physics = None

    def __enter__(self) -> "CarSim":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    @property
    def vehicle_state(self):
        return self._physics.vehicle_state if self._physics is not None else None

    def to_blueprint(self, for_playground: bool = True) -> dict:
        sx, sy, stheta = self._start_pose
        bp, _ = build_world_blueprint(
            name=self.world,
            w_rc=self.w,
            h_rc=self.h,
            start_x=sx,
            start_y=sy,
            start_theta=stheta,
            track_rc=self.track,
            track_w_rc=self.track_w,
            poles_rc=self.poles,
            pole_r_rc=POLE_R,
            overhangs_rc=self.overhangs,
            camo=self.camo,
            for_playground=for_playground,
        )
        return bp

    def _apply_actuator_impairments(self, steer_byte: int, throttle_byte: int) -> tuple[float, float]:
        """Simulate cheap RC car UDP drops, throttle deadzone/battery/corner-drag, trim and backlash."""
        if self.actuator_realism <= 0.0 and self._steer_trim_deg == 0.0 and self._speed_scale == 1.0:
            return float(steer_byte), float(throttle_byte)

        if self._udp_drop_prob > 0.0 and self._act_rng.random() < self._udp_drop_prob:
            steer_byte, throttle_byte = self._last_rx_cmd
        else:
            self._last_rx_cmd = (int(steer_byte), int(throttle_byte))

        # Steering: mechanical backlash, measured left/right asymmetry, and constant trim offset.
        steer_norm = float(np.clip((128.0 - float(steer_byte)) / 64.0, -1.0, 1.0))
        cmd_deg = steer_norm * MAX_STEER_DEG
        cmd_deg *= self._steer_left_scale if cmd_deg >= 0.0 else self._steer_right_scale
        half_bl = 0.5 * self._steer_backlash_deg
        if cmd_deg > self._eff_steer_deg + half_bl:
            self._eff_steer_deg = cmd_deg - half_bl
        elif cmd_deg < self._eff_steer_deg - half_bl:
            self._eff_steer_deg = cmd_deg + half_bl
        real_deg = float(np.clip(self._eff_steer_deg + self._steer_trim_deg, -PHYS_MAX_STEER_DEG, PHYS_MAX_STEER_DEG))
        max_span = PHYS_MAX_STEER_DEG / MAX_STEER_DEG * 64.0
        eff_steer_byte = float(np.clip(128.0 - real_deg / MAX_STEER_DEG * 64.0, 128.0 - max_span, 128.0 + max_span))

        # Throttle: real measured stiction deadzone (15 bytes) + battery speed scale + cornering drag.
        d_thr = float(throttle_byte) - 128.0
        if abs(d_thr) <= self._thr_deadzone:
            eff_d = 0.0
        else:
            eff_d = math.copysign(abs(d_thr) - self._thr_deadzone, d_thr)
            steer_norm = abs(real_deg) / MAX_STEER_DEG
            drag = max(0.5, 1.0 - self._corner_drag * steer_norm * steer_norm)
            eff_d *= self._speed_scale * drag
        eff_thr_byte = float(np.clip(128.0 + eff_d, 0.0, 255.0))
        return eff_steer_byte, eff_thr_byte

    def _deliver_delayed_frame(self, frame: np.ndarray) -> np.ndarray:
        """Causal RTSP latency buffer with bounded jitter and occasional micro-stalls."""
        if self._base_delay_f <= 0.0 and self._jitter_f <= 0.0:
            return frame
        idx = self._render_idx
        self._render_idx += 1
        self._frame_buf.append((idx, frame))
        if self._jitter_f > 0.0:
            # Mean-reverting random walk around base delay + rare brief RTSP stall.
            self._cur_delay_f += 0.25 * (self._base_delay_f - self._cur_delay_f)
            self._cur_delay_f += float(self._stream_rng.normal(0.0, 0.35 * self._jitter_f))
            if self._stream_rng.random() < 0.02:
                self._cur_delay_f += float(self._stream_rng.uniform(1.0, 2.5))
            lo = max(0.0, self._base_delay_f - self._jitter_f)
            hi = self._base_delay_f + self._jitter_f
            self._cur_delay_f = float(np.clip(self._cur_delay_f, lo, hi))
        target_idx = max(self._last_sent_idx, idx - int(round(self._cur_delay_f)))
        chosen_idx, chosen_frame = self._frame_buf[0]
        for f_idx, f_img in self._frame_buf:
            if f_idx <= target_idx:
                chosen_idx, chosen_frame = f_idx, f_img
            else:
                break
        self._last_sent_idx = max(self._last_sent_idx, chosen_idx)
        return chosen_frame.copy()

    # ------------------------------ dynamics ---------------------------------
    def step(self, steer_byte: int, throttle_byte: int):
        if self._physics is None:
            raise RuntimeError("Physics engine is not initialized (or has been closed)")
        if self.car is not None:
            eff_steer, eff_thr = self.car(steer_byte, throttle_byte, self.speed, self.dt)
        else:
            eff_steer, eff_thr = self._apply_actuator_impairments(steer_byte, throttle_byte)
        self._sync_from_physics(self._physics.step(eff_steer, eff_thr))
        if self.road is not None:
            self._follow_road()
        elif self.track is not None:                     # lap progress: follow the nearest centreline point
            n = len(self.track)
            win = (self._idx + np.arange(-5, 60)) % n
            j = int(np.argmin(np.hypot(self.track[win, 0] - self.x, self.track[win, 1] - self.y))) - 5
            self._idx = (self._idx + j) % n
            self._progress += j
        return self._deliver_delayed_frame(self._render_stream())

    def _follow_road(self) -> None:
        """Lap progress on the class mat, where another stretch of road is always close: only the 15 cm of centre
        line before and after the last position count, so a shortcut over a kerb does not."""
        d = np.hypot(self.track[:, 0] - self.x, self.track[:, 1] - self.y)
        win = (self._idx + np.arange(-15, 16)) % len(d)
        j = int(np.argmin(d[win]))
        self.lost = bool(d.min() < d[win[j]] - 0.03)      # closer to another stretch of road
        if d[win[j]] < 0.11:
            self._idx = int(win[j])
            self._progress += j - 15

    lost = False

    @property
    def truth(self):
        t = dict(speed=self.speed, yaw_rate=self.yaw_rate, steer_deg=math.degrees(self.steer),
                 x=self.x, y=self.y, theta=self.theta, collided=self.collided)
        if self.track is not None:
            # Check all 4 corners of the real 7.0 x 3.0 cm chassis, not just center point.
            c, s = math.cos(self.theta), math.sin(self.theta)
            hl, hw = 0.5 * CAR_LENGTH_M, 0.5 * CAR_WIDTH_M
            d_center = float(np.hypot(self.track[:, 0] - self.x, self.track[:, 1] - self.y).min())
            max_corner_off = d_center
            for lx, ly in ((hl, -hw), (hl, hw), (-hl, -hw), (-hl, hw)):
                cx_w = self.x + lx * c - ly * s
                cy_w = self.y + lx * s + ly * c
                dc = float(np.hypot(self.track[:, 0] - cx_w, self.track[:, 1] - cy_w).min())
                if dc > max_corner_off:
                    max_corner_off = dc
            t["track_offset_m"] = d_center
            t["on_track"] = bool(max_corner_off < self.track_w / 2)
            if self.road is not None:                     # real shape of the road, and not the wrong stretch
                t["on_track"] = not self.lost and all(
                    self.road[int(np.clip((self.y + lx * s + ly * c) * self.ppm, 0, self.road.shape[0] - 1)),
                              int(np.clip((self.x + lx * c - ly * s) * self.ppm, 0, self.road.shape[1] - 1))]
                    for lx in (-hl, hl) for ly in (-hw, hw))
            t["laps"] = self._progress / len(self.track)
        elif self.mat is not None:                       # "on track" = the whole chassis is on the mat
            c, s = abs(math.cos(self.theta)), abs(math.sin(self.theta))
            ex = 0.5 * (CAR_LENGTH_M * c + CAR_WIDTH_M * s)
            ey = 0.5 * (CAR_LENGTH_M * s + CAR_WIDTH_M * c)
            x0, y0, x1, y1 = self.mat
            t["on_track"] = bool(x0 + ex < self.x < x1 - ex and y0 + ey < self.y < y1 - ey)
        return t

    # ------------------------------ rendering --------------------------------
    def _cam_world_xy(self) -> tuple[float, float]:
        """World (x, y) of the roof camera lens (2.0 cm behind front bumper)."""
        return self.x + CAM_OFFSET_FWD * math.cos(self.theta), self.y + CAM_OFFSET_FWD * math.sin(self.theta)

    def _cam(self, p):
        """Ground point (world) -> (lateral right, depth) in the camera frame."""
        cam_x, cam_y = self._cam_world_xy()
        dx, dy = p[0] - cam_x, p[1] - cam_y
        c, s = math.cos(self.theta), math.sin(self.theta)
        return (dx * s - dy * c), (dx * c + dy * s)

    def _quad(self, img, p1, p2, height, color, base=0.0, f_cur=F_PX, cy_cur=CY):
        (x1, z1), (x2, z2) = self._cam(p1), self._cam(p2)
        zn = 0.04
        if z1 < zn and z2 < zn:
            return
        if z1 < zn:
            k = (zn - z1) / (z2 - z1); x1, z1 = x1 + k * (x2 - x1), zn
        if z2 < zn:
            k = (zn - z2) / (z1 - z2); x2, z2 = x2 + k * (x1 - x2), zn
        u1, u2 = CX + f_cur * x1 / z1, CX + f_cur * x2 / z2
        b1, b2 = cy_cur + f_cur * (CAM_HEIGHT_M - base) / z1, cy_cur + f_cur * (CAM_HEIGHT_M - base) / z2
        t1, t2 = cy_cur + f_cur * (CAM_HEIGHT_M - height) / z1, cy_cur + f_cur * (CAM_HEIGHT_M - height) / z2
        pts = np.clip(np.array([[u1, b1], [u2, b2], [u2, t2], [u1, t1]]), -20000, 20000)
        cv2.fillConvexPoly(img, pts.astype(np.int32), color, cv2.LINE_AA)

    def _chassis_pitch_rad(self) -> float:
        vs = self.vehicle_state
        if not vs or self.stream_degrade <= 0.0:
            return 0.0
        qx, qy, qz, qw = vs["rotation"]
        fwd_y = float(np.clip(2.0 * (qy * qz - qw * qx), -0.15, 0.15))
        return math.asin(fwd_y)

    def _render_mat(self) -> np.ndarray:
        """Class mat through the real lens: each pixel looks up the floor point (or the wall) that it sees."""
        pitch, f, top = self._chassis_pitch_rad(), self._f_render, self._floor_top      # (the walls ignore the roll)
        img = np.full((H, W, 3), (205, 200, 195), np.uint8)
        for _, p1, p2, col in sorted(((self._cam((a + b) / 2)[1], a, b, col) for a, b, col in self.panels), key=lambda it: -it[0]):
            self._quad(img, p1, p2, WALL_H, col, f_cur=f, cy_cur=CY + f * (pitch - self.camera_lean[0]))
        img = cv2.remap(img, *self._dist_maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        down = self._floor_down - np.float32(pitch)                           # nose up: looks less down
        ahead = CAM_HEIGHT_M / np.maximum(down, 1e-3)
        right = self._ray_x[top:] * ahead
        (cam_x, cam_y), c, s = map(float, self._cam_world_xy()), math.cos(self.theta), math.sin(self.theta)
        x = (cam_x + ahead * c + right * s) * self.ppm
        y = (cam_y + ahead * s - right * c) * self.ppm
        floor = np.zeros((H - top, W, 3), np.float32)
        for i, k, band, weight in self._mip_bands:
            part = cv2.remap(self.mips[i], (x[band] + 0.5) / k - 0.5, (y[band] + 0.5) / k - 0.5, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
            floor[band] += part * weight
        seen = (down > 0.004) & (x >= 0) & (y >= 0) & (x < self.tex.shape[1]) & (y < self.tex.shape[0])
        cv2.copyTo(floor.astype(np.uint8), seen.astype(np.uint8), img[top:])
        return img

    def render(self):
        img = self._render_world() if self.road is None else self._render_mat()
        img = cv2.GaussianBlur(img, (3, 3), 0)
        pos, neg = self._noise[int(self.rng.integers(len(self._noise)))]
        return cv2.subtract(cv2.add(img, pos), neg)

    def _render_world(self) -> np.ndarray:
        f_cur = self._f_render
        pitch = self._chassis_pitch_rad()
        cy_cur = float(np.clip(CY + f_cur * pitch, H * 0.25, H * 0.80))

        img = np.full((H, W, 3), (205, 200, 195), np.uint8)             # ceiling / background
        # floor: texture -> image homography from 4 ground points (from roof camera lens)
        cam_x, cam_y = self._cam_world_xy()
        c, s = math.cos(self.theta), math.sin(self.theta)
        src, dst = [], []
        for z, xr in ((0.05, -0.2), (0.05, 0.2), (4.0, 3.0), (4.0, -3.0)):
            wx = cam_x + z * c + xr * s
            wy = cam_y + z * s - xr * c
            src.append([wx * self.ppm, wy * self.ppm])
            dst.append([CX + f_cur * xr / z, cy_cur + f_cur * CAM_HEIGHT_M / z])
        Hm = cv2.getPerspectiveTransform(np.float32(src), np.float32(dst))
        hi = cv2.warpPerspective(self.tex, Hm, (W, H), flags=cv2.INTER_LINEAR)
        lo = cv2.warpPerspective(self.tex_lo, Hm @ np.diag([8.0, 8.0, 1.0]), (W, H), flags=cv2.INTER_LINEAR)
        h0 = int(np.clip(round(cy_cur) + 1, 1, H - 1))
        rows = np.arange(H - h0, dtype=np.float32) + 1.0                 # pixels below the horizon
        a = np.clip((rows - 12) / 50, 0, 1)[:, None, None]               # far = low-resolution texture
        img[h0:] = hi[h0:]
        nb = min(62, H - h0)                                             # rows where the two textures mix
        if nb > 0:
            img[h0:h0 + nb] = (hi[h0:h0 + nb] * a[:nb] + lo[h0:h0 + nb] * (1 - a[:nb])).astype(np.uint8)

        # walls and poles, from farthest to nearest
        items = []
        for p1, p2, col in self.panels:
            items.append((self._cam((p1 + p2) / 2)[1], p1, p2, WALL_H, col, 0.0))
        right = np.array([s, -c])
        for p in self.poles:
            zc = self._cam(p)[1]
            body, mark = ((126, 126, 123), (104, 104, 102)) if self.camo else ((150, 150, 150), (95, 95, 95))
            items.append((zc, p - right * POLE_R, p + right * POLE_R, POLE_H, body, 0.0))
            for hb in (0.03, 0.07, 0.12, 0.18, 0.26, 0.36, 0.50):          # marks, so the pole has texture
                for side in (-1, 1):
                    items.append((zc - 1e-3, p + right * POLE_R * side * 0.15, p + right * POLE_R * side * 0.85,
                                  hb + 0.012, mark, hb))
            if not self.camo and self.mat is None:                     # (objects on the recorded desk have no black foot)
                items.append((zc - 2e-3, p - right * (POLE_R + .004), p + right * (POLE_R + .004), 0.025, (25, 25, 25), 0.0))
        for p1, p2, base_m, top_m in self.overhangs:
            zc = self._cam(0.5 * (p1 + p2))[1]
            items.append((zc, p1, p2, top_m, (48, 48, 52), base_m))
            # Thin highlight stripe along the overhang so optical flow can track it.
            items.append((zc - 1e-3, p1, p2, top_m - 0.008, (92, 92, 98), top_m - 0.016))
        for _, p1, p2, hgt, col, base in sorted(items, key=lambda it: -it[0]):
            self._quad(img, p1, p2, hgt, col, base, f_cur=f_cur, cy_cur=cy_cur)

        if self._dist_maps is not None:
            img = cv2.remap(img, self._dist_maps[0], self._dist_maps[1], cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        return img

    def _render_stream(self) -> np.ndarray:
        """Apply cheap-WiFi-RTSP stream degradations (motion blur, softness, exposure, JPEG, drops)."""
        if self.stream_degrade > 0.0 and self._last_stream_frame is not None:
            if self._stream_rng.random() < 0.03 * self.stream_degrade:
                return self._last_stream_frame.copy()

        img = self.render()
        sd = self.stream_degrade
        if sd <= 0.0:
            self._last_stream_frame = img
            return img

        # Directional motion blur proportional to yaw rate & speed (as seen in real turns).
        blur_px = int(round((abs(self.yaw_rate) * F_PX * 0.014 + abs(self.speed) * 4.0) * sd))
        if blur_px >= 2:
            k = min(blur_px | 1, 25)
            img = cv2.blur(img, (k, 1))

        # Cheap sensor softness (low optical resolution upscaled to 960x540).
        scale = float(np.clip(1.0 - 0.40 * sd, 0.35, 1.0))
        if scale < 0.98:
            img = cv2.resize(img, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)

        # Auto-exposure slow drift + mild radial vignetting.
        self._exp_gain = float(np.clip(
            0.94 * self._exp_gain + 0.06 + self._stream_rng.normal(0.0, 0.022 * sd),
            0.74, 1.26,
        ))
        img = cv2.multiply(img, self._vignette, scale=self._exp_gain, dtype=cv2.CV_8U)

        # Low-bitrate DCT macroblocking + 4:2:0 chroma smudge.
        jpeg_q = int(np.clip(round(85 - 52 * sd), 15, 95))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
        if ok:
            decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if decoded is not None:
                img = decoded

        # H.264 skip blocks: what changes too little is not sent again. On a plain floor the grain
        # freezes on screen although the car moves, which blinds the optical flow, as on the real car.
        last = self._last_stream_frame
        if last is not None:
            diff = cv2.resize(cv2.cvtColor(cv2.absdiff(img, last), cv2.COLOR_BGR2GRAY).astype(np.float32),
                              (W // CODEC_BLOCK_PX, H // CODEC_BLOCK_PX), interpolation=cv2.INTER_AREA)
            skip = cv2.resize((diff < CODEC_SKIP_DIFF * sd).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            cv2.copyTo(last, skip, img)

        self._last_stream_frame = img
        return img


WORLDS = ("lab", "track", "suzuka", "monaco", "tapis", *BOARDS, "desk")


def export_maps(
    out_dir: str | Path,
    worlds: tuple[str, ...] = WORLDS,
    seed: int = 0,
    camo: bool = False,
    engine_dir: str | Path | None = None,
) -> list[tuple[str, Path, Path]]:
    exported = []
    for world in worlds:
        sim = CarSim(world, seed=seed, camo=camo, init_physics=False)
        bp = sim.to_blueprint(for_playground=True)
        bp_path, scene_path = export_playground_map(world, out_dir, bp, engine_dir=engine_dir)
        exported.append((world, bp_path, scene_path))
    return exported


def add_camera_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--latency-ms", type=float, default=DEFAULT_LATENCY_MS, help="RTSP video latency in ms (0 = none)")
    ap.add_argument("--latency-jitter-ms", type=float, default=DEFAULT_LATENCY_JITTER_MS, help="RTSP latency jitter +/- ms (0 = fixed)")
    ap.add_argument("--fisheye", type=float, default=DEFAULT_FISHEYE, help="fisheye barrel distortion strength 0..1")
    ap.add_argument("--stream-degrade", type=float, default=DEFAULT_STREAM_DEGRADE, help="cheap RTSP stream degradation 0..1.5")
    ap.add_argument("--actuator-realism", type=float, default=DEFAULT_ACTUATOR_REALISM, help="RC trim/backlash/deadzone/battery/UDP-drop strength 0..1.5")
    ap.add_argument("--visual-realism", type=float, default=DEFAULT_VISUAL_REALISM, help="floor seams/glare/shadows/overhangs strength 0..1.5")
    ap.add_argument("--steer-trim-deg", type=float, default=None, help="override constant steering trim bias (deg)")
    ap.add_argument("--speed-scale", type=float, default=None, help="override motor/battery speed scale factor")
    ap.add_argument("--clean", action="store_true", help="disable latency, jitter, fisheye, stream, actuator and visual impairments")


def camera_kwargs(args: argparse.Namespace) -> dict:
    if args.clean:
        return dict(
            latency_ms=0.0,
            latency_jitter_ms=0.0,
            fisheye=0.0,
            stream_degrade=0.0,
            actuator_realism=0.0,
            visual_realism=0.0,
        )
    return dict(
        latency_ms=args.latency_ms,
        latency_jitter_ms=args.latency_jitter_ms,
        fisheye=args.fisheye,
        stream_degrade=args.stream_degrade,
        actuator_realism=args.actuator_realism,
        visual_realism=args.visual_realism,
        steer_trim_deg=args.steer_trim_deg,
        speed_scale=args.speed_scale,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", choices=list(WORLDS), default="lab")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--camo", action="store_true", help="floor-coloured poles")
    ap.add_argument("--perception", action="store_true", help="show the perception.py overlay")
    ap.add_argument("--engine", help="path to fps-physics directory (defaults to FPS_PHYSICS_DIR or built-in path)")
    ap.add_argument("--export-maps", metavar="DIR", help="export all worlds (.blueprint.json + .scene.json) for playground.exe and exit")
    add_camera_args(ap)
    args = ap.parse_args()
    if args.export_maps:
        for world, bp_path, scene_path in export_maps(args.export_maps, seed=args.seed, camo=args.camo, engine_dir=args.engine):
            print(f"{world:8s} -> {bp_path}  |  {scene_path}")
        return
    with CarSim(args.world, seed=args.seed, camo=args.camo, engine_dir=args.engine, **camera_kwargs(args)) as sim:
        steer, thr = 128, 128
        if args.perception:
            from perception import CameraUndistorter, FloorDetector, MotionEstimator, ObstacleFusion, StateFilter, draw_overlay
            undistort = CameraUndistorter(sim.fisheye, sim.calib)
            floor, motion, filt, fuse = FloorDetector(), MotionEstimator(), StateFilter(1 / sim.dt), ObstacleFusion()
        while True:
            frame = sim.step(steer, thr)
            if args.perception:
                frame = undistort(frame)
                mask, boundary = floor(frame)
                a, w, _, tracks = motion(frame, mask)
                mask, boundary = fuse(mask, boundary, motion.obstacles)
                frame = draw_overlay(frame, mask, boundary, filt.update(a, w), tracks, a is not None, fuse.points)
            t = sim.truth
            cv2.putText(frame, f"TRUE v={t['speed']:+.2f} m/s steer={t['steer_deg']:+.0f} deg"
                        + (" COLLISION" if t["collided"] else ""), (10, H - 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("simulator - A/D W/S C SPACE X Q", frame)
            k = cv2.waitKey(int(sim.dt * 1000)) & 0xFF
            if k in (27, ord("q")): break
            elif k == ord("a"): steer = max(0x40, steer - 4)
            elif k == ord("d"): steer = min(0xC0, steer + 4)
            elif k == ord("c"): steer = 128
            elif k == ord("w"): thr = 0x8A
            elif k == ord("s"): thr = 0x76
            elif k == ord(" "): thr = 128
            elif k == ord("x"): steer, thr = 128, 128


if __name__ == "__main__":
    main()
