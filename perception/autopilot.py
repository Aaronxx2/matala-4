"""
Autonomous driving from perception alone (no ground truth).

Principle ("tentacles"): try a set of steering angles. Each one is a circular
arc on the floor (a quarter turn at most, then straight on). Project the arc into the image and measure how far it stays
inside the drivable floor (accounting for the car width). Take the longest
arc, penalising abrupt steering changes. If nothing is free, or if the car
does not move while throttle is applied (estimated speed ~ 0), brake, and if still
blocked back straight out until an arc is free, then go again slowly
(reversing with a turn if that was not enough).

Speed: the length of the chosen arc is the free distance to the edge. The
target speed is the highest one that keeps the time-to-edge above T_EDGE and
the lateral acceleration below A_LAT_MAX: flat out on a straight, slower
before and inside a bend.

Test in the simulator:
    python autopilot.py --world track --seconds 60 --out auto_track.mp4
    python autopilot.py --world lab   --seconds 60 --out auto_lab.mp4
    python autopilot.py --world suzuka --laps 1 --seconds 200 --stop-distance 0.10 --out auto_suzuka.mp4 --map suzuka_lap.png
"""
from __future__ import annotations

import argparse
from collections import deque
import csv
from datetime import datetime
import json
import math

import cv2
import numpy as np

from perception import (CAM_HEIGHT_M, CAM_TO_FRONT_M, CX, CY, F_PX, H, MAX_STEER_DEG, W, WHEELBASE_M,
                        CameraUndistorter, FloorDetector, MotionEstimator, ObstacleFusion,
                        StateFilter, draw_lane_and_controls, draw_overlay, lane_centerline,
                        load_calib_flat, open_writer, timestamped_path)

HALF_WIDTH_M = 0.036                      # car half-width (1.5 cm) + safety margin for fast/wide driving
WIDE_WIDTH_M = 0.068                      # soft clearance margin (prefers staying away from edges/poles)
NARROW_HALF_WIDTH_M = 0.023               # tight footprint (1.5 cm + 8 mm) auto-engaged in narrow lanes (< 14 cm)
NARROW_WIDE_WIDTH_M = 0.042               # soft centering band inside narrow 10-12 cm lanes
LOOK_M = 1.6                              # max arc length
NEAR_M = CAM_HEIGHT_M * F_PX / (H - CY)   # closer than this: below the bottom of the image
THR_STOP, THR_BACK = 128, 104             # -24 measured -> -0.18 m/s reverse
V_MAX, V_MIN = 1.2, 0.18                  # m/s (capped by T_EDGE & A_LAT_MAX on curves)
T_EDGE = 0.62                             # s, minimum time before reaching the edge
A_LAT_MAX = 1.80                          # m/s^2, lateral acceleration limit in bends
MPS_PER_THROTTLE_UNIT = 0.020             # measured speed gained per throttle byte unit above deadzone
THROTTLE_DEADZONE = 15.0                  # measured motor deadzone (bytes around 128)
# Steering angles tried, fine around 0: with a 4 cm wheelbase, 2 deg is already a 1.15 m radius bend,
# so a uniform 2 deg grid makes the car hop from one candidate to the next and weave.
_CAND_POS = [0.5, 1.0, 1.5, 2.0, 2.75, 3.5, 4.5, 5.5, 7.0, 8.5, 10.0, 12.0, 14.0, 16.0, 18.0, 21.0, 24.0]
CANDIDATES_DEG = np.array([-d for d in reversed(_CAND_POS)] + [0.0] + _CAND_POS)
PLATEAU_M = 0.03                          # arcs scoring within about this of the best one are averaged
PARTIAL_PEN_M = 0.06                      # partial turns / S-curves must gain at least this over a plain arc
STOP_M = 0.11                             # less free distance than this: stop
REVERSE_S = 0.40                          # max single blind reverse pulse (s, ~7 cm at -0.18 m/s)
REVERSE_KNOWN_M = 0.09                    # longest reverse over ground the car has just driven on (m, ~50 deg of turn)
REVERSE_AGAIN_M = 0.14                    # same, when the previous reverse was not enough to get out
REVERSE_KNOWN_S = 1.10                    # ... and its time limit (s)
SAME_SPOT_M = 0.25                        # still the same manoeuvre until this much forward travel (m)
REVERSE_MIN_S = 0.16                      # min reverse pulse before early-exit check (s)
S = np.arange(0.05, LOOK_M, 0.03)         # arc lengths tested
S_NARROW = np.arange(0.04, 0.65, 0.01)    # 1 cm step in narrow lanes so thin (~1.3 cm) curbs are never skipped
BEARINGS_DEG = np.arange(-44, 45, 1.0)    # directions tested by the disparity planner (>0 = right, fits HFOV 93.84 deg)

# Vehicle dynamics calibrated against the 1:67.5 Froude Rust engine (for Smith predictor)
PRED_STEER_RATE_DEG = 550.0               # deg/s (~9.6 rad/s)
PRED_K_ACC = 3.5                          # 1/s, ESC speed-tracking gain
PRED_BRAKE_TAU = 0.16                     # s, deceleration time constant
PRED_SCRUB = 0.18                         # cornering speed loss at full lock (circles measured at +24: -12 % / -3 %)
PRED_UNDERSTEER = 0.045                   # s^2/m^2, understeer gradient

# Motion observer: the commands drive the model, the (late, noisy) optical flow only corrects it
OBS_K_V, OBS_K_V_YAW = 0.35, 0.15         # correction of the speed from the flow / from the yaw rate in a bend
OBS_K_GAIN = 0.05                         # slow learning of the battery / motor gain
OBS_K_STEER, OBS_K_TRIM = 0.20, 0.02      # correction of the steering angle, slow learning of its trim
OBS_GAIN_RANGE = (0.80, 1.25)             # a low gain raises the throttle: stay within the battery range
OBS_LOW_FRAMES = 10                       # a flow far below the model is believed once it lasts this long (images)
OBS_TRIM_MAX_DEG = 5.0
LEFT_LOCK_DEG, RIGHT_LOCK_DEG = 21.8, 27.3  # measured steering locks (byte 0x40 / 0xC0)

# Local persistent obstacle memory (tracks narrow obstacles through the near/side camera blind spot)
OBS_NOTCH_PX = 101                        # narrower than this (of 960 px) = narrow obstacle, not a bend
OBS_EDGE_PX = 20                          # notches touching image border are road edges, not obstacles
OBS_NOTCH_ROWS = 8.0                      # minimum notch depth (rows)
OBS_MEM_TTL_S = 0.75                      # max persistence once out of sight
OBS_CLEAR_BEHIND_M = -0.07                # keep avoiding until obstacle is behind rear bumper (5 cm + margin)


def arc_points(delta_deg, offset=0.0, max_turn_rad=math.pi / 2, s_grid=S):
    """Points (lateral right, depth) along the path for a steering angle (>0 = left).

    The path is a circular arc for at most `max_turn_rad`, then a straight line:
    "turn, then carry on". `offset` shifts the path sideways to the right, to test
    the car's edges."""
    k = math.tan(math.radians(delta_deg)) / WHEELBASE_M
    theta = np.clip(k * s_grid, -max_turn_rad, max_turn_rad)      # heading along the path
    if abs(k) < 1e-6:
        left, z = np.zeros_like(s_grid), s_grid.copy()
    else:
        extra = s_grid - np.abs(theta / k)                        # distance driven after the turn
        left = (1 - np.cos(theta)) / k + extra * np.sin(theta)
        z = np.sin(theta) / k + extra * np.cos(theta)
    left = left - offset * np.cos(theta)
    z = z + offset * np.sin(theta)
    return -left, z


def scurve_points(delta_deg, turn_rad, offset=0.0, s_grid=S):
    """Symmetric S-curve (turn `turn_rad`, then counter-turn back to heading 0, then straight).

    Produces clean lane-change / obstacle-dodge trajectories that end parallel to the road."""
    k = math.tan(math.radians(delta_deg)) / WHEELBASE_M
    if abs(k) < 1e-6:
        return np.full_like(s_grid, offset), s_grid.copy()
    s1 = turn_rad / abs(k)
    th1 = math.copysign(turn_rad, k)
    L1 = (1.0 - math.cos(th1)) / k
    Z1 = math.sin(th1) / k

    theta = np.zeros_like(s_grid)
    left = np.empty_like(s_grid)
    z = np.empty_like(s_grid)

    m1 = s_grid <= s1
    m2 = (s_grid > s1) & (s_grid <= 2.0 * s1)
    m3 = s_grid > 2.0 * s1

    th_a = k * s_grid[m1]
    theta[m1] = th_a
    left[m1] = (1.0 - np.cos(th_a)) / k
    z[m1] = np.sin(th_a) / k

    th_b = th1 - k * (s_grid[m2] - s1)
    theta[m2] = th_b
    left[m2] = (1.0 - 2.0 * math.cos(th1) + np.cos(th_b)) / k
    z[m2] = (2.0 * math.sin(th1) - np.sin(th_b)) / k

    left[m3] = 2.0 * L1
    z[m3] = 2.0 * Z1 + (s_grid[m3] - 2.0 * s1)

    left = left - offset * np.cos(theta)
    z = z + offset * np.sin(theta)
    return -left, z


def _precompute_arcs(offsets=(-HALF_WIDTH_M, 0.0, HALF_WIDTH_M)):
    """Precompute local (left, z) grids for all (candidate_idx, offset_idx, s_idx)."""
    left = np.empty((len(CANDIDATES_DEG), len(offsets), len(S)), np.float32)
    z = np.empty_like(left)
    for i, d in enumerate(CANDIDATES_DEG):
        for j, off in enumerate(offsets):
            xr, zi = arc_points(float(d), off)
            left[i, j] = -xr
            z[i, j] = zi
    return left, z


def _precompute_maneuvers():
    """Richer trajectory library for _plan_arcs:
    1) standard 90-deg arcs (CANDIDATES_DEG) for corners & hairpins,
    2) partial-turn-then-straight arcs (30 deg, 55 deg) for corner exits & gentle bends,
    3) symmetric S-curves (35 deg, 55 deg) for lane-centering & dodging poles without hitting edges."""
    specs: list[tuple[str, float, float]] = [("arc", float(d), math.pi / 2) for d in CANDIDATES_DEG]
    for max_deg in (30.0, 55.0):
        for d in (-24.0, -18.0, -12.0, -8.0, 8.0, 12.0, 18.0, 24.0):
            specs.append(("arc", d, math.radians(max_deg)))
    for d in (-24.0, -20.0, -16.0, 16.0, 20.0, 24.0):
        specs.append(("arc", d, math.radians(150.0)))
    for turn_deg in (35.0, 55.0):
        for d in (-24.0, -18.0, -12.0, 12.0, 18.0, 24.0):
            specs.append(("scurve", d, math.radians(turn_deg)))

    degs = np.array([sp[1] for sp in specs], np.float32)
    is_scurve = np.array([sp[0] == "scurve" for sp in specs], bool)
    # Prefer steady arcs over S-curves unless the S-curve gains meaningful clearance (e.g. pole dodge).
    complexity_pen = np.where(is_scurve, 0.12, 0.0).astype(np.float32)
    complexity_pen[len(CANDIDATES_DEG):] += PARTIAL_PEN_M
    offs_strict = (-HALF_WIDTH_M, 0.0, HALF_WIDTH_M)
    offs_wide = (-WIDE_WIDTH_M, WIDE_WIDTH_M)
    offs_narrow = (-NARROW_HALF_WIDTH_M, 0.0, NARROW_HALF_WIDTH_M)
    offs_narrow_wide = (-NARROW_WIDE_WIDTH_M, NARROW_WIDE_WIDTH_M)
    strict_l = np.empty((len(specs), len(offs_strict), len(S)), np.float32)
    strict_z = np.empty_like(strict_l)
    wide_l = np.empty((len(specs), len(offs_wide), len(S)), np.float32)
    wide_z = np.empty_like(wide_l)
    narrow_l = np.empty((len(specs), len(offs_narrow), len(S_NARROW)), np.float32)
    narrow_z = np.empty_like(narrow_l)
    nwide_l = np.empty((len(specs), len(offs_narrow_wide), len(S_NARROW)), np.float32)
    nwide_z = np.empty_like(nwide_l)
    for i, (kind, d, ang) in enumerate(specs):
        fn = (lambda off, sg=S, d=d, ang=ang: arc_points(d, off, ang, sg)) if kind == "arc" else (
            lambda off, sg=S, d=d, ang=ang: scurve_points(d, ang, off, sg)
        )
        for j, off in enumerate(offs_strict):
            xr, zi = fn(off, S)
            strict_l[i, j], strict_z[i, j] = -xr, zi
        for j, off in enumerate(offs_wide):
            xr, zi = fn(off, S)
            wide_l[i, j], wide_z[i, j] = -xr, zi
        for j, off in enumerate(offs_narrow):
            xr, zi = fn(off, S_NARROW)
            narrow_l[i, j], narrow_z[i, j] = -xr, zi
        for j, off in enumerate(offs_narrow_wide):
            xr, zi = fn(off, S_NARROW)
            nwide_l[i, j], nwide_z[i, j] = -xr, zi
    return degs, is_scurve, complexity_pen, strict_l, strict_z, wide_l, wide_z, narrow_l, narrow_z, nwide_l, nwide_z


_CAND_CELL = np.gradient(CANDIDATES_DEG)      # width of each candidate's cell (the grid is not uniform)
_ARC_LEFT, _ARC_Z = _precompute_arcs()
(_PLAN_DEGS, _PLAN_IS_SCURVE, _PLAN_COMP_PEN,
 _PLAN_LEFT, _PLAN_Z, _PLAN_WIDE_LEFT, _PLAN_WIDE_Z,
 _PLAN_NARROW_LEFT, _PLAN_NARROW_Z, _PLAN_NWIDE_LEFT, _PLAN_NWIDE_Z) = _precompute_maneuvers()


def _side_exit_info(boundary):
    """Border boundary heights and side-openness continuation bonuses for lateral FOV exits."""
    edge_left_bnd = float(np.percentile(boundary[:60], 70))
    edge_right_bnd = float(np.percentile(boundary[-60:], 70))
    l_z = np.minimum(CAM_HEIGHT_M * F_PX / np.maximum(boundary[: W // 3] - CY, 1.0), LOOK_M)
    r_z = np.minimum(CAM_HEIGHT_M * F_PX / np.maximum(boundary[2 * W // 3 :] - CY, 1.0), LOOK_M)
    side_bonus_l = float(np.clip(0.55 * float(np.median(l_z)), 0.0, 0.45))
    side_bonus_r = float(np.clip(0.55 * float(np.median(r_z)), 0.0, 0.45))
    return edge_left_bnd, edge_right_bnd, side_bonus_l, side_bonus_r


def _free_lengths_grid(boundary, arc_left, arc_z, pose=(0.0, 0.0, 0.0), s_grid=S):
    x0, z0, th = pose
    # Evaluate front bumper position (CAM_TO_FRONT_M ahead of lens along car heading).
    az = arc_z + CAM_TO_FRONT_M
    if abs(x0) < 1e-6 and abs(z0) < 1e-6 and abs(th) < 1e-6:
        xr = -arc_left
        z = az
    else:
        c, s = math.cos(th), math.sin(th)
        xr = -(x0 + arc_left * c + az * s)
        z = z0 - arc_left * s + az * c

    vis = z > NEAR_M
    z_safe = np.maximum(z, 1e-3)
    u = CX + F_PX * xr / z_safe
    row = CY + F_PX * CAM_HEIGHT_M / z_safe
    in_x = (u >= 0.0) & (u < W)
    ui = np.clip(u, 0, W - 1).astype(np.int32)

    # Points inside FOV must lie below the drivable-floor boundary; lateral FOV exits are only
    # blocked if the frame border is blocked at that row, otherwise granted a side-openness bonus.
    edge_l, edge_r, bonus_l, bonus_r = _side_exit_info(boundary)
    in_fov_hit = vis & in_x & (row <= boundary[ui] + 2.0)
    out_left = vis & (u < 0.0)
    out_right = vis & (u >= W)
    left_blk = out_left & (row <= edge_l + 3.0)
    right_blk = out_right & (row <= edge_r + 3.0)
    hard_hit = in_fov_hit | left_blk | right_blk
    soft_l = out_left & ~left_blk
    soft_r = out_right & ~right_blk

    s_max = float(s_grid[-1])
    hit_s = np.where(hard_hit.any(axis=2), s_grid[np.argmax(hard_hit, axis=2)], s_max)
    ex_l_s = np.where(soft_l.any(axis=2), s_grid[np.argmax(soft_l, axis=2)] + bonus_l, s_max)
    ex_r_s = np.where(soft_r.any(axis=2), s_grid[np.argmax(soft_r, axis=2)] + bonus_r, s_max)
    eff_s = np.minimum(hit_s, np.minimum(ex_l_s, ex_r_s))
    return np.clip(eff_s.min(axis=1), 0.0, s_max)


def free_lengths_all(boundary, pose=(0.0, 0.0, 0.0)):
    """Vectorized free distance (m) for all CANDIDATES_DEG from predicted pose (x_left, z_fwd, theta)."""
    return _free_lengths_grid(boundary, _ARC_LEFT, _ARC_Z, pose)


def free_length(boundary, delta_deg, pose=(0.0, 0.0, 0.0)):
    """Distance (m) drivable along this arc before leaving the drivable floor."""
    x0, z0, th = pose
    c, s = math.cos(th), math.sin(th)
    edge_l, edge_r, bonus_l, bonus_r = _side_exit_info(boundary)
    best = LOOK_M
    for off in (-HALF_WIDTH_M, 0.0, HALF_WIDTH_M):
        xr_loc, z_loc = arc_points(delta_deg, off)
        left_loc = -xr_loc
        az_loc = z_loc + CAM_TO_FRONT_M
        if abs(x0) < 1e-6 and abs(z0) < 1e-6 and abs(th) < 1e-6:
            xr = -left_loc
            z = az_loc
        else:
            xr = -(x0 + left_loc * c + az_loc * s)
            z = z0 - left_loc * s + az_loc * c
        vis = z > NEAR_M
        z_safe = np.maximum(z, 1e-3)
        u = CX + F_PX * xr / z_safe
        row = CY + F_PX * CAM_HEIGHT_M / z_safe
        in_x = (u >= 0.0) & (u < W)
        ui = np.clip(u, 0, W - 1).astype(np.int32)
        in_fov_hit = vis & in_x & (row <= boundary[ui] + 2.0)
        out_left = vis & (u < 0.0)
        out_right = vis & (u >= W)
        left_blk = out_left & (row <= edge_l + 3.0)
        right_blk = out_right & (row <= edge_r + 3.0)
        hard_hit = in_fov_hit | left_blk | right_blk
        soft_l = out_left & ~left_blk
        soft_r = out_right & ~right_blk
        blk = np.flatnonzero(hard_hit)
        sl = np.flatnonzero(soft_l)
        sr = np.flatnonzero(soft_r)
        hit_s = float(S[blk[0]]) if len(blk) else LOOK_M
        ex_l_s = float(S[sl[0]]) + bonus_l if len(sl) else LOOK_M
        ex_r_s = float(S[sr[0]]) + bonus_r if len(sr) else LOOK_M
        best = min(best, hit_s, ex_l_s, ex_r_s)
    return float(np.clip(best, 0.0, LOOK_M))


def commands_to_percent(steer_byte: int, v_target: float, throttle_byte: int = 128) -> tuple[float, float]:
    """Convert internal commands to Ex4 percentages:
    - Wheel: 0% = full left (0x40), 50% = straight (0x80), 100% = full right (0xC0)
    - Speed: 0% = stop, 100% = V_MAX (clamped >= 0 for forward-only display/CSV)
    """
    wheel_pct = float(np.clip((float(steer_byte) - 0x40) / (0xC0 - 0x40) * 100.0, 0.0, 100.0))
    if throttle_byte <= THR_STOP:
        speed_pct = 0.0
    else:
        speed_pct = float(np.clip(v_target / V_MAX * 100.0, 0.0, 100.0))
    return wheel_pct, speed_pct


class Autopilot:
    def __init__(
        self,
        fps=25.0,
        stop_m=STOP_M,
        planner="arcs",
        latency_ms=0.0,
        steer_trim_deg=0.0,
        mps_per_unit=MPS_PER_THROTTLE_UNIT,
        throttle_deadzone=THROTTLE_DEADZONE,
        no_reverse=False,
        left_lock_deg=LEFT_LOCK_DEG,
        right_lock_deg=RIGHT_LOCK_DEG,
        acc_rate=PRED_K_ACC,
        brake_tau=PRED_BRAKE_TAU,
        flow_speed=True,
    ):
        """`acc_rate`, `brake_tau`: motor response measured on the car (1/s, s). `flow_speed`: False when the speed read from the picture is useless (real car: 0.01-0.03 for a true 0.25 m/s): the speed then
        comes from the commands and from the yaw rate in bends, and "stuck" from `state.still`."""
        self.fps = fps
        self.stop_m = stop_m
        self.planner = planner      # "arcs" or "disparity"
        self.steer_trim_deg = float(steer_trim_deg)
        self.mps_per_unit = max(1e-3, float(mps_per_unit))
        self.throttle_deadzone = max(0.0, float(throttle_deadzone))
        self.no_reverse = bool(no_reverse)
        self.latency_s = max(0.0, float(latency_ms) / 1000.0)
        self._delay_frames = max(0, int(round(self.latency_s * fps)))
        self.left_lock_deg, self.right_lock_deg = float(left_lock_deg), float(right_lock_deg)
        self.acc_rate, self.brake_tau = float(acc_rate), max(0.02, float(brake_tau))
        self.flow_speed = bool(flow_speed)
        # Commands sent but not visible yet in the delayed image: (steer_deg, speed_mps), and their durations.
        self._cmd_hist: deque[tuple[float, float]] = deque(maxlen=max(1, self._delay_frames + 4))
        self._dt_hist: deque[float] = deque(maxlen=max(1, self._delay_frames + 4))
        # Observer: car state at the time of the image, driven by the commands that have become visible.
        self._obs_v = self._obs_d = 0.0
        self._obs_cmd_v = 0.0
        self._obs_ready = False
        self._flow_low = 0                # images in a row whose flow is far below the model
        self.speed_gain = 1.0             # learned real speed / nominal speed
        self.trim_est_deg = 0.0           # learned steering bias, on top of steer_trim_deg
        self.pred_pose = (0.0, 0.0, 0.0)  # predicted (x_left, z_fwd, theta) from delayed frame to now
        self._pred_vel = (0.0, 0.0)       # predicted current (v_mps, yaw_rate_rad_s) for obstacle propagation
        self._obs_mem: list[list[float]] = []  # [x_left, z_fwd, radius, age_frames, hits] in current car frame
        self.ranges = np.zeros(len(BEARINGS_DEG))
        self.aim_deg = 0.0          # bearing the disparity planner aims at
        self.delta = 0.0            # commanded steering (deg, >0 = left)
        self.stuck = 0              # consecutive frames without moving
        self.esc_pause_left = 0     # neutral frames before switching fwd -> rev (ESC pause)
        self.reverse_left = 0       # remaining reverse frames
        self._reverse_elapsed = 0   # frames already spent in current reverse pulse
        self._back_room = 0.0       # ground just driven on, behind the car (m): there is no rear camera
        self._reverse_m = 0.0       # distance covered by the current reverse (m)
        self._fwd_m = 1.0           # forward distance since the last recovery (m)
        self._settle_left = 0       # brief neutral settle + pre-steer frames after reverse
        self._settle_delta = 0.0    # steering angle to pre-set during post-reverse settle
        self.careful = 0            # frames left at low speed after a recovery
        self.reverse_delta = 0.0    # steering used while reversing (0 = straight back)
        self._last_thr = THR_STOP
        self._dt = 1.0 / fps
        self.frame = 0
        self.last_recovery = -10 ** 6
        self.recoveries = 0         # recoveries in a row
        self._fwd_since_rev = 10 ** 6  # forward frames driven since last recovery
        self.blocked = 0            # consecutive frames with no free arc
        self.lengths = np.zeros(len(CANDIDATES_DEG))
        self._wide_best = LOOK_M
        self._chosen_scurve = False
        self._narrow_mode = False
        self.v_target = 0.0         # m/s
        self.t_edge = float("inf")   # s, at the current estimated speed

    def _model_step(self, v, d_deg, cmd_deg, cmd_v, dt):
        """One step of the car model: steering servo and motor lag. -> (speed, steering angle)."""
        max_dd = PRED_STEER_RATE_DEG * dt
        cmd_deg = float(np.clip(cmd_deg, -self.right_lock_deg, self.left_lock_deg))
        d_deg += float(np.clip(cmd_deg - d_deg, -max_dd, max_dd))
        dn = d_deg / MAX_STEER_DEG
        vt = cmd_v * self.speed_gain * (1.0 - PRED_SCRUB * dn * dn)
        if abs(vt) >= abs(v) and vt * v >= 0.0:
            v += float(np.clip(self.acc_rate * (vt - v), -1.5, 1.5)) * dt
        else:
            v += (vt - v) * min(dt / self.brake_tau, 1.0)
        return v, d_deg

    def _observe(self, state, dropped):
        """Advance the observer to the time of the newest image, then correct it with the flow.

        The flow of an image is compared with the model at the time of that same image, so the
        latency does not turn into a phase error. The commands that are still in flight stay in
        `_cmd_hist` for the pose prediction."""
        if dropped:                       # same image again: it is simply one frame older
            return
        while self._cmd_hist and len(self._dt_hist) == len(self._cmd_hist) and (
                sum(self._dt_hist) - 0.5 * self._dt_hist[0] >= self.latency_s):
            cmd_deg, cmd_v = self._cmd_hist.popleft()
            self._obs_v, self._obs_d = self._model_step(self._obs_v, self._obs_d, cmd_deg, cmd_v, self._dt_hist.popleft())
            self._obs_cmd_v = cmd_v
            self._obs_ready = True
        if not (self._obs_ready and state.measured):
            return
        v, d = self._obs_v, self._obs_d
        bend = abs(math.tan(math.radians(d))) / (WHEELBASE_M * (1.0 + PRED_UNDERSTEER * v * v))
        e_v, k_v = None, 0.0
        if state.v_meas is not None and self.flow_speed:
            # Blur and blocks skipped by the codec only ever pull the flow towards 0 (above 1.2 m/s it reads
            # 10-50 % of the real speed). Far too low = ignored, unless it lasts: then the car did slow down.
            low = v > 0.3 and state.v_meas < 0.7 * v - 0.05
            self._flow_low = self._flow_low + 1 if low else 0
            if not low or self._flow_low > OBS_LOW_FRAMES:
                e_v, k_v = state.v_meas - v, OBS_K_V
        elif state.w_meas is not None and abs(d) > 10.0 and abs(v) > 0.05 and state.w_meas * d * v > 0.0:
            e_v, k_v = math.copysign(abs(state.w_meas) / bend, v) - v, OBS_K_V_YAW    # plain floor: speed from the bend
        if e_v is not None:
            e_v = float(np.clip(e_v, -0.3, 0.3))
            self._obs_v += k_v * e_v
            if self._obs_cmd_v > 0.12 and v > 0.08:
                self.speed_gain = float(np.clip(
                    self.speed_gain + OBS_K_GAIN * (k_v / OBS_K_V) * e_v / max(self._obs_cmd_v, 0.2), *OBS_GAIN_RANGE))
        if state.w_meas is not None and v > 0.15 and e_v is not None and state.v_meas is not None:
            d_meas = math.degrees(math.atan(WHEELBASE_M * (1.0 + PRED_UNDERSTEER * v * v) * state.w_meas / v))
            e_d = float(np.clip(d_meas - d, -8.0, 8.0))
            self._obs_d += OBS_K_STEER * e_d
            if abs(d) < 12.0:
                self.trim_est_deg = float(np.clip(self.trim_est_deg + OBS_K_TRIM * e_d, -OBS_TRIM_MAX_DEG, OBS_TRIM_MAX_DEG))

    def note_applied(self, v_mps):
        """For runners that remap the throttle: speed really requested by the last command sent."""
        if self._cmd_hist:
            self._cmd_hist[-1] = (self._cmd_hist[-1][0], float(v_mps))

    def _predict_pose(self, state):
        """Smith-predictor rollout of the car pose over the RTSP latency window."""
        v, d_deg = (self._obs_v, self._obs_d) if self._obs_ready else (float(state.speed), float(state.steer_deg))
        if self._delay_frames <= 0 or not self._cmd_hist:
            w = v * math.tan(math.radians(d_deg)) / (WHEELBASE_M * (1.0 + PRED_UNDERSTEER * v * v))
            self._pred_vel = (v, w)
            return (0.0, 0.0, 0.0)
        x_left = z_fwd = th = 0.0
        w = 0.0
        dts = self._dt_hist if len(self._dt_hist) == len(self._cmd_hist) else [1.0 / self.fps] * len(self._cmd_hist)
        for (cmd_deg, cmd_v), dt in zip(self._cmd_hist, dts):
            v, d_deg = self._model_step(v, d_deg, cmd_deg, cmd_v, dt)
            w = v * math.tan(math.radians(d_deg)) / (WHEELBASE_M * (1.0 + PRED_UNDERSTEER * v * v))
            th_mid = th + 0.5 * w * dt
            x_left += v * math.sin(th_mid) * dt
            z_fwd += v * math.cos(th_mid) * dt
            th += w * dt
        self._pred_vel = (v, w)
        return (x_left, z_fwd, th)

    @staticmethod
    def _floor_beyond(seen, c0: int, c1: int, b: np.ndarray) -> bool:
        """True if floor is visible 5..25 cm behind a notch base (flat stain/shadow, not a 3D obstacle)."""
        if seen is None:
            return False
        base = float(np.median(b[c0:c1]))
        if base <= CY + 1.0:
            return False
        z = F_PX * CAM_HEIGHT_M / (base - CY)
        r_far = max(0, int(CY + F_PX * CAM_HEIGHT_M / (z + 0.25)))
        r_near = min(H, int(CY + F_PX * CAM_HEIGHT_M / (z + 0.05)))
        if r_near <= r_far:
            return False
        region = seen[r_far:r_near, c0:c1]
        return region.size > 0 and float((region > 0).mean()) > 0.5

    def _update_obstacles(self, b: np.ndarray, seen, dropped: bool) -> None:
        """Propagate remembered obstacles in the current car frame and fuse new verified notches."""
        dt = self._dt
        v_now, w_now = self._pred_vel
        dth = w_now * dt
        dx_l = v_now * math.sin(0.5 * dth) * dt
        dz_f = v_now * math.cos(0.5 * dth) * dt
        c_step, s_step = math.cos(dth), math.sin(dth)
        max_age = OBS_MEM_TTL_S * self.fps

        kept: list[list[float]] = []
        for ox, oz, rad, age, hits in self._obs_mem:
            dl = ox - dx_l
            dz = oz - dz_f
            nx = dl * c_step - dz * s_step
            nz = dl * s_step + dz * c_step
            age += 1.0
            if age <= max_age and OBS_CLEAR_BEHIND_M <= nz <= LOOK_M and (nx * nx + nz * nz) <= LOOK_M * LOOK_M:
                kept.append([nx, nz, rad, age, hits])
        self._obs_mem = kept
        if dropped or self.reverse_left > 0:
            return

        # Narrow notches in the smoothed boundary correspond to obstacles standing on the floor.
        k = np.ones((1, OBS_NOTCH_PX), np.uint8)
        filled = cv2.dilate(cv2.erode(b.reshape(1, -1), k), k).ravel()
        notch = (b - filled) > OBS_NOTCH_ROWS
        if not notch.any():
            return
        edges = np.flatnonzero(np.diff(np.r_[0, notch.astype(np.int8), 0]))
        x0, z0, th = self.pred_pose
        c_p, s_p = math.cos(th), math.sin(th)
        for c0, c1 in zip(edges[::2], edges[1::2]):
            if c0 <= OBS_EDGE_PX or c1 >= W - OBS_EDGE_PX or (c1 - c0) >= OBS_NOTCH_PX - 1:
                continue
            if self._floor_beyond(seen, int(c0), int(c1), b):
                continue
            base = float(np.percentile(b[c0:c1], 80))
            if base <= CY + 5.0:
                continue
            z_cam = CAM_HEIGHT_M * F_PX / (base - CY)
            if not (0.10 <= z_cam <= 1.3):
                continue
            u_mid = 0.5 * (c0 + c1 - 1)
            x_cam = -(u_mid - CX) * z_cam / F_PX
            rad = float(np.clip(0.5 * (c1 - c0) * z_cam / F_PX, 0.025, 0.045))
            # Transform from delayed camera frame into current predicted car frame.
            dl, dz = x_cam - x0, z_cam - z0
            ox = dl * c_p - dz * s_p
            oz = dl * s_p + dz * c_p
            if oz < OBS_CLEAR_BEHIND_M or oz > 1.3:
                continue
            matched = False
            for rec in self._obs_mem:
                if math.hypot(rec[0] - ox, rec[1] - oz) < 0.14:
                    rec[0] = 0.55 * rec[0] + 0.45 * ox
                    rec[1] = 0.55 * rec[1] + 0.45 * oz
                    rec[2] = min(max(rec[2], rad), 0.045)
                    rec[3] = 0.0
                    rec[4] = min(rec[4] + 1.0, 20.0)
                    matched = True
                    break
            if not matched and len(self._obs_mem) < 8:
                self._obs_mem.append([ox, oz, rad, 0.0, 1.0])

    def _nearest_mem_obstacle_m(self) -> float:
        d_min = LOOK_M
        for ox, oz, _, _, hits in self._obs_mem:
            if hits >= 2.0 and 0.02 <= oz <= 0.75 and abs(ox) < 0.22:
                d_min = min(d_min, math.hypot(ox, oz))
        return d_min

    def _speed_to_throttle(self, v_mps: float) -> int:
        if abs(v_mps) < 1e-3:
            return THR_STOP
        units = abs(v_mps) / (self.mps_per_unit * self.speed_gain) + self.throttle_deadzone
        signed = units if v_mps > 0 else -units
        return int(round(np.clip(128.0 + signed, 0, 255)))

    def _record_and_bytes(self, throttle):
        self._last_thr = int(throttle)
        d = float(throttle) - 128.0
        if abs(d) <= self.throttle_deadzone:
            cmd_v = 0.0
        else:
            cmd_v = math.copysign(max(0.0, abs(d) - self.throttle_deadzone), d) * self.mps_per_unit
        self._cmd_hist.append((self.delta, cmd_v))
        self._dt_hist.append(self._dt)
        return self._bytes(throttle)

    @staticmethod
    def _side_depths(b: np.ndarray) -> tuple[float, float]:
        """Median free floor depth (m) on the left and right thirds of the image."""
        l_z = np.minimum(CAM_HEIGHT_M * F_PX / np.maximum(b[: W // 3] - CY, 1.0), LOOK_M)
        r_z = np.minimum(CAM_HEIGHT_M * F_PX / np.maximum(b[2 * W // 3 :] - CY, 1.0), LOOK_M)
        return float(np.median(l_z)), float(np.median(r_z))

    @classmethod
    def _open_reverse_delta(cls, b: np.ndarray) -> float:
        """Choose full-lock reverse steering that swings the nose toward the wider open side."""
        l_med, r_med = cls._side_depths(b)
        # In reverse, steering right (<0) swings the nose left; steering left (>0) swings it right.
        return -24.0 if l_med >= r_med else 24.0

    def request_reverse(self, delta_deg: float, duration_s: float = 0.35) -> tuple[int, int]:
        """Cleanly start a short reverse recovery from external runners."""
        if self.no_reverse:
            self.v_target = 0.0
            return self._record_and_bytes(THR_STOP)
        again = self.frame - self.last_recovery < 6 * self.fps
        self.recoveries = self.recoveries + 1 if again else 1
        self.stuck = self.blocked = 0
        eff_dur = min(float(duration_s), REVERSE_S)
        self.reverse_left = max(1, int(round(eff_dur * self.fps)))
        self._reverse_elapsed = 0
        self._settle_left = 0
        self.reverse_delta = float(np.clip(delta_deg, -MAX_STEER_DEG, MAX_STEER_DEG))
        self.delta = self.reverse_delta
        self.v_target = 0.0
        if self._last_thr > THR_STOP:
            self.esc_pause_left = 3
            return self._record_and_bytes(THR_STOP)
        self.reverse_left = max(0, self.reverse_left - 1)
        self._reverse_elapsed = 1
        return self._record_and_bytes(THR_BACK)

    def decide(self, mask, boundary, state, seen=None, dropped=False, dt=None):
        """-> (steering byte, throttle byte). `dt`: measured time since the previous image (s)."""
        self._dt = 1.0 / self.fps if dt is None else float(np.clip(dt, 0.01, 0.2))
        # 1D opening: removes narrow dips in the boundary (floor scratches)
        b = boundary.astype(np.float32).reshape(1, -1)
        k = np.ones((1, 15), np.uint8)
        b = cv2.dilate(cv2.erode(b, k), k).ravel()

        self.frame += 1
        self._observe(state, dropped)
        self.pred_pose = self._predict_pose(state)
        if self.stuck == 0 or self.reverse_left > 0:
            self._back_room = float(np.clip(self._back_room + self._pred_vel[0] * self._dt, 0.0, 0.30))
        if self.reverse_left > 0:
            self._reverse_m += max(0.0, -self._pred_vel[0]) * self._dt
        else:
            self._reverse_m = 0.0
            if self.stuck == 0:
                self._fwd_m += max(0.0, self._pred_vel[0]) * self._dt
        self._update_obstacles(b, seen, dropped)
        plan = self._plan_disparity if self.planner == "disparity" else self._plan_arcs
        target, best_len, max_len, freest = plan(b)
        eff_stop = min(self.stop_m, 0.08) if self._narrow_mode else self.stop_m

        if self.esc_pause_left > 0:                                 # brief neutral pause before reverse (brushed ESC)
            if best_len >= eff_stop and max_len >= max(eff_stop + 0.06, 0.14):
                # Way cleared during the brake pause: cancel blind reverse and drive forward.
                self.esc_pause_left = 0
                self.reverse_left = 0
                self._reverse_elapsed = 0
            else:
                self.esc_pause_left -= 1
                self.delta = self.reverse_delta
                self.v_target = 0.0
                return self._record_and_bytes(THR_STOP)

        if self._settle_left > 0:                                   # brief post-reverse neutral + pre-steer
            self._settle_left -= 1
            self.delta = self._settle_delta
            self.v_target = 0.0
            return self._record_and_bytes(THR_STOP)

        if self.reverse_left > 0:                                   # short reverse pulse with early exit
            self.reverse_left -= 1
            self._reverse_elapsed += 1
            self.delta = self.reverse_delta
            self.v_target = 0.0
            min_back = REVERSE_MIN_S * self.fps
            # A blind pulse stays short. Over ground just driven on, go on until there is room to
            # leave: 3 cm at a time, the car stays in front of the same edge for ever.
            known = (self._back_room > 0.03 and self._reverse_m < (REVERSE_KNOWN_M if self.recoveries < 2 else REVERSE_AGAIN_M)
                     and self._reverse_elapsed < REVERSE_KNOWN_S * self.fps)
            if known and self.reverse_left == 0:
                self.reverse_left = 1
            freed_thresh = max(eff_stop + 0.06, 0.14)
            freed = max_len >= freed_thresh and self._reverse_elapsed >= min_back
            if self.reverse_left == 0 or freed:
                self.reverse_left = 0
                self._reverse_elapsed = 0
                self.careful = int(0.8 * self.fps)
                self.last_recovery = self.frame
                self._fwd_since_rev = 0
                self._fwd_m = 0.0
                self._obs_mem = [o for o in self._obs_mem if o[3] < 0.0]      # keep only what the car bumped into
                if self.reverse_delta != 0.0:
                    # Pre-steer to the opened escape side during settle so forward motion continues
                    # the turn instead of driving right back into the same edge/obstacle.
                    self._settle_delta = -self.reverse_delta
                    self._settle_left = 2
            return self._record_and_bytes(THR_BACK)

        if not dropped:
            # Don't count latency-window lag immediately after a recovery as stuck.
            just_recovered = (self.frame - self.last_recovery) <= (self._delay_frames + int(0.4 * self.fps))
            cmd_fwd = self._last_thr > THR_STOP
            # Unknown speed (plain floor) with a moving picture = not stuck.
            if not self.flow_speed:
                still, unknown = state.still is True, state.still is None
            elif state.measured:
                still = state.v_meas is not None and abs(state.v_meas) < 0.05
                unknown = state.v_meas is None and abs(state.w_meas or 0.0) < 0.15
            else:
                still, unknown = abs(state.speed) < 0.05, False
            if just_recovered or not cmd_fwd:
                self.stuck = 0
            elif not unknown:                                       # unknown: neither proof, keep the count
                self.stuck = self.stuck + 1 if still else 0
                if still and not self.flow_speed:                   # `still` already stands for 0.6 s at rest
                    self.stuck = max(self.stuck, int(0.5 * self.fps))
        # Off the drivable area (on the border line or the grass beside the track):
        # no floor is reachable from the car, so every arc is blocked and reversing
        # does not help. Once two recoveries in a row have failed, and if floor is
        # visible further away, drive slowly towards it.
        off_floor = (mask[::4, ::4] > 0).mean() < 0.02
        recent = self.frame - self.last_recovery < 6 * self.fps
        if (off_floor and seen is not None and self.reverse_left == 0 and self.stuck <= 1.5 * self.fps
                and recent and self.recoveries >= 2):
            ys, xs = np.nonzero(seen[::4, ::4])
            if len(xs) > 0.03 * seen[::4, ::4].size:
                bearing = math.degrees(math.atan((xs.mean() * 4 - CX) / F_PX))     # >0 = floor is to the right
                self.delta += 0.5 * (float(np.clip(-1.5 * bearing, -30, 30)) - self.delta)
                self.v_target = V_MIN
                self.blocked = 0
                return self._record_and_bytes(self._speed_to_throttle(V_MIN))

        self.blocked = self.blocked + 1 if best_len < eff_stop else 0
        again = self.frame - self.last_recovery < 6 * self.fps
        same_spot = again and self._fwd_m < SAME_SPOT_M
        # The wait filters out a floor lost for a few images; in the middle of a manoeuvre it is known to be an edge.
        need_rev = (
            self.blocked > ((0.20 if same_spot else 0.40) + 0.5 * self.latency_s) * self.fps
            or self.stuck > (1.20 + self.latency_s) * self.fps
        )
        if not self.no_reverse and need_rev:
            was_fwd = self._last_thr > THR_STOP
            if self.stuck > self.blocked:
                # Stopped by something the camera does not show (same colour as the floor): remember it, or
                # the car drives straight back into it. Age < 0 = remembered for 3 s more.
                self._obs_mem.append([0.0, CAM_TO_FRONT_M + 0.03, 0.045, -3.0 * self.fps, 20.0])
            self.stuck = self.blocked = 0
            self.recoveries = self.recoveries + 1 if again else 1
            if same_spot and self.reverse_delta != 0.0:
                pass  # still in the same 3-point turn: keep escape direction until nose clears the corner
            else:
                self.reverse_delta = self._open_reverse_delta(b)
            dur_s = min(0.32 if not again else 0.38, REVERSE_S)
            self.reverse_left = max(1, int(round(dur_s * self.fps)))
            self._reverse_elapsed = 0
            self.delta = self.reverse_delta
            self.v_target = 0.0
            if was_fwd:
                self.esc_pause_left = 2  # plus this frame = 3 neutral frames (~120 ms)
                return self._record_and_bytes(THR_STOP)
            self.reverse_left = max(0, self.reverse_left - 1)
            self._reverse_elapsed = 1
            return self._record_and_bytes(THR_BACK)

        self.delta += 0.70 * (target - self.delta)                  # steering smoothing (low lag)
        if self.blocked:                                            # edge right ahead: brake, keep steering to the gap
            self.v_target = 0.0
            return self._record_and_bytes(THR_STOP)
        # speed plan: stay T_EDGE away from the edge, and limit lateral acceleration
        # use the sharper of the current steering and the planned one, so the car slows
        # down as soon as a tight turn is planned, not once the wheels have caught up
        kappa = abs(math.tan(math.radians(max(abs(self.delta), abs(target))))) / WHEELBASE_M
        t_edge_plan = T_EDGE + 0.5 * self.latency_s
        speed_len = 0.68 * best_len + 0.32 * self._wide_best
        v = min(V_MAX, speed_len / t_edge_plan, math.sqrt(A_LAT_MAX / max(kappa, 1e-3)))
        if self._chosen_scurve:
            v = min(v, 0.75)
        # Moderate speed when approaching a confirmed obstacle directly ahead so evasion stays clean.
        d_obs = self._nearest_mem_obstacle_m()
        if d_obs < 0.75:
            v = min(v, max(0.50, 0.45 + 0.60 * d_obs))
        if self.careful > 0:                                        # just recovered: go slowly so tight arcs fit
            self.careful -= 1
            v = min(v, 0.35)
        if self._narrow_mode:
            v = min(v, 0.30)
            self.v_target = max(v, 0.14)
        else:
            self.v_target = max(v, V_MIN)
        self.t_edge = best_len / max(abs(state.speed), 0.05)
        self._fwd_since_rev += 1
        return self._record_and_bytes(self._speed_to_throttle(self.v_target))

    # Both planners return (steering to aim for in deg, free distance that way,
    # longest free distance anywhere, steering of the freest direction).
    def _plan_arcs(self, b):
        """Multi-maneuver tentacles: full arcs, partial-turn exits, and S-curve dodges
        with soft lateral clearance and persistent blind-spot obstacle memory."""
        raw = _free_lengths_grid(b, _PLAN_LEFT, _PLAN_Z, self.pred_pose)
        wide = np.minimum(raw, _free_lengths_grid(b, _PLAN_WIDE_LEFT, _PLAN_WIDE_Z, self.pred_pose))
        # Auto-detect narrow lanes (< ~14 cm, where wide +-6.8 cm corridor never fits ahead):
        # switch to real chassis tight footprint (+-2.3 cm / +-4.2 cm) at capped slow speed,
        # while keeping full +-3.6 cm / +-6.8 cm safety margins on wide tracks and obstacle rooms.
        self._narrow_mode = float(wide.max()) < 0.12
        if self._narrow_mode:
            raw = _free_lengths_grid(b, _PLAN_NARROW_LEFT, _PLAN_NARROW_Z, self.pred_pose, s_grid=S_NARROW)
            wide = np.minimum(raw, _free_lengths_grid(b, _PLAN_NWIDE_LEFT, _PLAN_NWIDE_Z, self.pred_pose, s_grid=S_NARROW))
        eff_stop = min(self.stop_m, 0.08) if self._narrow_mode else self.stop_m
        prox_pen = np.zeros(len(_PLAN_DEGS), np.float32)

        # Use remembered obstacles for soft clearance ahead and blind-spot protection as they pass the car.
        if self._obs_mem:
            cx_arc = _PLAN_LEFT[:, 1, :]      # (M, S) in current car frame
            cz_arc = _PLAN_Z[:, 1, :]
            for ox, oz, rad, _, hits in self._obs_mem:
                if hits < 2.0:
                    continue
                r_hard = HALF_WIDTH_M + rad
                r_soft = r_hard + 0.05
                if oz > 0.02:
                    d2 = (cx_arc - ox) ** 2 + (cz_arc - oz) ** 2
                    d_min = np.sqrt(d2.min(axis=1))
                    if oz < NEAR_M + 0.12:
                        hit = d2 < (r_hard * r_hard)
                        if hit.any():
                            first_s = np.where(hit.any(axis=1), S[np.argmax(hit, axis=1)], LOOK_M)
                            cand_raw = np.minimum(raw, first_s)
                            if cand_raw.max() > self.stop_m:
                                raw = cand_raw
                                wide = np.minimum(wide, first_s)
                    prox_pen += 0.18 * np.clip(1.0 - d_min / r_soft, 0.0, 1.0)
                else:
                    if abs(ox) < r_soft + 0.03:
                        turning_in = (_PLAN_DEGS * ox) > 0.0
                        prox_pen += np.where(turning_in, 0.25 * np.abs(_PLAN_DEGS) / MAX_STEER_DEG, 0.0)

        n_base = len(CANDIDATES_DEG)
        smooth_raw = raw.copy()
        smooth_wide = wide.copy()
        smooth_raw[:n_base] = np.convolve(np.pad(raw[:n_base], 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
        smooth_wide[:n_base] = np.convolve(np.pad(wide[:n_base], 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
        self.lengths = smooth_raw[:n_base]
        # Penalties scaled to 1:67.5 (7 cm car, 10 cm min turn radius): avoid penalizing early
        # forward turns into walls/edges, and drop centering bias whenever ahead clearance < 0.25 m.
        straight_len = float(raw[n_base // 2])
        center_w = 0.0006 if straight_len >= 0.28 else (0.0 if straight_len <= 0.22 else 0.0006 * (straight_len - 0.22) / 0.06)
        score = (0.70 * smooth_raw + 0.30 * smooth_wide - prox_pen - _PLAN_COMP_PEN
                 - 0.0012 * np.abs(_PLAN_DEGS - self.delta) - center_w * np.abs(_PLAN_DEGS))
        if raw.max() >= eff_stop:
            score = np.where(raw >= eff_stop, score, score - 2.0)
        i = int(np.argmax(score))
        self._wide_best = float(wide[i])
        self._chosen_scurve = bool(_PLAN_IS_SCURVE[i])
        freest_deg = float(_PLAN_DEGS[int(np.argmax(raw))])
        target = float(_PLAN_DEGS[i])
        if i < n_base:
            # Aim at the middle of the run of good arcs around the best one, not at its noisy maximum.
            lo = hi = i
            while lo > 0 and score[lo - 1] > score[i] - 3.0 * PLATEAU_M:
                lo -= 1
            while hi < n_base - 1 and score[hi + 1] > score[i] - 3.0 * PLATEAU_M:
                hi += 1
            wgt = np.exp((score[lo:hi + 1] - score[i]) / PLATEAU_M) * _CAND_CELL[lo:hi + 1]
            target = float((wgt * _PLAN_DEGS[lo:hi + 1]).sum() / wgt.sum())
        return target, float(raw[i]), float(raw.max()), freest_deg

    def _plan_disparity(self, b):
        """Disparity Extender (F1TENTH): turn the boundary into a range per bearing,
        widen every obstacle by half a car width, then aim at the farthest direction."""
        phi = np.radians(BEARINGS_DEG)
        cols = np.clip((CX + F_PX * np.tan(phi)).astype(int), 0, W - 1)
        depth = np.maximum(CAM_HEIGHT_M * F_PX / np.maximum(b[cols] - CY, 1e-3) - CAM_TO_FRONT_M, 0.0)
        rng = np.clip(depth / np.cos(phi), 0, LOOK_M)
        x0, z0, th = self.pred_pose
        if abs(x0) > 1e-6 or abs(z0) > 1e-6 or abs(th) > 1e-6:
            # Shift boundary points from the delayed camera frame into the predicted current car frame.
            left_cam = -rng * np.sin(phi)
            z_cam = rng * np.cos(phi)
            dl, dz = left_cam - x0, z_cam - z0
            c, s = math.cos(th), math.sin(th)
            left_cur = dl * c - dz * s
            z_cur = dl * s + dz * c
            ahead = z_cur > 0.02
            if ahead.any():
                ang_deg = np.degrees(np.arctan2(-left_cur[ahead], z_cur[ahead]))
                r_cur = np.clip(np.hypot(left_cur[ahead], z_cur[ahead]), 0, LOOK_M)
                order = np.argsort(ang_deg)
                rng = np.interp(BEARINGS_DEG, ang_deg[order], r_cur[order], left=0.0, right=0.0)
        ext = rng.copy()
        step = BEARINGS_DEG[1] - BEARINGS_DEG[0]
        for j, r in enumerate(rng):                                  # each range hides half a car width around it
            n = int(math.ceil(math.degrees(math.atan(HALF_WIDTH_M / max(r, 0.05))) / step))
            lo, hi = max(j - n, 0), min(j + n + 1, len(ext))
            ext[lo:hi] = np.minimum(ext[lo:hi], r)
        self.ranges = ext
        score = ext - 0.006 * np.abs(BEARINGS_DEG) - 0.004 * np.abs(BEARINGS_DEG - self.aim_deg)
        j = int(np.argmax(score))
        self.aim_deg = float(BEARINGS_DEG[j])                        # >0 = to the right
        reach = float(ext[max(j - 3, 0): j + 4].min())
        look = float(np.clip(reach, 0.14, 0.34))                     # pure pursuit rescaled for 4.0 cm wheelbase
        target = -math.degrees(math.atan(2 * WHEELBASE_M * math.sin(phi[j]) / look))
        target = float(np.clip(target, CANDIDATES_DEG[0], CANDIDATES_DEG[-1]))
        self._wide_best = reach
        self._chosen_scurve = False
        return target, reach, float(ext.max()), -float(BEARINGS_DEG[int(np.argmax(ext))])

    def _bytes(self, throttle):
        cmd_deg = self.delta - self.steer_trim_deg - self.trim_est_deg
        lock = self.left_lock_deg if cmd_deg > 0 else self.right_lock_deg     # the two sides do not turn as much
        steer = int(round(np.clip(128 - cmd_deg / lock * 64, 0x40, 0xC0)))
        return steer, int(throttle)

    def draw(self, img):
        def to_img(xr, z):
            return np.stack([CX + F_PX * xr / z, CY + F_PX * CAM_HEIGHT_M / z], 1).astype(np.int32)
        x0, z0, th = self.pred_pose
        c, s = math.cos(th), math.sin(th)
        if self.planner == "disparity":                             # widened range profile + aim direction
            phi = np.radians(BEARINGS_DEG)
            r = np.maximum(self.ranges, NEAR_M * 1.05)
            cv2.polylines(img, [to_img(r * np.sin(phi), r * np.cos(phi))], False, (255, 255, 255), 2)
            a = math.radians(self.aim_deg)
            d = np.linspace(NEAR_M * 1.05, max(float(np.interp(self.aim_deg, BEARINGS_DEG, r)), NEAR_M * 1.1), 20)
            cv2.polylines(img, [to_img(d * math.sin(a), d * math.cos(a))], False, (255, 0, 255), 3)
            return
        for d, length in zip(CANDIDATES_DEG, self.lengths):
            xr_loc, z_loc = arc_points(d)
            left_loc = -xr_loc
            xr = -(x0 + left_loc * c + z_loc * s)
            z = z0 - left_loc * s + z_loc * c
            m = (z > NEAR_M) & (S <= length)
            pts = to_img(xr[m], z[m])
            chosen = abs(d - self.delta) < 1.1
            if len(pts) > 1:
                cv2.polylines(img, [pts], False, (255, 0, 255) if chosen else (255, 255, 255), 3 if chosen else 1)


def steer_to_car(steer_byte: int, span: int | None = None, deadzone: int = 0, steer_map=None,
                 left_lock_deg: float = LEFT_LOCK_DEG, right_lock_deg: float = RIGHT_LOCK_DEG) -> int:
    """Pilot steering byte (128 +- 64 = full lock) -> byte for the real servo.

    `span`: bytes from the centre to the mechanical stop; `deadzone`: bytes around the centre that do
    not move the wheels (measured on the car: 74 and 16). Without a measured span: unchanged.
    `steer_map`: measured [[byte offset, wheel angle], ...] (both > 0 = right), used instead of the two others."""
    sn = (int(steer_byte) - 128) / 64.0
    if steer_map:
        off, deg = np.asarray(steer_map, float).T
        want = sn * (left_lock_deg if sn < 0 else right_lock_deg)
        return int(round(np.clip(128 + np.interp(want, deg, off), 0, 255)))
    if span is None:
        return int(steer_byte)
    if abs(sn) < 0.02:
        return 128
    mag = deadzone + min(abs(sn), 1.0) * max(span - deadzone, 1)
    return int(round(np.clip(128 + math.copysign(mag, sn), 0, 255)))


def main():
    from simulator import CarSim, add_camera_args, camera_kwargs
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="track", help="lab, track, suzuka or monaco")
    ap.add_argument("--seconds", type=float, default=60, help="maximum simulated time")
    ap.add_argument("--laps", type=float, help="stop after this many laps (track worlds)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="annotated overlay video (.mp4)")
    ap.add_argument("--raw-out", help="original un-annotated simulation video (.mp4)")
    ap.add_argument("--csv", help="per-frame commands CSV (time,frame,wheel,speed)")
    ap.add_argument("--map", help="top view of the world with the driven path (.png)")
    ap.add_argument("--stop-distance", type=float, default=STOP_M, help="free distance (m) below which the car stops")
    ap.add_argument("--planner", choices=["arcs", "disparity"], default="arcs")
    ap.add_argument("--no-reverse", action="store_true", help="disable reverse recovery manoeuvres")
    ap.add_argument("--camo", action="store_true", help="floor-coloured poles (hard for the colour detector)")
    ap.add_argument("--no-looming", action="store_true", help="colour-based floor only")
    ap.add_argument("--calib", help="JSON camera/drive calibration file (from calibrate_car.py)")
    ap.add_argument("--est-fisheye", type=float, default=None, help="override fisheye assumed by perception (non-oracle test)")
    ap.add_argument("--est-latency-ms", type=float, default=None, help="override latency assumed by autopilot (non-oracle test)")
    ap.add_argument("--no-undistort", action="store_true", help="disable fisheye undistortion")
    ap.add_argument("--no-latency-comp", action="store_true", help="disable Smith-predictor latency compensation")
    ap.add_argument("--no-timestamp", action="store_true", help="keep exact output filenames without date/time suffix")
    add_camera_args(ap)
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_path = (args.out if args.no_timestamp else timestamped_path(args.out, stamp)) if args.out else None
    raw_path = (args.raw_out if args.no_timestamp else timestamped_path(args.raw_out, stamp)) if args.raw_out else None
    csv_path = (args.csv if args.no_timestamp else timestamped_path(args.csv, stamp)) if args.csv else None
    map_path = (args.map if args.no_timestamp else timestamped_path(args.map, stamp)) if args.map else None

    calib_cfg = {}
    if args.calib:
        calib_cfg = load_calib_flat(args.calib)

    with CarSim(args.world, seed=args.seed, camo=args.camo, **camera_kwargs(args)) as sim:
        fps = 1 / sim.dt
        est_fisheye = 0.0 if args.no_undistort else (
            args.est_fisheye if args.est_fisheye is not None else sim.fisheye
        )
        undistort = CameraUndistorter(est_fisheye, (args.calib or sim.calib) if not args.no_undistort else None)
        comp_ms = 0.0 if args.no_latency_comp else (
            args.est_latency_ms if args.est_latency_ms is not None
            else float(calib_cfg.get("latency_ms", sim.latency_ms))
        )
        floor = FloorDetector()
        motion = MotionEstimator()
        filt = StateFilter(fps)
        pilot = Autopilot(
            fps,
            args.stop_distance,
            args.planner,
            latency_ms=comp_ms,
            steer_trim_deg=float(calib_cfg.get("steer_trim_deg", 0.0)),
            mps_per_unit=float(calib_cfg.get("mps_per_throttle_unit", MPS_PER_THROTTLE_UNIT)),
            throttle_deadzone=float(calib_cfg.get("throttle_deadzone", THROTTLE_DEADZONE if sim.actuator_realism > 0 else 0.0)),
            no_reverse=args.no_reverse,
        )
        fuse = ObstacleFusion()
        writer = open_writer(out_path, fps) if out_path else None
        raw_writer = open_writer(raw_path, fps) if raw_path else None
        csv_rows: list[list] = []
        steer, thr = 128, 128
        dist = 0.0
        coll = off_track = reversing = frames = 0
        max_off = 0.0
        path = []
        try:
            for _ in range(int(args.seconds * fps)):
                raw_frame = sim.step(steer, thr)
                if raw_writer:
                    raw_writer.write(raw_frame)
                frame = undistort(raw_frame)
                mask, boundary = floor(frame)
                a, w, _, tracks = motion(frame, mask)
                if not args.no_looming:
                    mask, boundary = fuse(mask, boundary, motion.obstacles)
                state = filt.update(a, w)
                steer, thr = pilot.decide(mask, boundary, state, floor.seen, dropped=motion.dropped)
                wheel_pct, speed_pct = commands_to_percent(steer, pilot.v_target, thr)
                csv_rows.append([round(frames / fps, 4), frames, round(wheel_pct, 2), round(speed_pct, 2)])

                t = sim.truth                                               # ground truth: only for the report
                frames += 1
                dist += abs(t["speed"]) * sim.dt
                coll += t["collided"]
                reversing += thr < 128
                path.append((t["x"], t["y"]))
                if sim.track is not None:
                    off_track += not t["on_track"]
                    max_off = max(max_off, t["track_offset_m"])
                if writer:
                    vis = draw_overlay(frame, mask, boundary, state, None, a is not None, fuse.points)
                    pilot.draw(vis)
                    lap_txt = f"lap {t['laps']:.2f}" if sim.track is not None else f"t={frames / fps:.1f}s"
                    hud_sub = f"{lap_txt} | {pilot.v_target:.2f} m/s" + (" COLL" if t["collided"] else "")
                    vis = draw_lane_and_controls(
                        vis,
                        lane_centerline(mask),
                        wheel_pct,
                        speed_pct,
                        extra_text=hud_sub,
                        position="center",
                    )
                    writer.write(vis)
                if args.laps and sim.track is not None and t["laps"] >= args.laps:
                    break
        finally:
            if writer:
                writer.release()
            if raw_writer:
                raw_writer.release()
        elapsed = frames / fps
        if map_path:
            top = sim.tex.copy()
            pts = (np.array(path) * sim.ppm).astype(np.int32).reshape(-1, 1, 2)
            lw = max(2, int(min(0.05, 0.15 * sim.track_w) * sim.ppm)) if sim.track is not None else max(2, int(0.05 * sim.ppm))
            cv2.polylines(top, [pts], False, (0, 0, 255), lw, cv2.LINE_AA)
            top = cv2.flip(top, 0)                                      # world y up -> image y down
            k = 1600 / top.shape[1]
            cv2.imwrite(map_path, cv2.resize(top, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
        has_track = sim.track is not None
        final_laps = sim.truth["laps"] if has_track else 0.0
        lap_len = float(np.hypot(*np.diff(np.vstack([sim.track, sim.track[:1]]), axis=0).T).sum()) if has_track else 0.0
        track_half_w = sim.track_w / 2 if has_track else 0.0
    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["time", "frame", "wheel", "speed"])
            wr.writerows(csv_rows)
        print(f"csv saved:   {csv_path}")
    if raw_path:
        print(f"raw saved:   {raw_path}")
    if out_path:
        print(f"video saved: {out_path}")
    if map_path:
        print(f"map saved:   {map_path}")
    print(f"world={args.world} seed={args.seed} camo={args.camo} looming={not args.no_looming} stop={args.stop_distance} planner={args.planner} duration={elapsed:.1f}s")
    print(f"  distance driven         {dist:.1f} m")
    print(f"  mean speed              {dist / elapsed:.2f} m/s")
    print(f"  frames in collision     {coll} / {frames}")
    print(f"  frames in reverse       {reversing} / {frames}")
    if has_track:
        print(f"  laps                    {final_laps:.2f} (lap length {lap_len:.1f} m)")
        print(f"  frames off track        {off_track} / {frames}")
        print(f"  max centreline offset   {max_off:.2f} m (track half-width {track_half_w:.2f} m)")


if __name__ == "__main__":
    main()
