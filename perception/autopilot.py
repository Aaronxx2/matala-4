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

from perception import (CAM_HEIGHT_M, CX, CY, F_PX, H, MAX_STEER_DEG, W, WHEELBASE_M,
                        CameraUndistorter, FloorDetector, MotionEstimator, ObstacleFusion,
                        StateFilter, draw_lane_and_controls, draw_overlay, lane_centerline,
                        open_writer, timestamped_path)

HALF_WIDTH_M = 0.08                       # car half-width + margin
LOOK_M = 2.0                              # max arc length
NEAR_M = CAM_HEIGHT_M * F_PX / (H - CY)   # closer than this: below the bottom of the image
THR_STOP, THR_BACK = 128, 118
V_MAX, V_MIN = 1.2, 0.25                  # m/s
T_EDGE = 0.8                              # s, minimum time before reaching the edge
A_LAT_MAX = 1.5                           # m/s^2, lateral acceleration limit in bends
MPS_PER_THROTTLE_UNIT = 0.03              # speed gained per throttle byte unit (to be measured)
CANDIDATES_DEG = np.linspace(-24, 24, 25)
STOP_M = 0.15                             # less free distance than this: stop (0.10 suits tracks bounded
                                          # by painted lines, where tight corners look blocked for a moment)
REVERSE_S = 2.0                           # longest reverse, in seconds
S = np.arange(0.06, LOOK_M, 0.03)         # arc lengths tested
BEARINGS_DEG = np.arange(-50, 51, 1.0)    # directions tested by the disparity planner (>0 = right)


def arc_points(delta_deg, offset=0.0):
    """Points (lateral right, depth) along the path for a steering angle (>0 = left).

    The path is a circular arc for at most a quarter turn, then a straight line:
    "turn, then carry on". `offset` shifts the path sideways to the right, to test
    the car's edges."""
    k = math.tan(math.radians(delta_deg)) / WHEELBASE_M
    theta = np.clip(k * S, -math.pi / 2, math.pi / 2)              # heading along the path
    if abs(k) < 1e-6:
        left, z = np.zeros_like(S), S.copy()
    else:
        extra = S - np.abs(theta / k)                               # distance driven after the quarter turn
        left = (1 - np.cos(theta)) / k + extra * np.sin(theta)
        z = np.sin(theta) / k + extra * np.cos(theta)
    left = left - offset * np.cos(theta)
    z = z + offset * np.sin(theta)
    return -left, z


def _precompute_arcs():
    """Precompute local (left, z) grids for all (candidate_idx, offset_idx, s_idx)."""
    offsets = (-HALF_WIDTH_M, 0.0, HALF_WIDTH_M)
    left = np.empty((len(CANDIDATES_DEG), len(offsets), len(S)), np.float32)
    z = np.empty_like(left)
    for i, d in enumerate(CANDIDATES_DEG):
        for j, off in enumerate(offsets):
            xr, zi = arc_points(float(d), off)
            left[i, j] = -xr
            z[i, j] = zi
    return left, z


_ARC_LEFT, _ARC_Z = _precompute_arcs()


def free_lengths_all(boundary, pose=(0.0, 0.0, 0.0)):
    """Vectorized free distance (m) for all CANDIDATES_DEG from predicted pose (x_left, z_fwd, theta)."""
    x0, z0, th = pose
    if abs(x0) < 1e-6 and abs(z0) < 1e-6 and abs(th) < 1e-6:
        xr = -_ARC_LEFT
        z = _ARC_Z
    else:
        c, s = math.cos(th), math.sin(th)
        xr = -(x0 + _ARC_LEFT * c + _ARC_Z * s)
        z = z0 - _ARC_LEFT * s + _ARC_Z * c

    vis = z > NEAR_M
    z_safe = np.maximum(z, 1e-3)
    u = CX + F_PX * xr / z_safe
    row = CY + F_PX * CAM_HEIGHT_M / z_safe
    inside = vis & (u >= 0.0) & (u < W)
    ui = np.clip(u, 0, W - 1).astype(np.int32)
    # Points closer than NEAR_M are below the bottom edge of the image (assumed clear);
    # visible points must lie inside the frame and below the drivable-floor boundary.
    blocked = vis & ~(inside & (row > boundary[ui] + 2.0))
    any_blk = blocked.any(axis=2)
    first_idx = np.argmax(blocked, axis=2)
    lens = np.where(any_blk, S[first_idx], LOOK_M)
    return lens.min(axis=1)


def free_length(boundary, delta_deg, pose=(0.0, 0.0, 0.0)):
    """Distance (m) drivable along this arc before leaving the drivable floor."""
    x0, z0, th = pose
    c, s = math.cos(th), math.sin(th)
    best = LOOK_M
    for off in (-HALF_WIDTH_M, 0.0, HALF_WIDTH_M):
        xr_loc, z_loc = arc_points(delta_deg, off)
        left_loc = -xr_loc
        xr = -(x0 + left_loc * c + z_loc * s)
        z = z0 - left_loc * s + z_loc * c
        ok = np.ones(len(S), bool)
        vis = z > NEAR_M
        u = CX + F_PX * xr[vis] / np.maximum(z[vis], 1e-3)
        row = CY + F_PX * CAM_HEIGHT_M / np.maximum(z[vis], 1e-3)
        inside = (u >= 0) & (u < W)
        free = np.zeros(vis.sum(), bool)
        free[inside] = row[inside] > boundary[u[inside].astype(int)] + 2
        ok[vis] = free
        blocked = np.flatnonzero(~ok)
        best = min(best, S[blocked[0]] if len(blocked) else LOOK_M)
    return best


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
        throttle_deadzone=0.0,
        no_reverse=False,
    ):
        self.fps = fps
        self.stop_m = stop_m
        self.planner = planner      # "arcs" or "disparity"
        self.steer_trim_deg = float(steer_trim_deg)
        self.mps_per_unit = max(1e-3, float(mps_per_unit))
        self.throttle_deadzone = max(0.0, float(throttle_deadzone))
        self.no_reverse = bool(no_reverse)
        self.latency_s = max(0.0, float(latency_ms) / 1000.0)
        self._delay_frames = max(0, int(round(self.latency_s * fps)))
        # FIFO of recent commanded (steer_deg, target_speed_mps) over the latency window.
        self._cmd_hist: deque[tuple[float, float]] = deque(maxlen=max(1, self._delay_frames))
        self.pred_pose = (0.0, 0.0, 0.0)  # predicted (x_left, z_fwd, theta) from delayed frame to now
        self.ranges = np.zeros(len(BEARINGS_DEG))
        self.aim_deg = 0.0          # bearing the disparity planner aims at
        self.delta = 0.0            # commanded steering (deg, >0 = left)
        self.stuck = 0              # consecutive frames without moving
        self.reverse_left = 0       # remaining reverse frames
        self.careful = 0            # frames left at low speed after a recovery
        self.reverse_delta = 0.0    # steering used while reversing (0 = straight back)
        self.frame = 0
        self.last_recovery = -10 ** 6
        self.recoveries = 0         # recoveries in a row
        self.blocked = 0            # consecutive frames with no free arc
        self.lengths = np.zeros(len(CANDIDATES_DEG))
        self.v_target = 0.0         # m/s
        self.t_edge = float("inf")   # s, at the current estimated speed

    def _predict_pose(self, state):
        """Smith-predictor rollout of the car pose over the RTSP latency window."""
        if self._delay_frames <= 0 or not self._cmd_hist:
            return (0.0, 0.0, 0.0)
        dt = 1.0 / self.fps
        k_v = 1.0 - math.exp(-dt / 0.30)
        k_d = 1.0 - math.exp(-dt / 0.10)
        v = float(state.speed)
        d_deg = float(state.steer_deg)
        x_left = z_fwd = th = 0.0
        for cmd_deg, cmd_v in self._cmd_hist:
            v += k_v * (cmd_v - v)
            d_deg += k_d * (cmd_deg - d_deg)
            w = v * math.tan(math.radians(d_deg)) / WHEELBASE_M
            th_mid = th + 0.5 * w * dt
            x_left += v * math.sin(th_mid) * dt
            z_fwd += v * math.cos(th_mid) * dt
            th += w * dt
        return (x_left, z_fwd, th)

    def _speed_to_throttle(self, v_mps: float) -> int:
        if abs(v_mps) < 1e-3:
            return THR_STOP
        units = abs(v_mps) / self.mps_per_unit + 0.5 * self.throttle_deadzone
        signed = units if v_mps > 0 else -units
        return int(round(np.clip(128.0 + signed, 0, 255)))

    def _record_and_bytes(self, throttle):
        d = float(throttle) - 128.0
        if abs(d) <= 0.5 * self.throttle_deadzone:
            cmd_v = 0.0
        else:
            cmd_v = math.copysign(max(0.0, abs(d) - 0.5 * self.throttle_deadzone), d) * self.mps_per_unit
        if self._delay_frames > 0:
            self._cmd_hist.append((self.delta, cmd_v))
        return self._bytes(throttle)

    def decide(self, mask, boundary, state, seen=None, dropped=False):
        """-> (steering byte, throttle byte)."""
        # 1D opening: removes narrow dips in the boundary (floor scratches)
        b = boundary.astype(np.float32).reshape(1, -1)
        k = np.ones((1, 15), np.uint8)
        b = cv2.dilate(cv2.erode(b, k), k).ravel()

        self.frame += 1
        self.pred_pose = self._predict_pose(state)
        plan = self._plan_disparity if self.planner == "disparity" else self._plan_arcs
        target, best_len, max_len, freest = plan(b)

        if self.reverse_left > 0:                                   # recovery manoeuvre in progress
            # back straight out along the way the car came in, which keeps its heading,
            # until some arc is free again (at least 0.3 s + latency, at most REVERSE_S)
            self.reverse_left -= 1
            self.delta = self.reverse_delta
            backed = REVERSE_S * self.fps - self.reverse_left
            min_back = (0.3 + self.latency_s) * self.fps
            freed = self.reverse_delta == 0 and max_len > 0.35 and backed > min_back
            if self.reverse_left == 0 or freed:
                self.reverse_left = 0
                self.careful = int(1.5 * self.fps)
                self.last_recovery = self.frame
            return self._record_and_bytes(THR_BACK)

        if not dropped:
            # Don't count latency-window lag immediately after a recovery as stuck.
            just_recovered = (self.frame - self.last_recovery) <= (self._delay_frames + int(0.4 * self.fps))
            self.stuck = 0 if just_recovered else (self.stuck + 1 if abs(state.speed) < 0.04 else 0)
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

        self.blocked = self.blocked + 1 if best_len < self.stop_m else 0
        if not self.no_reverse and (
            self.blocked > (0.3 + 0.5 * self.latency_s) * self.fps or self.stuck > (1.5 + self.latency_s) * self.fps
        ):
            self.stuck = self.blocked = 0
            again = self.frame - self.last_recovery < 6 * self.fps
            self.recoveries = self.recoveries + 1 if again else 1
            if again:
                # blocked again right after a recovery: backing straight out was not
                # enough, so reverse while turning the nose to the freest side. Keep the
                # turn under a quarter turn (about 50 degrees, up to 85 if it keeps failing): beyond that,
                # carrying on backwards along the track looks easier than going forwards.
                self.reverse_left = int(min(0.6 + 0.2 * (self.recoveries - 2), 1.0) * self.fps)   # more each time
                self.reverse_delta = -math.copysign(20.0, freest or 1.0)
            else:
                self.reverse_left = int(REVERSE_S * self.fps)
                self.reverse_delta = 0.0
            self.delta = self.reverse_delta
            return self._record_and_bytes(THR_BACK)

        self.delta += 0.5 * (target - self.delta)                   # steering smoothing
        if self.blocked:                                            # edge right ahead: brake, keep steering to the gap
            self.v_target = 0.0
            return self._record_and_bytes(THR_STOP)
        # speed plan: stay T_EDGE away from the edge, and limit lateral acceleration
        # use the sharper of the current steering and the planned one, so the car slows
        # down as soon as a tight turn is planned, not once the wheels have caught up
        kappa = abs(math.tan(math.radians(max(abs(self.delta), abs(target))))) / WHEELBASE_M
        t_edge_plan = T_EDGE + 0.5 * self.latency_s
        v = min(V_MAX, best_len / t_edge_plan, math.sqrt(A_LAT_MAX / max(kappa, 1e-3)))
        if self.careful > 0:                                        # just recovered: go slowly so tight arcs fit
            self.careful -= 1
            v = V_MIN
        self.v_target = max(v, V_MIN)
        self.t_edge = best_len / max(abs(state.speed), 0.05)
        return self._record_and_bytes(self._speed_to_throttle(self.v_target))

    # Both planners return (steering to aim for in deg, free distance that way,
    # longest free distance anywhere, steering of the freest direction).
    def _plan_arcs(self, b):
        """Tentacles: longest drivable arc, penalising abrupt steering changes."""
        raw = free_lengths_all(b, self.pred_pose)
        self.lengths = np.convolve(np.pad(raw, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
        score = self.lengths - 0.004 * np.abs(CANDIDATES_DEG - self.delta) - 0.002 * np.abs(CANDIDATES_DEG)
        i = int(np.argmax(score))
        return CANDIDATES_DEG[i], float(raw[i]), float(raw.max()), CANDIDATES_DEG[int(np.argmax(self.lengths))]

    def _plan_disparity(self, b):
        """Disparity Extender (F1TENTH): turn the boundary into a range per bearing,
        widen every obstacle by half a car width, then aim at the farthest direction."""
        phi = np.radians(BEARINGS_DEG)
        cols = np.clip((CX + F_PX * np.tan(phi)).astype(int), 0, W - 1)
        depth = CAM_HEIGHT_M * F_PX / np.maximum(b[cols] - CY, 1e-3)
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
        look = float(np.clip(reach, 0.25, 0.6))                      # pure pursuit towards that point
        target = -math.degrees(math.atan(2 * WHEELBASE_M * math.sin(phi[j]) / look))
        target = float(np.clip(target, CANDIDATES_DEG[0], CANDIDATES_DEG[-1]))
        return target, reach, float(ext.max()), -float(BEARINGS_DEG[int(np.argmax(ext))])

    def _bytes(self, throttle):
        cmd_deg = self.delta - self.steer_trim_deg
        steer = int(round(np.clip(128 - cmd_deg / MAX_STEER_DEG * 64, 0x40, 0xC0)))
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
        with open(args.calib, "r", encoding="utf-8") as f:
            calib_cfg = json.load(f)

    with CarSim(args.world, seed=args.seed, camo=args.camo, **camera_kwargs(args)) as sim:
        fps = 1 / sim.dt
        est_fisheye = 0.0 if args.no_undistort else (
            args.est_fisheye if args.est_fisheye is not None else sim.fisheye
        )
        undistort = CameraUndistorter(est_fisheye, args.calib if not args.no_undistort else None)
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
            throttle_deadzone=float(calib_cfg.get("throttle_deadzone", 0.0)),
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
            cv2.polylines(top, [pts], False, (0, 0, 255), max(2, int(0.05 * sim.ppm)), cv2.LINE_AA)
            top = cv2.flip(top, 0)                                      # world y up -> image y down
            k = 1600 / top.shape[1]
            cv2.imwrite(map_path, cv2.resize(top, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
        has_track = sim.track is not None
        final_laps = sim.truth["laps"] if has_track else 0.0
        lap_len = len(sim.track) * 0.02 if has_track else 0.0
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
