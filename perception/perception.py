"""
Perception for the FPV car (my-car-control) from the camera alone.

Three outputs per frame:
  1. drivable-floor mask + free-space boundary (per column)
  2. speed (m/s) and yaw rate (rad/s) estimated from optical flow
  3. estimated steering angle (bicycle model) + equivalent steering byte
  4. obstacles from looming: points that expand faster than the floor would

Usage:
    python perception.py ../repo/my-car-control/video/20260629103348.mp4 --out out.mp4 --csv out.csv
    python perception.py rtsp://172.16.11.1/live/ch00_1 --show

The CALIBRATION constants below set the scale: without them the speed is
only correct up to a constant factor.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# ------------------------------ CALIBRATION ---------------------------------
# Measured on the real WiFi FPV RC car (real_car_calib.json):
#   chassis 7.0 x 3.0 cm, wheelbase 4.0 cm, roof lens at 3.3 cm height (2.0 cm behind front bumper),
#   checkerboard K/D -> fx=448.9 px (pinhole HFOV 93.84 deg), ground horizon 0.50 H,
#   max steering 21.8 deg (left) / 27.3 deg (right) -> mean 24.55 deg.
W, H = 960, 540            # working resolution
HFOV_DEG = 93.84           # measured pinhole horizontal FOV (fx = 448.9 px)
HORIZON = 0.50             # measured ground horizon line, fraction of image height
CAM_HEIGHT_M = 0.033       # measured lens height above the floor (3.3 cm)
WHEELBASE_M = 0.040        # measured car wheelbase (4.0 cm)
MAX_STEER_DEG = 24.55      # measured mean max steering angle (L=21.8, R=27.3 deg)
CAR_LENGTH_M = 0.070       # measured bumper-to-bumper length (7.0 cm)
CAR_WIDTH_M = 0.030        # measured outer wheel width (3.0 cm)
CAM_TO_FRONT_M = 0.020     # measured lens to front bumper (2.0 cm)
CAM_TO_REAR_M = 0.050      # measured lens to rear bumper (5.0 cm)
MIN_TURN_RADIUS_M = 0.0775 # measured tightest turn (right, full lock)
# -----------------------------------------------------------------------------

F_PX = (W / 2) / math.tan(math.radians(HFOV_DEG) / 2)
CX, CY = W / 2, H * HORIZON


def load_calib_flat(calib_path: str | Path) -> dict:
    """Load either flat calibrate_car.py JSON or nested real_car_calib.json into a flat dict."""
    with open(calib_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out = dict(raw)
    cam = raw.get("camera")
    if isinstance(cam, dict):
        for k in ("camera_matrix", "dist_coeffs", "fisheye_model", "fisheye", "width", "height", "pitch_deg", "roll_deg"):
            if k in cam and k not in out:
                out[k] = cam[k]
    thr = raw.get("throttle")
    if isinstance(thr, dict):
        if "mps_per_throttle_unit" in thr and "mps_per_throttle_unit" not in out:
            out["mps_per_throttle_unit"] = thr["mps_per_throttle_unit"]
        if "throttle_deadzone_bytes" in thr and "throttle_deadzone" not in out:
            out["throttle_deadzone"] = thr["throttle_deadzone_bytes"]
        for k in ("flow_speed_ok", "motor_acc_rate", "motor_brake_tau_s"):
            if k in thr:
                out.setdefault(k, thr[k])
    st = raw.get("steering")
    if isinstance(st, dict):
        if st.get("map"):                         # measured [[byte offset, wheel angle], ...], sorted
            out.setdefault("steer_map", sorted(st["map"]))
        if "steer_deadzone_bytes" in st:
            out.setdefault("steer_deadzone_bytes", st["steer_deadzone_bytes"])
        trim = st.get("straight_trim")
        if isinstance(trim, dict) and "steer_trim_deg" in trim and "steer_trim_deg" not in out:
            out["steer_trim_deg"] = trim["steer_trim_deg"]
        left = st.get("left")
        right = st.get("right")
        if isinstance(left, dict) and "max_steer_deg" in left:
            out.setdefault("max_steer_left_deg", left["max_steer_deg"])
        if isinstance(right, dict) and "max_steer_deg" in right:
            out.setdefault("max_steer_right_deg", right["max_steer_deg"])
    return out


def level_rotation(K: np.ndarray, D: np.ndarray, is_fisheye: bool = False) -> np.ndarray:
    """Rotation from the lens axes to a level virtual camera: when the optical centre differs from the
    measured ground horizon (CX, CY), it keeps the ground horizon at (CX, CY)."""
    if abs(float(K[1, 2]) - CY) <= 1.0 and abs(float(K[0, 2]) - CX) <= 1.0:
        return np.eye(3, dtype=np.float64)
    undistort = cv2.fisheye.undistortPoints if is_fisheye else cv2.undistortPoints
    x0, y0 = (float(v) for v in undistort(np.array([[[CX, CY]]], dtype=np.float64), K, D)[0, 0])
    yaw = -math.atan(x0)
    pitch = math.atan2(y0, math.hypot(1.0, x0))
    cp, sp = math.cos(pitch), math.sin(pitch)
    cyw, syw = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    Ry = np.array([[cyw, 0.0, syw], [0.0, 1.0, 0.0], [-syw, 0.0, cyw]], dtype=np.float64)
    return Rx @ Ry


class CameraUndistorter:
    """Rectifies barrel/fisheye frames back to the pinhole geometry (F_PX, CX, CY).

    Supports either the 1-parameter FOV/atan barrel model (`fisheye` in [0, 1]) or
    a JSON calibration file with OpenCV `camera_matrix` + `dist_coeffs` (flat or nested
    under `camera`, as in `real_car_calib.json`), including pitch/yaw rectification so the
    measured ground horizon `(CX, CY)` stays level at `(CX, CY)`.
    """

    def __init__(self, fisheye: float = 0.0, calib_path: str | None = None):
        self._maps = None
        self._lens = None            # (K, D, R) of the calibrated lens
        self._barrel = None          # (alpha, t_edge) of the one-parameter lens
        if calib_path:
            cfg = load_calib_flat(calib_path)
            if "camera_matrix" in cfg and "dist_coeffs" in cfg:
                K = np.asarray(cfg["camera_matrix"], dtype=np.float64)
                D = np.asarray(cfg["dist_coeffs"], dtype=np.float64)
                P = np.array([[F_PX, 0.0, CX], [0.0, F_PX, CY], [0.0, 0.0, 1.0]], dtype=np.float64)
                is_fisheye = bool(cfg.get("fisheye_model", False))
                R = level_rotation(K, D, is_fisheye)
                self._lens = (K, D, R, is_fisheye)
                if is_fisheye:
                    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, R, P, (W, H), cv2.CV_16SC2)
                else:
                    m1, m2 = cv2.initUndistortRectifyMap(K, D, R, P, (W, H), cv2.CV_16SC2)
                self._maps = (m1, m2)
                return
            fisheye = float(cfg.get("fisheye", fisheye))

        fisheye = float(np.clip(fisheye, 0.0, 1.0))
        if fisheye <= 1e-4:
            return
        half_hfov = math.radians(HFOV_DEG * 0.5)
        alpha = 1.0 - 0.85 * fisheye
        t_edge = math.tan(alpha * half_hfov)
        self._barrel = (alpha, t_edge)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        x_u = (xx - CX) / F_PX
        y_u = (yy - CY) / F_PX
        r_u = np.hypot(x_u, y_u)
        theta = np.arctan(r_u)
        r_d = np.tan(alpha * theta) * (0.5 * W) / t_edge
        zero_scale = (0.5 * W * alpha) / t_edge
        scale = np.where(r_u > 1e-6, r_d / np.maximum(r_u, 1e-6), zero_scale)
        map_x = (CX + x_u * scale).astype(np.float32)
        map_y = (CY + y_u * scale).astype(np.float32)
        self._maps = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)

    def raw_pixels(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where the raw image shows what lies in direction (x right, y down) at depth 1; -1e4 if out of the lens."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self._lens is not None:
            K, D, R, is_fisheye = self._lens
            d = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3) @ R            # R turns the lens axes into level ones
            rays = (d / np.maximum(d[:, 2:], 1e-3)).reshape(-1, 1, 3)
            project = cv2.fisheye.projectPoints if is_fisheye else cv2.projectPoints
            uv = project(rays, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
            uv[(d[:, 2] < 0.05) | (np.hypot(rays[:, 0, 0], rays[:, 0, 1]) > 1.35)] = -1e4      # formula not valid further
            return uv[:, 0].reshape(x.shape), uv[:, 1].reshape(x.shape)
        if self._barrel is None:
            return CX + F_PX * x, CY + F_PX * y
        alpha, t_edge = self._barrel
        r = np.maximum(np.hypot(x, y), 1e-6)
        k = np.tan(alpha * np.arctan(r)) * (0.5 * W) / t_edge / r
        return CX + x * k, CY + y * k

    def __call__(self, frame_bgr):
        if self._maps is None:
            return frame_bgr
        return cv2.remap(frame_bgr, self._maps[0], self._maps[1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)


# =============================== 1. FLOOR ===================================
def _gap_fill(region: np.ndarray, gmax: np.ndarray, axis: int) -> np.ndarray:
    """Non-floor pixels lying in a gap (along `axis`) of at most gmax[row] pixels
    between two floor pixels of the same row (axis=1) or column (axis=0)."""
    r = region if axis == 1 else region.T
    idx = np.arange(r.shape[1])[None, :]
    left = np.maximum.accumulate(np.where(r, idx, -10 ** 6), axis=1)
    right = np.minimum.accumulate(np.where(r, idx, 10 ** 6)[:, ::-1], axis=1)[:, ::-1]
    g = gmax[:, None] if axis == 1 else gmax[None, :]          # threshold indexed by image row
    out = ~r & (right - left - 1 <= g)
    return out if axis == 1 else out.T


class FloorDetector:
    """Floor = pixels whose colour matches the floor model, with little texture,
    and connected to the bottom of the image column by column.

    The colour model is learned from a band at the bottom of the image and
    smoothed over time; if an obstacle fills that band (it no longer matches
    the model), the old model is kept instead of learning the obstacle.
    """

    SW, SH = 240, 135      # segmentation resolution
    RELEARN_FRAMES = 60    # ~2.5 s, longer than a complete reversing manoeuvre

    def __init__(self, fill_markings: bool = True):
        # Thin markings painted on the floor (dashed centre lines, edge lines seen at an angle,
        # arrows) are not obstacles: a narrow gap between two floor areas is filled when it looks
        # like a marking (brighter than the floor) or like the floor. The tolerated width follows
        # the perspective: 0 at the horizon, ~12 % of the image width at the bottom.
        self.fill_markings = fill_markings
        t = np.clip((np.arange(self.SH) - self.SH * HORIZON) / (self.SH * (1 - HORIZON)), 0.0, 1.0)
        self.gap_h = np.round(2 + 26 * t).astype(np.int64)                 # px out of SW (floor-coloured scratches)
        self.gap_h_mark = np.round(2 + 24 * t + 18 * (t ** 2)).astype(np.int64)  # wider near bottom for white road dashes
        self.gap_v = np.round(2 + 11 * t).astype(np.int64)                 # px out of SH (stays tight across horizontal curbs)
        self.mean = None   # mean Lab colour of the floor
        self.seen = None   # floor-coloured areas anywhere below the horizon, even if not reachable
        self.std = None
        self._prev_l = None  # coarse brightness of the previous image, to follow the auto-exposure
        self._prev_seed_l = 0.0
        self._mismatch = 0   # consecutive images whose bottom band does not look like the floor model
        self._seed_ok = False  # the bottom band of the previous image was the known floor

    def _follow_exposure(self, l_img, seed_l):
        """Apply the exposure jumps of the camera to the floor model.

        An exposure jump changes the whole image; driving onto another surface only changes the
        bottom. Measured on the real recordings: floor / whole image = -0.70 / -0.54 (log) for an
        exposure jump, +1.12 / -0.02 when the nose goes over another surface."""
        cur = np.log(l_img[::4, ::4] + 4.0)
        if self._prev_l is not None and self.mean is not None:
            g = float(np.median(cur - self._prev_l))
            g_seed = math.log((seed_l + 4.0) / (self._prev_seed_l + 4.0))
            # below 0.04 = noise and scenery going by; and the floor itself must change the same way
            if abs(g) > 0.04 and g * g_seed > 0.0 and self._seed_ok:
                g = math.copysign(min(abs(g), abs(g_seed)), g)
                self.mean[0] = float(np.clip((self.mean[0] + 4.0) * math.exp(g) - 4.0, 2.0, 250.0))
        self._prev_l, self._prev_seed_l = cur, seed_l

    def _seed_stats(self, lab):
        h, w = lab.shape[:2]
        seed = lab[int(h * 0.80):int(h * 0.97), int(w * 0.25):int(w * 0.75)].reshape(-1, 3)
        med = np.median(seed, axis=0)
        mad = np.median(np.abs(seed - med), axis=0) * 1.4826
        return med, mad

    def __call__(self, frame_bgr):
        small = cv2.resize(frame_bgr, (self.SW, self.SH), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        med, mad = self._seed_stats(lab)

        # colour limit 5: the levels are whole numbers, so the spread goes 1.5, 3.0, 4.4, 5.9
        homogeneous = mad[0] < 14 and mad[1] < 5 and mad[2] < 5
        self._follow_exposure(lab[:, :, 0], float(med[0]))
        self._seed_ok = False
        if self.mean is None:
            self.mean, self.std = med, np.maximum(mad, 1.0)
            self._seed_ok = homogeneous
        elif homogeneous:
            d = np.abs(med - self.mean)
            # Brightness compared as a ratio: 45 levels are a shadow on a light floor, but the whole
            # difference between a black mat (L ~ 40) and the grey desk around it (L ~ 88).
            ratio = abs(math.log((med[0] + 4.0) / (self.mean[0] + 4.0)))
            if d[0] < 45 and ratio < 0.35 and d[1] < 12 and d[2] < 12:      # still looks like the known floor
                self.mean = 0.9 * self.mean + 0.1 * med
                self.std = 0.9 * self.std + 0.1 * np.maximum(mad, 1.0)
                self._mismatch, self._seed_ok = 0, True
            else:
                # Another surface under the nose: keep the model so that the car backs off. If this
                # lasts, the model is what is wrong (light switched, car moved by hand): learn again.
                self._mismatch += 1
                if self._mismatch > self.RELEARN_FRAMES and d[0] < 65 and d[1] < 12 and d[2] < 12:
                    self.mean, self.std, self._mismatch = med, np.maximum(mad, 1.0), 0

        # Floor lighting varies a lot across the image, so a single colour model
        # is not enough. We therefore grow a region:
        #   - seeds = bottom pixels that match the model (strict test)
        #   - spread from neighbour to neighbour while the colour changes smoothly
        #   - never cross a sharp edge or a colour too far from the model
        dist = np.abs(lab - self.mean)
        strict = (dist[:, :, 0] < max(28.0, 4 * self.std[0])) & (dist[:, :, 1] < 7) & (dist[:, :, 2] < 7)
        l_loose = min(75.0, max(34.0, 0.75 * float(self.mean[0]) + 4.0))     # tighter on a dark floor
        loose = (dist[:, :, 0] < l_loose) & (dist[:, :, 1] < 14) & (dist[:, :, 2] < 16)

        gray = lab[:, :, 0]
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        barrier = ~loose | (cv2.magnitude(gx, gy) > 40)
        barrier[: int(self.SH * HORIZON) + 2] = True      # nothing above the horizon

        ffmask = np.zeros((self.SH + 2, self.SW + 2), np.uint8)
        ffmask[1:-1, 1:-1] = barrier
        img8 = np.ascontiguousarray(lab.astype(np.uint8))
        flags = 4 | cv2.FLOODFILL_MASK_ONLY | (2 << 8)    # floating range (neighbour to neighbour)
        for r in (self.SH - 2, self.SH - 8):
            for c in range(2, self.SW - 2, 4):
                if strict[r, c] and ffmask[r + 1, c + 1] == 0:
                    cv2.floodFill(img8, ffmask, (c, r), 0, (4, 2, 2), (4, 2, 2), flags)
        # same growth seeded from every height: floor that is visible but cut off from
        # the car (e.g. beyond a border line). Not drivable as such, but it tells where
        # the floor is when the car has left it.
        ffseen = np.zeros_like(ffmask)
        ffseen[1:-1, 1:-1] = barrier
        for r in range(self.SH - 2, int(self.SH * HORIZON) + 10, -6):
            for c in range(2, self.SW - 2, 4):
                if strict[r, c] and ffseen[r + 1, c + 1] == 0:
                    cv2.floodFill(img8, ffseen, (c, r), 0, (4, 2, 2), (4, 2, 2), flags)
        seen = ffseen[1:-1, 1:-1] == 2
        cand = ffmask[1:-1, 1:-1] == 2
        if self.fill_markings:
            bright = cv2.dilate((gray > self.mean[0] + 25).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            fillable = bright | loose
            for region in (cand, seen):
                for _ in range(2):
                    # Wider bottom horizontal fill only for bright road markings (never floor-coloured camo poles).
                    region |= (_gap_fill(region, self.gap_h_mark, axis=1) & bright) | (
                        _gap_fill(region, self.gap_h, axis=1) & loose
                    )
                    region |= _gap_fill(region, self.gap_v, axis=0) & fillable
        self.seen = cv2.resize(seen.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_NEAREST)
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

        # A small non-floor patch completely surrounded by floor is a stain or a scratch,
        # not an obstacle: an object standing on the floor is either large in the image
        # or reaches up to the horizon. Without this, one scratch hides the whole column
        # above it and carves a false notch in the free space.
        top = int(self.SH * HORIZON) + 2
        n, labels, stats, _ = cv2.connectedComponentsWithStats((cand[top:] == 0).astype(np.uint8), connectivity=8)
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            enclosed = y > 0 and x > 0 and x + w < self.SW and y + h < self.SH - top
            if enclosed and area <= 60 and h <= 8:
                cand[top:][labels == k] = 1

        # column-by-column scan from the bottom: go up while it is still floor
        # (2-pixel gap tolerance). boundary[c] = first non-floor row.
        blocked = cand[::-1] == 0                         # row 0 = bottom of the image
        run = np.zeros(self.SW, np.int32)
        alive = np.ones(self.SW, bool)
        height = np.zeros(self.SW, np.int32)
        for r in range(self.SH):
            run = np.where(blocked[r], run + 1, 0)
            alive &= run <= 2
            height = np.where(alive & ~blocked[r], r + 1, height)
            if not alive.any():
                break
        height = cv2.medianBlur(height.astype(np.uint8).reshape(1, -1), 5).ravel().astype(np.int32)

        rows = np.arange(self.SH)[::-1].reshape(-1, 1)    # distance to the bottom for each row
        mask = ((rows < height.reshape(1, -1)) * 255).astype(np.uint8)
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
        boundary = (self.SH - height) * (H / self.SH)     # image row of the boundary, per column
        boundary = np.interp(np.arange(W), np.linspace(0, W - 1, self.SW), boundary)
        return mask, boundary


def free_space_m(boundary_row):
    """Ground distance (m) for an image row below the horizon."""
    y = (boundary_row - CY) / F_PX
    return np.where(y > 1e-3, CAM_HEIGHT_M / np.maximum(y, 1e-3), np.inf)


def centre_free_m(boundary):
    """Free distance ahead of the car; the percentile ignores 1-2 column dips."""
    band = boundary[W // 2 - 80: W // 2 + 80]
    return float(free_space_m(np.percentile(band, 80)))


def lane_centerline(mask: np.ndarray, step: int = 8) -> np.ndarray:
    """Compute (u, v) image points along the middle of the drivable lane below the horizon.

    Walks upward from the bottom of the frame, picking at each row the contiguous floor
    span closest to the previous midpoint (rejecting sudden side-sliver jumps).
    When enough rows have both left and right lane edges inside the frame, skips
    one-sided clipped rows so the centerline never bends artificially toward a frame edge.
    """
    all_pts: list[list[float]] = []
    unclipped_pts: list[list[float]] = []
    min_row = int(CY) + 8
    prev_x: float | None = None
    for r in range(H - 6, min_row, -step):
        row = mask[r] > 0
        if int(row.sum()) < 32:
            if all_pts:
                break
            continue
        padded = np.concatenate(([False], row, [False]))
        diff = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        widths = ends - starts
        valid = np.flatnonzero(widths >= 32)
        if not len(valid):
            if all_pts:
                break
            continue
        mids = 0.5 * (starts[valid] + ends[valid] - 1)
        if prev_x is None:
            idx = int(np.argmax(widths[valid]))
        else:
            idx = int(np.argmin(np.abs(mids - prev_x)))
        k = int(valid[idx])
        cx = float(mids[idx])
        if prev_x is not None and abs(cx - prev_x) > 55.0:
            break
        prev_x = cx
        all_pts.append([cx, float(r)])
        if starts[k] > 2 and ends[k] < W - 2:
            unclipped_pts.append([cx, float(r)])

    pts = unclipped_pts if len(unclipped_pts) >= 4 else all_pts
    if len(pts) < 2:
        return np.zeros((0, 2), np.int32)
    arr = np.asarray(pts, dtype=np.float32)
    if len(arr) >= 5:
        kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float32)
        arr[:, 0] = np.convolve(np.pad(arr[:, 0], 2, mode="edge"), kernel, mode="valid")
    return np.rint(arr).astype(np.int32)


def draw_lane_and_controls(
    frame: np.ndarray,
    centerline: np.ndarray,
    wheel_pct: float,
    speed_pct: float,
    *,
    extra_text: str = "",
    position: str = "right",
) -> np.ndarray:
    """Draw the yellow lane centerline and clear Wheel/Speed (%) control HUD."""
    out = frame.copy()
    if len(centerline) >= 2:
        cv2.polylines(out, [centerline.reshape(-1, 1, 2)], False, (0, 255, 255), 4, cv2.LINE_AA)
        cv2.circle(out, tuple(int(v) for v in centerline[-1]), 6, (0, 255, 255), -1)

    bw = 228
    bh = 108 if extra_text else 84
    x0 = (W - bw) // 2 if position == "center" else (W - bw - 12)
    y0 = 12
    cv2.rectangle(out, (x0, y0), (x0 + bw, y0 + bh), (18, 18, 18), -1)
    cv2.rectangle(out, (x0, y0), (x0 + bw, y0 + bh), (0, 255, 255), 2)
    cv2.putText(out, f"Wheel: {wheel_pct:4.0f}%", (x0 + 14, y0 + 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, f"Speed: {speed_pct:4.0f}%", (x0 + 14, y0 + 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2, cv2.LINE_AA)
    if extra_text:
        cv2.putText(out, extra_text, (x0 + 14, y0 + 96),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    return out


# ====================== 2. SPEED + YAW (optical flow) ========================
class MotionEstimator:
    """Sparse optical flow (Lucas-Kanade), then a robust fit of 2 unknowns:
        a = forward motion / camera height   (per frame)
        w = yaw rotation                     (per frame, >0 = left turn)

    Floor point (x, y normalised, y>0 below the horizon, depth Z = h/y):
        dx = a*x*y + w*(1+x^2)        dy = a*y^2 + w*x*y
    Far point above the horizon: only the w terms.
    """

    LK = dict(winSize=(21, 21), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))

    def __init__(self):
        self.prev = None
        self.obstacles = None       # looming obstacle points of the last frame
        self.dropped = False        # True when the current frame repeats the previous one
        self.frozen = False         # floor texture frozen by the video codec: speed not observable
        self._skip = 0              # consecutive dropped frames before the latest valid one
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    def _features(self, gray, floor_mask):
        """Corners to track, with their kind: 0 = floor, 1 = far background, 2 = possible obstacle.

        Each kind is searched in its own band of rows only: corner detection is the
        most expensive step here, and it is proportional to the area searched."""
        pts, kinds = [], []
        horizon = int(CY)
        not_floor = np.where(floor_mask > 0, 0, 255).astype(np.uint8)
        regions = ((horizon + 25, H, floor_mask, 350, 0.003),      # floor (not too close to the horizon: y ~ 0)
                   (0, horizon - 10, None, 250, 0.01),              # far background
                   (horizon - 40, H, not_floor, 250, 0.01))         # whatever is not floor
        for kind, (r0, r1, m, n, q) in enumerate(regions):
            p = cv2.goodFeaturesToTrack(gray[r0:r1], maxCorners=n, qualityLevel=q, minDistance=9,
                                        mask=None if m is None else m[r0:r1], blockSize=7)
            if p is not None:
                p = p.reshape(-1, 2)
                p[:, 1] += r0
                pts.append(p)
                kinds.append(np.full(len(p), kind))
        if not pts:
            return np.zeros((0, 2), np.float32), np.zeros(0, int)
        return np.concatenate(pts).astype(np.float32), np.concatenate(kinds)

    def __call__(self, frame_bgr, floor_mask):
        """Returns (a, w, n_floor_inliers, tracks); a and w are None when unreliable."""
        self.obstacles = None
        self.frozen = False
        gray = self.clahe.apply(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
        if self.prev is not None and cv2.absdiff(gray[::4, ::4], self.prev[0][::4, ::4]).mean() < 0.05:
            # Exact/near-exact duplicate frame (RTSP drop): keep self.prev so the next
            # real frame measures motion over the true elapsed span instead of returning 0.
            self.dropped = True
            self._skip += 1
            return None, None, 0, None
        self.dropped = False
        span = self._skip + 1
        self._skip = 0
        prev, self.prev = self.prev, (gray, floor_mask)
        if prev is None:
            return None, None, 0, None
        pgray, pmask = prev
        p0, kind = self._features(pgray, pmask)
        if len(p0) < 12:
            return None, None, 0, None
        p1, st, _ = cv2.calcOpticalFlowPyrLK(pgray, gray, p0, None, **self.LK)
        p0b, stb, _ = cv2.calcOpticalFlowPyrLK(gray, pgray, p1, None, **self.LK)
        ok = (st.ravel() == 1) & (stb.ravel() == 1) & (np.linalg.norm(p0 - p0b, axis=1) < 1.0)
        p0, p1, kind = p0[ok], p1[ok], kind[ok]
        if len(p0) < 12:
            return None, None, 0, None

        # static image => the car is stopped, even if the floor is not visible.
        # Check floor points separately from far background so static far walls don't mask slow forward floor flow.
        disp = np.linalg.norm(p1 - p0, axis=1)
        floor_pts = kind == 0
        floor_static = (not floor_pts.any()) or (float(np.median(disp[floor_pts])) < 0.2)
        moving_scene = int((~floor_pts).sum()) >= 8 and float(np.percentile(disp[~floor_pts], 75)) > 1.0
        if float(np.percentile(disp, 85)) < 0.35 and floor_static and not moving_scene:
            return 0.0, 0.0, 0, (p0, p1, np.ones(len(p0), bool))

        # On a plain dark floor the H.264 encoder skips the floor blocks: their grain stays put on
        # screen while the background moves. That is not "speed 0": drop those points, so the
        # yaw comes from the background and the speed is reported as unknown.
        if moving_scene:
            self.frozen = floor_static
            keep = ~floor_pts | (disp > 0.5)
            p0, p1, kind = p0[keep], p1[keep], kind[keep]
            if len(p0) < 8:
                return None, None, 0, None

        x = (p0[:, 0] - CX) / F_PX
        y = (p0[:, 1] - CY) / F_PX
        d = (p1 - p0) / (F_PX * span)
        on_floor = (y > 0) & (kind == 0)
        yf = np.where(on_floor, y, 0.0)

        # 2 equations per point for 3 unknowns [a, w, q] (forward/h, yaw, pitch):
        #   dx = a*x*yf + w*(1+x^2) + q*x*y
        #   dy = a*yf^2 + w*x*y     + q*(1+y^2)
        A = np.concatenate([
            np.stack([x * yf, 1 + x * x, x * y], 1),
            np.stack([yf * yf, x * y, 1 + y * y], 1),
        ])
        b = np.concatenate([d[:, 0], d[:, 1]])
        use = np.concatenate([kind < 2, kind < 2])        # possible obstacles do not vote
        wgt = use.astype(float)
        sol = np.zeros(3)
        s = 0.3 / F_PX
        # Mild ridge on pitch rate q keeps the solve well-conditioned when no background is visible.
        reg = np.diag([0.0, 0.0, 1e-3])
        for _ in range(10):                                # IRLS, Cauchy weights
            Aw = A * wgt[:, None]
            sol = np.linalg.lstsq(Aw.T @ A + reg, Aw.T @ b, rcond=None)[0]
            r = A @ sol - b
            s = max(1.4826 * np.median(np.abs(r[use])), 0.3 / F_PX)
            wgt = use / (1.0 + (r / (2.0 * s)) ** 2)
        n = len(p0)
        inl = (wgt[:n] > 0.5) & (wgt[n:] > 0.5)
        n_floor = int((inl & on_floor).sum())
        a = float(sol[0]) if n_floor >= 12 and not self.frozen else None      # fewer: blurred image, biased towards 0
        w = float(sol[1]) if inl.sum() >= 12 else None
        q = float(sol[2]) if inl.sum() >= 12 else 0.0
        # A car cannot turn on the spot: a rotation without the matching advance is a frozen floor too.
        if a is not None and w is not None and abs(w) > 0.01 and abs(a) * CAM_HEIGHT_M < 0.6 * abs(w) * MIN_TURN_RADIUS_M:
            a, self.frozen = None, True

        # ---- obstacles from looming -------------------------------------------------
        # Remove the rotation (yaw + pitch); what is left is the flow due to forward motion, which
        # points away from the focus of expansion. Its expansion rate is 1/tau, with
        # tau = frames before contact, so depth Z = (advance per frame) * tau.
        # A point that expands faster than the floor would at that pixel is closer
        # than the floor: it stands above the ground, so it is an obstacle.
        if a is not None and w is not None and a * CAM_HEIGHT_M > 0.008:        # needs ~0.2 m/s
            dtx = d[:, 0] - w * (1 + x * x) - q * x * y
            dty = d[:, 1] - w * x * y - q * (1 + y * y)
            r2 = x * x + y * y
            rad = np.sqrt(np.maximum(r2, 1e-9))
            inv_tau = (dtx * x + dty * y) / np.maximum(r2, 1e-9)
            tang = np.abs(dtx * y - dty * x) / rad
            s_px = s * F_PX
            min_excess = max(1.5, 2.5 * s_px)
            good = (r2 > 0.05 ** 2) & (inv_tau * rad * F_PX > max(0.8, 1.5 * s_px)) & (tang < 0.5 * inv_tau * rad + max(0.5, s_px) / F_PX)
            z = a * CAM_HEIGHT_M / np.maximum(inv_tau, 1e-9)
            height = CAM_HEIGHT_M - y * z                 # height of the point above the floor
            floor_rate = a * np.maximum(y, 0)             # expansion rate of the floor at that pixel
            excess_px = (inv_tau - floor_rate) * rad * F_PX   # extra expansion, in pixels per frame
            obs = (good & (height > 0.012) & (height < 0.20) & (z < 1.5)
                   & (inv_tau > 1.35 * floor_rate) & (excess_px > min_excess))
            self.obstacles = np.stack([p1[obs, 0], p1[obs, 1], z[obs], 1 / inv_tau[obs]], 1)
        return a, w, n_floor, (p0, p1, inl)


class ObstacleFusion:
    """Adds the looming obstacles to the colour-based free-space boundary.

    Each obstacle point has a depth Z; its foot is on the floor at image row
    CY + F*h/Z. The boundary is pulled down to that row around the point's column.
    Isolated points are ignored (at least 4 points at a similar depth), and a
    detection is held for a few frames so one missed frame does not reopen the way.
    """

    HOLD = 4
    CONFIRM = 2

    def __init__(self):
        self.rows = np.zeros(W, np.float32)
        self.age = np.full(W, 99)
        self.hits = np.zeros(W, np.int32)
        self.points = None          # confirmed obstacle points: (u, v, depth m, frames to contact)

    def __call__(self, mask, boundary, obstacles):
        self.age += 1
        self.rows[self.age > self.HOLD] = 0
        self.points = None
        seen_now = np.zeros(W, bool)
        cand_rows = np.zeros(W, np.float32)
        if obstacles is not None and len(obstacles):
            cols = np.clip(obstacles[:, 0].astype(int), 0, W - 1)
            vs = obstacles[:, 1]
            z = obstacles[:, 2]
            rows = np.minimum(CY + F_PX * CAM_HEIGHT_M / np.maximum(z, 0.03), H)
            keep = np.zeros(len(z), bool)
            for i in range(len(z)):
                near = (
                    (np.abs(cols - cols[i]) < 25)
                    & (np.abs(vs - vs[i]) < 90)
                    & (np.abs(z - z[i]) < 0.3 * z[i])
                )
                if near.sum() >= 5:
                    keep[i] = True
                    lo, hi = max(cols[i] - 12, 0), min(cols[i] + 13, W)
                    seen_now[lo:hi] = True
                    cand_rows[lo:hi] = np.maximum(cand_rows[lo:hi], rows[i])
            if keep.any():
                self.points = obstacles[keep]
        self.hits = np.where(seen_now, self.hits + 1, np.where(self.age > self.HOLD, 0, self.hits))
        confirmed = seen_now & (self.hits >= self.CONFIRM)
        upd = confirmed & (cand_rows > self.rows)
        self.rows[upd] = cand_rows[upd]
        self.age[confirmed] = 0
        boundary = np.maximum(boundary, self.rows)
        mask = mask.copy()
        mask[np.arange(H)[:, None] < boundary[None, :]] = 0
        return mask, boundary


# ========================= 3. VEHICLE STATE ==================================
@dataclass
class VehicleState:
    speed: float = 0.0          # m/s, >0 = forward
    yaw_rate: float = 0.0       # rad/s, >0 = left
    steer_deg: float = 0.0      # estimated steering angle, >0 = left
    x: float = 0.0              # integrated odometry (m)
    y: float = 0.0
    theta: float = 0.0
    v_meas: float | None = None  # unfiltered speed of the last image (None = not observable)
    w_meas: float | None = None  # unfiltered yaw rate of the last image
    still: bool | None = None    # StillDetector: True = nothing moved for 0.6 s, None = not known
    measured: bool = False       # True once v_meas / w_meas are filled in by StateFilter
    path: list = field(default_factory=list)

    @property
    def steer_byte(self) -> int:
        """Equivalent steering byte (0x80 = centre, smaller = left)."""
        return int(round(np.clip(128 - self.steer_deg / MAX_STEER_DEG * 64, 0x40, 0xC0)))


class StillDetector:
    """Is the car really at rest? Compares the image with the one 0.6 s earlier, brightness removed.

    Measured on the real car against its true position: mean difference 0.2-0.9 when it is stuck with the
    motor on, above 3 when it drives. The speed read from the floor reads ~0 in both cases."""

    SPAN_S, LIMIT = 0.6, 1.5

    def __init__(self):
        self.hist: deque[tuple[float, np.ndarray]] = deque()
        self.t = 0.0

    def __call__(self, frame_bgr, dt: float) -> bool | None:
        self.t += float(dt)
        small = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (120, 68), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small.astype(np.float32), (0, 0), 1.0)
        self.hist.append((self.t, small))
        while len(self.hist) > 1 and self.hist[1][0] <= self.t - self.SPAN_S:
            self.hist.popleft()
        t_old, old = self.hist[0]
        if self.t - t_old < 0.9 * self.SPAN_S:
            return None
        gain = float(np.median(small)) / max(float(np.median(old)), 1.0)
        return float(np.abs(small - gain * old).mean()) < self.LIMIT


class StateFilter:
    """Exponential smoothing + steering from the bicycle model: delta = atan(L*w/v)."""

    def __init__(self, fps, tau=0.25):
        self.tau = float(tau)
        self.dt = 1.0 / fps
        self.k = 1 - math.exp(-self.dt / self.tau)
        self.s = VehicleState()

    def update(self, a, w, dt: float | None = None):
        s = self.s
        if dt is None:
            dt, k = self.dt, self.k
        else:
            dt = float(np.clip(dt, 0.005, 0.25))
            k = 1.0 - math.exp(-dt / self.tau)
        s.measured = True
        s.v_meas = None if a is None else float(np.clip(a * CAM_HEIGHT_M / dt, -3, 3))
        s.w_meas = None if w is None else float(np.clip(w / dt, -8, 8))
        if a is not None:
            v = float(np.clip(a * CAM_HEIGHT_M / dt, -3, 3))
            s.speed += k * (v - s.speed)
        if w is not None:
            s.yaw_rate += k * (float(np.clip(w / dt, -6, 6)) - s.yaw_rate)
        if abs(s.speed) > 0.08:                            # steering is not observable when stopped
            delta = math.degrees(math.atan(WHEELBASE_M * s.yaw_rate / s.speed))
            s.steer_deg += k * (float(np.clip(delta, -MAX_STEER_DEG, MAX_STEER_DEG)) - s.steer_deg)
        else:
            s.steer_deg *= 1 - k / 2
        s.theta += s.yaw_rate * dt
        s.x += s.speed * math.cos(s.theta) * dt
        s.y += s.speed * math.sin(s.theta) * dt
        s.path.append((s.x, s.y))
        return s


def timestamped_path(path: str | Path, stamp: str | None = None) -> str:
    """Append `_YYYY-MM-DD_HH-MM-SS` before the extension and ensure the parent directory exists."""
    p = Path(path)
    if p.parent != Path("."):
        p.parent.mkdir(parents=True, exist_ok=True)
    tag = stamp or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return str(p.with_name(f"{p.stem}_{tag}{p.suffix}"))


def open_writer(path, fps, size=(W, H)):
    """Video writer in H.264 (plays in browsers and most players), falling back to
    the older MPEG-4 codec if H.264 is not available on this machine."""
    for fourcc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if writer.isOpened():
            return writer
    raise SystemExit(f"cannot write {path}")


# ============================== OVERLAY ======================================
def draw_overlay(frame, mask, boundary, state, tracks, moving_ok, obstacles=None):
    out = frame.copy()
    green = np.zeros_like(out)
    green[:, :, 1] = 255
    m = mask > 0
    out[m] = cv2.addWeighted(out, 0.65, green, 0.35, 0)[m]
    pts = np.stack([np.arange(0, W, 4), boundary[::4]], 1).astype(np.int32)
    cv2.polylines(out, [pts], False, (0, 255, 255), 2)
    cv2.line(out, (0, int(CY)), (W, int(CY)), (255, 255, 255), 1)

    if tracks is not None:
        p0, p1, inl = tracks
        for a, b, i in zip(p0.astype(int), p1.astype(int), inl):
            cv2.line(out, tuple(a), tuple(b), (0, 200, 255) if i else (0, 0, 255), 1)

    if obstacles is not None and len(obstacles):
        for u, v, z, tau in obstacles:
            cv2.circle(out, (int(u), int(v)), 5, (0, 0, 255), -1)
        i = int(np.argmin(obstacles[:, 2]))
        cv2.putText(out, f"obstacle {obstacles[i, 2]:.2f} m", (W // 2 - 130, H - 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # indicator panel
    cv2.rectangle(out, (10, 10), (330, 150), (0, 0, 0), -1)
    col = (255, 255, 255) if moving_ok else (120, 120, 120)
    cv2.putText(out, f"speed   {state.speed:+.2f} m/s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    cv2.putText(out, f"yaw     {math.degrees(state.yaw_rate):+5.0f} deg/s", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    cv2.putText(out, f"steer   {state.steer_deg:+5.1f} deg", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    cv2.putText(out, f"byte    {state.steer_byte} (0x{state.steer_byte:02X})", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    c, r = (270, 80), 42                                   # steering wheel
    cv2.circle(out, c, r, (255, 255, 255), 3)
    ang = math.radians(-state.steer_deg * 3)               # x3 so it is readable
    for da in (0, math.pi * 2 / 3, -math.pi * 2 / 3):
        e = (int(c[0] + r * math.sin(ang + da)), int(c[1] - r * math.cos(ang + da)))
        cv2.line(out, c, e, (0, 255, 255) if da == 0 else (255, 255, 255), 3)

    # free distance at the centre
    centre = centre_free_m(boundary)
    txt = f"free ahead: {centre:.2f} m" if math.isfinite(centre) else "free ahead: > horizon"
    cv2.putText(out, txt, (W // 2 - 130, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # mini-map of the trajectory (top view, forward = up)
    mx, my, ms = W - 170, 10, 160
    cv2.rectangle(out, (mx, my), (mx + ms, my + ms), (0, 0, 0), -1)
    if len(state.path) > 1:
        p = np.array(state.path)
        span = max(np.ptp(p[:, 0]), np.ptp(p[:, 1]), 0.5)
        q = (p - p.mean(0)) / span * (ms - 20)
        q = np.stack([mx + ms / 2 - q[:, 1], my + ms / 2 - q[:, 0]], 1).astype(np.int32)
        cv2.polylines(out, [q], False, (0, 255, 0), 1)
        cv2.circle(out, tuple(q[-1]), 3, (0, 0, 255), -1)
    return out


# ================================ MAIN =======================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="video file or RTSP URL")
    ap.add_argument("--out", help="annotated video (.mp4)")
    ap.add_argument("--csv", help="per-frame measurements")
    ap.add_argument("--fisheye", type=float, default=0.0, help="barrel distortion strength to undistort (0..1)")
    ap.add_argument("--calib", help="JSON camera calibration file for undistortion")
    ap.add_argument("--no-timestamp", action="store_true", help="keep exact output filenames without date/time suffix")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_path = (args.out if args.no_timestamp else timestamped_path(args.out, stamp)) if args.out else None
    csv_path = (args.csv if args.no_timestamp else timestamped_path(args.csv, stamp)) if args.csv else None
    undistort = CameraUndistorter(args.fisheye, args.calib)
    floor, motion, filt, fuse = FloorDetector(), MotionEstimator(), StateFilter(fps), ObstacleFusion()
    writer = open_writer(out_path, fps) if out_path else None
    rows = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = undistort(cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA))
        mask, boundary = floor(frame)
        a, w, n_floor, tracks = motion(frame, mask)
        mask, boundary = fuse(mask, boundary, motion.obstacles)
        s = filt.update(a, w)
        centre = centre_free_m(boundary)
        rows.append([i, i / fps, s.speed, s.yaw_rate, s.steer_deg, s.steer_byte,
                     float((mask > 0).mean()), centre, n_floor, a is not None])
        if writer or args.show:
            vis = draw_overlay(frame, mask, boundary, s, tracks, a is not None, fuse.points)
            if writer:
                writer.write(vis)
            if args.show:
                cv2.imshow("perception", vis)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
        i += 1
    cap.release()
    if writer:
        writer.release()
        print(f"video saved: {out_path}")
    if csv_path:
        with open(csv_path, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["frame", "t", "speed_mps", "yaw_rate_rps", "steer_deg", "steer_byte",
                         "floor_frac", "free_centre_m", "n_floor_inliers", "speed_valid"])
            wr.writerows(rows)
        print(f"csv saved:   {csv_path}")
    print(f"{i} frames processed")


if __name__ == "__main__":
    main()
