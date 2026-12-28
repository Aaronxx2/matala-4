"""Regression tests for perception, latency-compensated autopilot, and physics bridge.

Run fast unit tests:
    python test_regression.py

Run full end-to-end simulator integration benchmarks as well:
    python test_regression.py --integration
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import cv2
import numpy as np

from autopilot import (
    CANDIDATES_DEG,
    REVERSE_KNOWN_S,
    THR_BACK,
    Autopilot,
    commands_to_percent,
    free_length,
    free_lengths_all,
    scurve_points,
    steer_to_car,
)
from calibrate_car import build_packet, calibrate_camera_from_points, load_calib, save_calib
from dash_pilot import DashPilot
from drive_auto import CORNER_BOOST, THR_LIMIT, THR_REVERSE, CarDriver, compute_watchdog_command
from ground_map import CELL_M, GroundMap, RoadReader, wrap
from lane_pilot import LanePilot
from perception import (
    CX,
    CY,
    F_PX,
    H,
    W,
    CameraUndistorter,
    FloorDetector,
    MotionEstimator,
    ObstacleFusion,
    StateFilter,
    StillDetector,
    VehicleState,
    draw_lane_and_controls,
    lane_centerline,
    timestamped_path,
)
from simulator import CarSim, DEFAULT_FISHEYE, DEFAULT_LATENCY_MS, MAT_WIDTH_M
import web_app

RUN_INTEGRATION = os.environ.get("RUN_INTEGRATION", "").lower() in ("1", "true", "yes")


class TestPerceptionUnit(unittest.TestCase):
    def test_undistort_inverts_simulator_fisheye(self):
        # Build a synthetic pinhole test image with bright grid lines on dark background.
        pinhole = np.zeros((H, W, 3), np.uint8)
        for x in range(80, W, 80):
            cv2.line(pinhole, (x, 0), (x, H - 1), (220, 220, 220), 2)
        for y in range(60, H, 60):
            cv2.line(pinhole, (0, y), (W - 1, y), (220, 220, 220), 2)

        f_render, dist_maps = CarSim._build_fisheye_lut(DEFAULT_FISHEYE)
        self.assertIsNotNone(dist_maps)
        # Render pinhole image scaled to f_render (matching simulator's internal projection),
        # apply barrel distortion, then rectify with CameraUndistorter.
        scale = f_render / F_PX
        M = np.array(
            [[scale, 0.0, CX * (1.0 - scale)], [0.0, scale, CY * (1.0 - scale)]],
            dtype=np.float32,
        )
        prerender = cv2.warpAffine(pinhole, M, (W, H), flags=cv2.INTER_LINEAR)
        distorted = cv2.remap(prerender, dist_maps[0], dist_maps[1], cv2.INTER_LINEAR)

        undistort = CameraUndistorter(DEFAULT_FISHEYE)
        recovered = undistort(distorted)

        # Correlation with original pinhole grid should jump sharply after undistortion.
        p = pinhole[60:-60, 80:-80, 0].astype(np.float32).ravel()
        d = distorted[60:-60, 80:-80, 0].astype(np.float32).ravel()
        r = recovered[60:-60, 80:-80, 0].astype(np.float32).ravel()
        corr_dist = float(np.corrcoef(p, d)[0, 1])
        corr_rec = float(np.corrcoef(p, r)[0, 1])
        self.assertGreater(corr_rec, 0.80)
        self.assertGreater(corr_rec, corr_dist + 0.40)

    def test_undistort_loads_json_calib(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "barrel.json")
            with open(p1, "w", encoding="utf-8") as f:
                json.dump({"fisheye": 0.45}, f)
            u1 = CameraUndistorter(calib_path=p1)
            self.assertIsNotNone(u1._maps)

            p2 = os.path.join(tmp, "opencv.json")
            K = [[F_PX, 0.0, CX], [0.0, F_PX, CY], [0.0, 0.0, 1.0]]
            with open(p2, "w", encoding="utf-8") as f:
                json.dump({"camera_matrix": K, "dist_coeffs": [-0.25, 0.05, 0.0, 0.0, 0.0]}, f)
            u2 = CameraUndistorter(calib_path=p2)
            self.assertIsNotNone(u2._maps)

    def test_duplicate_frame_detection_and_span(self):
        rng = np.random.default_rng(42)
        base = rng.integers(40, 215, (H, W, 3), dtype=np.uint8)
        base = cv2.GaussianBlur(base, (5, 5), 0)
        mask = np.zeros((H, W), np.uint8)
        mask[int(CY) + 20 :, :] = 255

        # Pure horizontal shift simulates a pure yaw rotation w = dx / F_PX.
        shift_px = 6.0
        M = np.array([[1.0, 0.0, shift_px], [0.0, 1.0, 0.0]], dtype=np.float32)
        shifted = cv2.warpAffine(base, M, (W, H), borderMode=cv2.BORDER_REPLICATE)

        # Reference yaw with span=1 (no dropped frames).
        ref_motion = MotionEstimator()
        ref_motion(base, mask)
        _, w_direct, _, _ = ref_motion(shifted, mask)
        self.assertIsNotNone(w_direct)

        motion = MotionEstimator()
        motion(base, mask)
        self.assertFalse(motion.dropped)

        # Two consecutive duplicate frames (RTSP drop).
        for _ in range(2):
            a, w, _, _ = motion(base.copy(), mask)
            self.assertTrue(motion.dropped)
            self.assertIsNone(a)
            self.assertIsNone(w)

        # Next distinct frame covers span=3 frames, so per-frame yaw must equal w_direct / 3.
        _, w_span, _, _ = motion(shifted, mask)
        self.assertFalse(motion.dropped)
        self.assertIsNotNone(w_span)
        self.assertAlmostEqual(w_span, w_direct / 3.0, delta=abs(w_direct) * 0.05)

    def test_vectorized_free_lengths_matches_scalar(self):
        boundary = np.full(W, CY + 60.0, dtype=np.float32)
        boundary[:250] = CY + 140.0
        boundary[700:] = CY + 120.0
        for pose in ((0.0, 0.0, 0.0), (0.05, 0.14, 0.20), (-0.04, 0.10, -0.15)):
            vec = free_lengths_all(boundary, pose)
            scalar = np.array([free_length(boundary, float(d), pose) for d in CANDIDATES_DEG])
            np.testing.assert_allclose(vec, scalar, atol=1e-6)

    def test_smith_predictor_rollout(self):
        pilot = Autopilot(fps=25.0, latency_ms=200.0)
        for _ in range(5):
            pilot._cmd_hist.append((15.0, 0.6))
        st = VehicleState(speed=0.6, steer_deg=15.0)
        x_left, z_fwd, th = pilot._predict_pose(st)
        self.assertGreater(z_fwd, 0.08)
        self.assertGreater(x_left, 0.01)
        self.assertGreater(th, 0.15)

        pilot_rev = Autopilot(fps=25.0, latency_ms=200.0)
        for _ in range(5):
            pilot_rev._cmd_hist.append((0.0, -0.3))
        x_l, z_f, th_r = pilot_rev._predict_pose(VehicleState(speed=-0.3, steer_deg=0.0))
        self.assertLess(z_f, -0.04)
        self.assertAlmostEqual(x_l, 0.0, places=5)
        self.assertAlmostEqual(th_r, 0.0, places=5)

    def test_scurve_and_obstacle_memory_blind_spot(self):
        # Symmetric S-curve shifts laterally and ends parallel to forward axis (constant lateral offset).
        xr, z = scurve_points(24.0, math.radians(45.0))
        self.assertLess(xr[-1], -0.05)  # left turn (>0) shifts to negative x_right
        self.assertAlmostEqual(float(xr[-1]), float(xr[-2]), places=4)
        self.assertGreater(float(z[-1] - z[-2]), 0.025)

        # Persistent obstacle memory: narrow centered notch is memorized & propagated, edge notch & stain ignored.
        pilot = Autopilot(fps=25.0, latency_ms=0.0)
        b_open = np.full(W, CY + 40.0, dtype=np.float32)
        b_pole = b_open.copy()
        b_pole[460:500] = CY + 120.0  # narrow obstacle notch near center (~0.18 m ahead)
        b_pole[:40] = CY + 140.0      # image-edge dip (must be ignored as road edge)
        st = VehicleState(speed=0.5, steer_deg=0.0)
        # Confirmed after 2 frames with no floor behind the notch
        seen_empty = np.zeros((H, W), np.uint8)
        pilot._predict_pose(st)
        pilot._update_obstacles(b_pole, seen_empty, dropped=False)
        pilot._update_obstacles(b_pole, seen_empty, dropped=False)
        self.assertEqual(len(pilot._obs_mem), 1)
        self.assertGreaterEqual(pilot._obs_mem[0][4], 2.0)
        # Once the pole leaves the camera FOV, memory keeps it and propagates it closer along -z.
        z_before = pilot._obs_mem[0][1]
        pilot._update_obstacles(b_open, seen_empty, dropped=False)
        self.assertEqual(len(pilot._obs_mem), 1)
        self.assertLess(pilot._obs_mem[0][1], z_before)

        # Flat floor stain (floor visible right behind notch) must NOT be memorized as an obstacle.
        pilot_stain = Autopilot(fps=25.0, latency_ms=0.0)
        seen_all = np.full((H, W), 255, np.uint8)
        pilot_stain._predict_pose(st)
        pilot_stain._update_obstacles(b_pole, seen_all, dropped=False)
        self.assertEqual(len(pilot_stain._obs_mem), 0)

    def test_timestamped_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "sub", "auto_monaco.mp4")
            stamped = timestamped_path(p, stamp="2026-12-02_11-20-00")
            self.assertTrue(stamped.endswith(os.path.join("sub", "auto_monaco_2026-12-02_11-20-00.mp4")))
            self.assertTrue(os.path.isdir(os.path.join(tmp, "sub")))

    def test_lane_centerline_and_control_percentages(self):
        # Synthetic curved lane shifting right as it goes toward the horizon.
        mask = np.zeros((H, W), np.uint8)
        for r in range(int(CY) + 10, H):
            frac = (H - r) / float(H - int(CY))
            cx = int(W * 0.5 + 120.0 * frac)
            mask[r, max(0, cx - 100) : min(W, cx + 100)] = 255
        pts = lane_centerline(mask)
        self.assertGreater(len(pts), 15)
        # Bottom point near image center, far point shifted right.
        self.assertAlmostEqual(int(pts[0, 0]), W // 2, delta=20)
        self.assertGreater(int(pts[-1, 0]), W // 2 + 80)

        w_center, s_stop = commands_to_percent(0x80, 0.0, 128)
        self.assertAlmostEqual(w_center, 50.0, places=2)
        self.assertAlmostEqual(s_stop, 0.0, places=2)
        w_left, _ = commands_to_percent(0x40, 0.6, 148)
        w_right, s_half = commands_to_percent(0xC0, 0.6, 148)
        self.assertAlmostEqual(w_left, 0.0, places=2)
        self.assertAlmostEqual(w_right, 100.0, places=2)
        self.assertAlmostEqual(s_half, 50.0, places=2)

        vis = draw_lane_and_controls(np.zeros((H, W, 3), np.uint8), pts, 55.0, 60.0, extra_text="AUTO")
        self.assertEqual(vis.shape, (H, W, 3))
        self.assertGreater(int(vis.sum()), 0)

        # Watchdog forces neutral stop when RTSP stalls > timeout.
        s_ok, t_ok, trip_ok = compute_watchdog_command(0.1, True, 140, 150)
        self.assertFalse(trip_ok)
        self.assertEqual((s_ok, t_ok), (140, 150))
        s_bad, t_bad, trip_bad = compute_watchdog_command(0.8, True, 140, 150)
        self.assertTrue(trip_bad)
        self.assertEqual((s_bad, t_bad), (128, 128))

    def test_reverse_is_short_cancellable_exits_early_and_presteers(self):
        # 1) Early forward turn: when straight ahead is short (0.21 m) and left is open (0.60 m),
        #    the planner must turn forward instead of driving straight into the edge.
        pilot = Autopilot(fps=25.0, stop_m=0.10, latency_ms=0.0)
        u = np.arange(W, dtype=np.float32)
        depth = np.interp(u, [0, W * 0.35, W * 0.55, W - 1], [0.65, 0.50, 0.21, 0.14])
        b_turn = np.clip(CY + F_PX * 0.033 / depth, CY + 1.0, float(H)).astype(np.float32)
        mask_ok = np.zeros((H, W), np.uint8)
        mask_ok[int(CY) + 40 :, :] = 255
        st = VehicleState(speed=0.15, steer_deg=0.0)
        s_byte, t_byte = pilot.decide(mask_ok, b_turn, st)
        self.assertGreater(t_byte, 128)
        self.assertLess(s_byte, 120, "should steer left early instead of driving straight into the close edge")

        # 2) Single reverse pulse is strictly short (<= 0.40 s = 10 frames) and settles before retrying.
        pilot_blk = Autopilot(fps=25.0, stop_m=0.10, latency_ms=0.0)
        b_wall = np.full(W, H - 5.0, np.float32)
        mask_empty = np.zeros((H, W), np.uint8)
        run = max_run = 0
        for _ in range(50):
            _, thr = pilot_blk.decide(mask_empty, b_wall, VehicleState(speed=0.0, steer_deg=0.0))
            if thr < 128:
                run += 1
                max_run = max(max_run, run)
            else:
                run = 0
        self.assertGreater(max_run, 0)
        self.assertLessEqual(max_run, 10, f"single blind reverse pulse too long ({max_run} frames)")

        # 3) Turned reverse exits early as soon as space opens up and flips steering toward escape side.
        pilot_exit = Autopilot(fps=25.0, stop_m=0.10, latency_ms=0.0)
        pilot_exit.request_reverse(24.0, duration_s=0.40)  # full left in reverse -> swings nose right
        b_open = np.full(W, CY + 40.0, np.float32)
        rev_count = 0
        for _ in range(10):
            _, thr = pilot_exit.decide(mask_ok, b_open, VehicleState(speed=-0.1, steer_deg=24.0))
            if thr < 128:
                rev_count += 1
            else:
                break
        self.assertLess(rev_count, 8, f"turned reverse should exit early when space is open ({rev_count} frames)")
        self.assertLess(pilot_exit.delta, 0.0, "post-reverse steering must flip to the opened escape side")

        # 4) If the path clears during ESC brake pause, cancel reverse instead of backing blindly.
        pilot_cancel = Autopilot(fps=25.0, stop_m=0.10, latency_ms=0.0)
        pilot_cancel._last_thr = 150
        pilot_cancel.request_reverse(24.0, duration_s=0.35)
        self.assertGreater(pilot_cancel.esc_pause_left, 0)
        _, thr_c = pilot_cancel.decide(mask_ok, b_open, VehicleState(speed=0.1, steer_deg=0.0))
        self.assertGreater(thr_c, 128, "should cancel reverse and drive forward when way clears during ESC pause")


class TestRealRecordingsUnit(unittest.TestCase):
    """Faults found by replaying the recordings of the real car (plain dark mat on a lighter desk)."""

    @staticmethod
    def _scene(floor_l: float, gain: float = 1.0) -> np.ndarray:
        img = np.full((H, W, 3), 150, np.uint8)
        img[int(CY):] = floor_l
        return np.clip(img * gain, 0, 255).astype(np.uint8)

    def test_floor_model_does_not_adopt_another_surface(self):
        floor = FloorDetector()
        for _ in range(10):
            mask, _ = floor(self._scene(36))
        self.assertGreater((mask > 0).mean(), 0.3)
        for _ in range(FloorDetector.RELEARN_FRAMES - 5):            # the nose is over the lighter desk
            mask, _ = floor(self._scene(84))
        self.assertLess((mask > 0).mean(), 0.02, "the desk around the mat must not become floor")
        mask, _ = floor(self._scene(36))
        self.assertGreater((mask > 0).mean(), 0.3, "the mat must still be known afterwards")
        for _ in range(FloorDetector.RELEARN_FRAMES + 10):           # carried elsewhere: learn again in the end
            mask, _ = floor(self._scene(84))
        self.assertGreater((mask > 0).mean(), 0.3)

    def test_floor_model_follows_an_exposure_jump(self):
        floor = FloorDetector()
        for _ in range(10):
            floor(self._scene(100))
        mask, _ = floor(self._scene(100, gain=0.55))                 # whole image darker at once
        self.assertGreater((mask > 0).mean(), 0.3)

    def test_floor_frozen_by_the_codec_is_not_speed_zero(self):
        rng = np.random.default_rng(0)
        grain = cv2.GaussianBlur(rng.integers(20, 70, (H, W, 3), np.uint8), (5, 5), 0)
        wall = cv2.resize(rng.integers(0, 255, (24, 60, 3), np.uint8), (W + 200, H), interpolation=cv2.INTER_NEAREST)
        mask = np.zeros((H, W), np.uint8)
        mask[int(CY) + 20:] = 255
        motion = MotionEstimator()
        for i in range(3):                                           # background slides, floor grain stays put
            img = wall[:, 6 * i: 6 * i + W].copy()
            img[int(CY) + 20:] = grain[int(CY) + 20:]
            a, _, _, _ = motion(img, mask)
        self.assertIsNone(a)
        self.assertTrue(motion.frozen)

    def test_unknown_speed_is_not_stuck_and_observer_uses_the_commands(self):
        pilot = Autopilot(fps=25.0, stop_m=0.10, latency_ms=120.0)
        mask = np.zeros((H, W), np.uint8)
        mask[int(CY) + 40:] = 255
        b_open = np.full(W, CY + 25.0, np.float32)
        for _ in range(75):
            st = VehicleState(speed=0.0, steer_deg=0.0, v_meas=None, w_meas=0.0, measured=True)
            _, thr = pilot.decide(mask, b_open, st)
            self.assertGreater(thr, 128, "moving with an unknown speed must not trigger a reverse")
        self.assertGreater(pilot._pred_vel[0], 0.5 * pilot.v_target)

    def test_reverse_is_longer_only_over_ground_just_driven_on(self):
        def reverse_frames(known_m: float) -> int:
            pilot = Autopilot(fps=25.0, stop_m=0.10, latency_ms=0.0)
            pilot._back_room = known_m
            b_wall, mask = np.full(W, H - 5.0, np.float32), np.zeros((H, W), np.uint8)
            thr, n = THR_BACK, 0
            pilot.request_reverse(24.0, duration_s=0.32)
            while thr < 128 and n < 100:
                n += 1
                _, thr = pilot.decide(mask, b_wall, VehicleState())
            return n
        blind, known = reverse_frames(0.0), reverse_frames(0.30)
        self.assertLessEqual(blind, 10)
        self.assertGreater(known, blind)
        self.assertLessEqual(known, int(REVERSE_KNOWN_S * 25) + 2)

    def test_steering_byte_for_the_real_servo(self):
        self.assertEqual(steer_to_car(128, 74, 16), 128)
        self.assertEqual((steer_to_car(64, 74, 16), steer_to_car(192, 74, 16)), (54, 202))
        self.assertGreater(steer_to_car(134, 74, 16), 128 + 16, "a small correction must leave the deadzone")
        self.assertEqual(steer_to_car(100), 100)                     # no measured span: unchanged

    def test_measured_steering_map(self):
        """The real car turns twice as much to the right as to the left: the map must give the angle asked for."""
        steer_map = [[-74, -10.5], [-43, -5.8], [0, 1.2], [14, 5.4], [43, 15.2], [74, 27.3]]
        off, deg = np.array(steer_map).T
        for want in (-9.0, -4.0, 0.0, 4.0, 12.0, 25.0):              # > 0 = right
            byte = 128 + want / (10.5 if want < 0 else 27.3) * 64
            car = steer_to_car(round(byte), 74, 16, steer_map, 10.5, 27.3)
            self.assertAlmostEqual(float(np.interp(car - 128, off, deg)), want, delta=0.5)

    def test_still_detector(self):
        """Motor on, floor reading 0 m/s: only the picture tells a stuck car from a moving one."""
        rng = np.random.default_rng(0)
        room = cv2.GaussianBlur(rng.integers(0, 255, (H, W * 2, 3), np.uint8), (0, 0), 12)
        room = cv2.normalize(room, None, 0, 255, cv2.NORM_MINMAX)
        for px_per_frame, expected in ((0, True), (6, False)):
            det = StillDetector()
            for i in range(30):
                img = room[:, i * px_per_frame:i * px_per_frame + W].astype(np.float32) * (1 + 0.004 * i)   # exposure drifts
                still = det(np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8), 0.04)
                if i < 10:
                    self.assertIsNone(still)
            self.assertEqual(still, expected)

    def test_useless_flow_speed_is_ignored(self):
        """flow_speed=False: a picture that always reads 0 m/s must not pull the model down."""
        speeds = []
        for flow in (True, False):
            pilot = Autopilot(25.0, latency_ms=175.0, flow_speed=flow)
            state = VehicleState(measured=True, v_meas=0.0, w_meas=0.0, still=False)
            for _ in range(60):
                pilot._observe(state, False)
                pilot._cmd_hist.append((0.0, 0.25))
                pilot._dt_hist.append(0.04)
            speeds.append(pilot._obs_v)
        self.assertLess(speeds[0], 0.20)
        self.assertAlmostEqual(speeds[1], 0.25, delta=0.02)


class TestCarDriverUnit(unittest.TestCase):
    """The program that drives the real car (drive_auto.py), without the car."""

    def test_measured_calibration_is_the_default(self):
        car = CarDriver()
        self.assertEqual(car.locks, (10.5, 27.3))
        self.assertAlmostEqual(car.pilot.latency_s, 0.175)
        self.assertFalse(car.pilot.flow_speed)
        self.assertEqual([car.to_car(w, 128, 0.0) for w in (64, 192)], [(54, 128), (202, 128)])

    def test_throttle_stays_within_the_limits(self):
        for limit in (26, 30, 200):
            car = CarDriver(max_throttle=limit)
            top = 128 + min(limit + CORNER_BOOST, THR_LIMIT)
            for wheel in range(64, 193, 8):
                forward = [car.to_car(wheel, 150, v)[1] for v in (0.0, 0.18, 0.3, 0.55, 1.2)]
                self.assertEqual(forward, sorted(forward))
                self.assertTrue(128 < forward[0] and forward[-1] <= top)
                self.assertTrue(128 - THR_REVERSE - 3 <= car.to_car(wheel, 100, 0.0)[1] <= 128 - THR_REVERSE)
                self.assertEqual(car.to_car(wheel, 128, 0.5)[1], 128)

    def test_never_forward_with_the_nose_against_a_wall(self):
        car = CarDriver()
        img = np.random.default_rng(0).integers(90, 110, (H, W, 3), np.uint8)
        thr = []
        for _ in range(40):
            car.see(img, 0.04)
            car.mask, car.boundary = np.zeros((H, W), np.uint8), np.full(W, H - 1, car.boundary.dtype)      # no floor in view
            thr.append(car.drive()[1])
        self.assertLessEqual(max(thr), 128)
        self.assertLess(min(thr), 128)                                                    # ... and it backs out
        car.engage()
        self.assertEqual((car.low_floor, car.pilot.recoveries, car.v_cmd), (0, 0, 0.0))


class TestWebAppUnit(unittest.TestCase):
    """The phone app (web_app.py): who may drive, and when the car has to stop."""

    def setUp(self):
        self.now = 100.0
        patch = mock.patch.object(web_app.time, "perf_counter", lambda: self.now)
        patch.start()
        self.addCleanup(patch.stop)
        self.race = web_app.Race(record=False)
        self.race.set_ready(True, "Ready to race")

    def test_race_stops_when_time_is_up_or_the_phone_is_gone(self):
        self.assertFalse(self.race.start(999))
        self.assertTrue(self.race.start(15))
        self.assertFalse(self.race.start(15))                    # already racing
        self.now += 2.0
        self.race.tick(2.0)
        self.assertTrue(self.race.running)
        self.now += 1.0                                          # 3 s without any news from the phone
        self.race.tick(3.0)
        self.assertFalse(self.race.running)
        self.race.start(15)
        self.race.tick(15.0)
        self.assertEqual((self.race.running, self.race.state()["message"]), (False, "Time is up"))

    def test_no_human_in_the_loop_during_a_race(self):
        self.assertTrue(self.race.drive(-3.0, 1.0))
        self.assertEqual(self.race.by_hand(), (-1.0, 1.0))
        self.now += 0.5                                          # button released, or phone gone
        self.assertIsNone(self.race.by_hand())
        self.race.drive(1.0, 1.0)
        self.race.start(15)
        self.assertIsNone(self.race.by_hand())
        self.assertFalse(self.race.drive(1.0, 1.0))

    def test_page_needs_no_internet(self):
        page = (web_app.HERE / "web_app.html").read_text(encoding="utf-8")
        self.assertNotIn("http", page)
        url = "http://192.168.1.20:8000/?k=AbC_12-x"
        image = cv2.imdecode(np.frombuffer(web_app.qr_png(url), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(cv2.QRCodeDetector().detectAndDecode(image)[0], url)


class TestVideoGap(unittest.TestCase):
    """No image for a while during a race: the car waits, then goes on by itself."""

    def race_with_gap(self, gap_s: float, stop_during_gap: bool = False):
        """The driving loop of the real car, with a video that stops for `gap_s` -> race, commands (time, throttle), images seen."""
        t0, sent, seen = time.perf_counter(), [], []
        race = web_app.Race(record=False)
        image = np.zeros((web_app.H, web_app.W, 3), np.uint8)

        class Video:
            def __init__(self, source):
                self.seq, self.ts = 0, t0

            def get_latest(self):
                t = time.perf_counter() - t0
                late = 0.5 + gap_s <= t < 0.55 + gap_s                 # the late images come first, all together
                if not 0.5 <= t < 0.5 + gap_s and time.perf_counter() - self.ts >= (0.004 if late else 0.035):
                    self.seq, self.ts = self.seq + 1, time.perf_counter()
                return image, self.ts, self.seq

            def close(self):
                pass

        class Car:
            wheel, v_cmd, deadzone, mps_per_unit, frame = 128, 0.2, 16.7, 0.03, image
            held = 0

            def see(self, raw, dt):
                seen.append((time.perf_counter() - t0, dt))

            def engage(self):
                pass

            def drive(self):
                return 128, 150

            def hold(self, after):
                self.held += 1

            def centerline(self):
                return np.zeros((0, 2), np.int32)

        car = Car()
        with mock.patch.object(web_app, "LatestFrameGrabber", Video), mock.patch.object(web_app, "make_driver", lambda a: car), \
                mock.patch.object(web_app, "stop_car"), \
                mock.patch.object(web_app, "send_drive", lambda s, ip, port, steer, thr: sent.append((time.perf_counter() - t0, thr))):
            loop = threading.Thread(target=web_app.drive_car, args=(race, mock.Mock(rtsp="", ip="", port=0)))
            loop.start()
            while not race.start(15):
                time.sleep(0.005)
            while time.perf_counter() - t0 < 1.1 + gap_s:
                race.state()                                            # the phone is there
                if stop_during_gap and time.perf_counter() - t0 > 0.9:
                    race.stop()
                time.sleep(0.02)
            running = race.running
            race.quit = True
            loop.join()
        return running, car, [(t, thr) for t, thr in sent if t < 1.05 + gap_s], seen

    def test_the_car_waits_and_goes_on(self):
        running, car, sent, seen = self.race_with_gap(1.2)
        self.assertTrue(running)
        self.assertEqual(car.held, 1)
        self.assertTrue(all(thr == 150 for t, thr in sent if 0.2 < t < 0.7))                # not for a short gap
        self.assertEqual({thr for t, thr in sent if 0.95 < t < 1.75}, {128})                # waits, late images included
        self.assertTrue(all(thr == 150 for t, thr in sent if t > 2.1))
        self.assertAlmostEqual(max(dt or 0.0 for _, dt in seen), 1.2 + web_app.SETTLE_S, delta=0.12)   # the pilot knows how long

    def test_a_short_gap_changes_nothing(self):
        running, car, sent, _ = self.race_with_gap(0.2)
        self.assertEqual((running, car.held), (True, 0))
        self.assertEqual({thr for t, thr in sent if t > 0.2}, {150})

    def test_stopped_from_the_phone_during_the_gap(self):
        running, _, sent, _ = self.race_with_gap(0.9, stop_during_gap=True)
        self.assertFalse(running)
        self.assertEqual({thr for t, thr in sent if t > 0.95}, {128})

    def test_the_pilot_knows_that_the_car_has_stopped(self):
        car = DashPilot()
        image = np.full((web_app.H, web_app.W, 3), 200, np.uint8)
        for _ in range(20):
            car.see(image, 0.04)
            car.sent.append((car.clock, 0.0, 128 + 24))
            car.told = True
        speed, period = car.speed, car.period
        car.hold(0.3)
        far = car.blind
        car.see(image, 1.5)
        self.assertGreater(speed, 0.1)
        self.assertLess(abs(car.speed), 0.01)
        self.assertEqual(car.period, period)                                               # a gap is not a slow computer
        self.assertTrue(0.05 < car.blind - far < 0.20, car.blind - far)                     # 0.3 s, and the delay of the command


class TestClassMatUnit(unittest.TestCase):
    """The play mat of the course ("tapis" world)."""

    def test_simulated_lens_is_the_one_the_driver_corrects(self):
        clean = dict(init_physics=False, stream_degrade=0.0, visual_realism=0.0)
        real, ideal = CarSim("tapis", **clean), CarSim("tapis", fisheye=0.0, **clean)
        seen = CameraUndistorter(0.0, real.calib)(real._render_mat())
        a, b = (cv2.GaussianBlur(im, (0, 0), 3)[290:, 60:-60].astype(float) for im in (seen, ideal._render_mat()))
        self.assertLess(float(np.abs(a - b).mean()), 4.0)
        shifted = np.roll(b, 12, axis=1)                      # the test does notice a small shift
        self.assertGreater(float(np.abs(a - shifted).mean()), 2 * float(np.abs(a - b).mean()))

    def test_only_the_road_followed_from_end_to_end_counts_as_a_lap(self):
        sim = CarSim("tapis", init_physics=False)
        line = sim.track
        for k in range(0, len(line) + 1, 5):
            (sim.x, sim.y), ahead = line[k % len(line)], line[(k + 3) % len(line)]
            sim.theta = math.atan2(ahead[1] - sim.y, ahead[0] - sim.x)
            sim._follow_road()
            self.assertTrue(sim.truth["on_track"], f"centre line at {k} cm")
        self.assertAlmostEqual(sim.truth["laps"], 1.0, delta=0.01)
        # over the kerb, on the next stretch of road: no progress, and out of the lane
        d = np.hypot(*(line - line[0]).T)
        far = (np.arange(len(line)) > 60) & (np.arange(len(line)) < len(line) - 60)
        sim.x, sim.y = line[int(np.argmin(np.where(far, d, 9.0)))]
        sim._follow_road()
        self.assertAlmostEqual(sim.truth["laps"], 1.0, delta=0.05)
        self.assertFalse(sim.truth["on_track"])

    def test_mat_size(self):
        sim = CarSim("tapis", init_physics=False)
        self.assertAlmostEqual(len(sim.track) * 0.01, 5.35 * MAT_WIDTH_M, delta=0.05)    # length of a lap


class TestLanePilotUnit(unittest.TestCase):
    """The pilot for narrow roads (ground_map.py and lane_pilot.py)."""

    @staticmethod
    def follow_road(sim, ground, images, seed=0):
        """Moves the simulated car along the road, 1 cm per image -> true positions, positions found."""
        rng, line, true, found = np.random.default_rng(seed), sim.track, [], []
        for k in range(images):
            (sim.x, sim.y), a, b = line[k], line[k - 4], line[k + 4]
            sim.theta, sim.speed = math.atan2(b[1] - a[1], b[0] - a[0]) + 0.1 * math.sin(k / 15), 0.25
            now = np.array([sim.x, sim.y, sim.theta])
            dist = float(np.hypot(*(now - true[-1])[:2])) * (1 + rng.normal(0, 0.1)) if true else 0.0      # odometry: 10 % off
            turn = wrap(now[2] - true[-1][2]) if true else 0.0
            th = ground.pose[2]
            ground.update(sim._render_stream(), dist * math.cos(th), dist * math.sin(th), turn)
            true.append(now)
            found.append(ground.pose.copy())
        return np.array(true), np.array(found)

    def test_finds_its_position_on_the_ground_it_draws(self):
        sim = CarSim("tapis", seed=4, init_physics=False)
        ground = GroundMap(CameraUndistorter(0.0, sim.calib))
        true, found = self.follow_road(sim, ground, 110)
        real, read = (float(np.hypot(*(p[-1] - p[10])[:2])) for p in (true, found))
        self.assertAlmostEqual(read, real, delta=0.05 * real)
        turned = [math.degrees(wrap(p[-1][2] - p[10][2])) for p in (true, found)]
        self.assertAlmostEqual(turned[1], turned[0], delta=9.0)                  # on 87 degrees

    def test_finds_how_the_camera_leans(self):
        sim = CarSim("tapis", seed=2, init_physics=False)
        sim.camera_lean = tuple(np.radians((-1.5, 1.8)))
        sim._build_mat_view()
        ground = GroundMap(CameraUndistorter(0.0, sim.calib))                   # starts with a straight camera
        self.follow_road(sim, ground, 120)
        pitch, roll = ground.camera_tilt_deg()
        self.assertAlmostEqual(pitch, -1.5, delta=0.6)
        self.assertAlmostEqual(roll, 1.8, delta=0.8)

    def test_a_line_is_a_border_but_road_markings_are_not(self):
        ground = GroundMap(CameraUndistorter())
        ground.color[:], ground.weight[:] = (60, 52, 50), 1.0                    # dark road
        ground.color[40:44, 20:260] = 215                                        # white line along the road
        ground.color[90:98, 20:260] = (40, 40, 200)                              # red kerb
        for x in range(20, 250, 16):
            ground.color[66:69, x:x + 8] = 215                                   # dashes
        for i in range(8):
            for j in range(3):
                if (i + j) % 2:
                    ground.color[150 + 5 * i:155 + 5 * i, 100 + 5 * j:105 + 5 * j] = 235        # chequered line
        reader = RoadReader()
        reader.road = reader.lab(np.array([[(60, 52, 50)]], np.float32))[0, 0]
        border, known = reader.read(ground)
        self.assertTrue(known.all())
        self.assertGreater(border[41:43, 30:250].mean(), 0.95)
        self.assertGreater(border[92:96, 30:250].mean(), 0.95)
        self.assertEqual(int(border[56:80].sum()), 0)
        self.assertLess(border[145:195, 95:120].mean(), 0.05)

    def test_reverse_undoes_forward(self):
        start = (0.1, -0.2, 0.7)
        for angle in (-10.5, 4.0, 27.3):
            there = LanePilot._move(*start, 0.05, angle)
            back = LanePilot._move(*there, -0.05, angle)
            np.testing.assert_allclose(back, start, atol=1e-9)
        x, y, th = LanePilot._move(0.0, 0.0, 0.0, 0.0775 * math.pi / 2, 27.3)   # measured circle: 7.75 cm at full right lock
        self.assertAlmostEqual(math.degrees(th), -90.0, delta=2.0)

    def test_drives_on_the_mat_and_stops_when_it_sees_no_road(self):
        for seed in (5, 8):                                                      # the end of the chequered line is in view
            sim = CarSim("tapis", seed=seed, init_physics=False, real_car=True)
            car = LanePilot()
            (sim.x, sim.y), b = sim.track[0], sim.track[5]
            sim.theta = math.atan2(b[1] - sim.y, b[0] - sim.x)
            for _ in range(4):
                car.see(sim._render_stream(), 0.04)
                throttle = car.drive()[1]
                self.assertGreater(throttle, 128 + car.deadzone)
                self.assertLessEqual(throttle, 128 + 34)
            self.assertGreaterEqual(len(car.centerline()), 3)
        car.engage()
        for _ in range(4):
            car.see(np.full((H, W, 3), 90, np.uint8), 0.04)
            command = car.drive()
        car.reader.road = None
        self.assertEqual(car.drive()[1], 128)

    def test_by_hand(self):
        car = LanePilot()
        self.assertEqual([car.to_car(w, 128, 0.0) for w in (64, 192)], [(54, 128), (202, 128)])
        self.assertTrue(car.to_car(128, 188, 0.25)[1] > 128 > car.to_car(128, 68, 0.25)[1])


class TestPhysicsBridgeUnit(unittest.TestCase):
    def test_context_manager_and_geometric_classification(self):
        with CarSim("lab", latency_ms=0.0, fisheye=0.0, stream_degrade=0.0, visual_realism=0.0, actuator_realism=0.0) as sim:
            self.assertEqual(len(sim._physics._non_obstacle_ids), 1)
            self.assertEqual(len(sim.overhangs), 0)
            sim.step(128, 128)
        self.assertIsNone(sim._physics)

        with CarSim("track", latency_ms=0.0, fisheye=0.0, stream_degrade=0.0, visual_realism=0.0, actuator_realism=0.0) as sim:
            self.assertGreater(len(sim._physics._non_obstacle_ids), 100)
        self.assertIsNone(sim._physics)

    def test_overhangs_are_classified_as_physical_obstacles(self):
        with CarSim("lab", seed=0, visual_realism=1.0, latency_ms=0.0, fisheye=0.0, stream_degrade=0.0, actuator_realism=0.0) as sim:
            self.assertGreater(len(sim.overhangs), 0)
            # Only the floor slab (1 body) should be a non-obstacle; poles, walls, and overhangs are obstacles.
            self.assertEqual(len(sim._physics._non_obstacle_ids), 1)
            frame = sim.step(128, 128)
            self.assertEqual(frame.shape, (H, W, 3))

    def test_actuator_impairments_and_causal_jitter(self):
        sim = CarSim(
            "lab",
            seed=0,
            init_physics=False,
            latency_ms=200.0,
            latency_jitter_ms=80.0,
            actuator_realism=1.0,
            steer_trim_deg=3.0,
            speed_scale=0.85,
        )
        # Disable UDP drops for deterministic deadzone/trim/backlash assertions.
        sim._udp_drop_prob = 0.0
        s_byte, t_byte = sim._apply_actuator_impairments(128, 130)  # +2 <= deadzone (3.0)
        self.assertEqual(t_byte, 128.0)
        # Positive trim (+3 deg left) maps to steer_byte < 128.
        self.assertLess(s_byte, 128.0)
        # Above deadzone, battery speed_scale < 1 reduces effective delta.
        _, t_hi = sim._apply_actuator_impairments(128, 148)
        self.assertGreater(t_hi, 128.0)
        self.assertLess(t_hi - 128.0, 20.0)

        # Causal monotonic jitter: delivered frame marker never goes backwards.
        seen_ids = []
        for k in range(40):
            f = np.full((8, 8, 3), k, dtype=np.uint8)
            out = sim._deliver_delayed_frame(f)
            seen_ids.append(int(out[0, 0, 0]))
        self.assertTrue(all(seen_ids[i] <= seen_ids[i + 1] for i in range(len(seen_ids) - 1)))
        self.assertGreater(seen_ids[-1], 0)


class TestCalibrationToolUnit(unittest.TestCase):
    def test_packet_checksum_and_calib_json_roundtrip(self):
        pkt = build_packet(0x80, 0x8A)
        self.assertEqual(len(pkt), 16)
        self.assertEqual(pkt[14], pkt[9] ^ pkt[10] ^ pkt[11])

        # Synthetic pinhole checkerboard projection -> calibrate -> load in CameraUndistorter.
        cols, rows = 6, 4
        objp = np.zeros((rows * cols, 3), np.float32)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * 0.025
        K_true = np.array([[F_PX, 0.0, CX], [0.0, F_PX, CY], [0.0, 0.0, 1.0]], dtype=np.float64)
        D_true = np.array([-0.18, 0.04, 0.0, 0.0, 0.0], dtype=np.float64)
        objpts, imgpts = [], []
        poses = [
            ([0.05, 0.05, 0.0], [-0.08, -0.05, 0.35]),
            ([-0.25, 0.15, 0.1], [-0.05, -0.06, 0.42]),
            ([0.20, -0.25, -0.1], [-0.09, -0.03, 0.38]),
            ([-0.15, -0.20, 0.25], [-0.04, -0.05, 0.45]),
            ([0.30, 0.10, -0.2], [-0.06, -0.04, 0.40]),
            ([-0.10, 0.30, 0.15], [-0.07, -0.07, 0.48]),
        ]
        for rvec, tvec in poses:
            proj, _ = cv2.projectPoints(objp, np.array(rvec, np.float64), np.array(tvec, np.float64), K_true, D_true)
            objpts.append(objp)
            imgpts.append(proj.astype(np.float32))
        cal = calibrate_camera_from_points(objpts, imgpts, (W, H), fisheye_model=False)
        self.assertLess(cal["reproj_rmse_px"], 0.5)

        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "calib.json")
            save_calib(p, cal)
            save_calib(p, {"latency_ms": 210.0, "steer_trim_deg": -1.5})
            loaded = load_calib(p)
            self.assertEqual(loaded["latency_ms"], 210.0)
            self.assertIn("camera_matrix", loaded)
            u = CameraUndistorter(calib_path=p)
            self.assertIsNotNone(u._maps)


class TestSimulatorIntegration(unittest.TestCase):
    def setUp(self):
        if not RUN_INTEGRATION:
            self.skipTest("Set --integration or RUN_INTEGRATION=1 to run full sim benchmarks")

    def test_track_real_camera_lap(self):
        with CarSim("track", seed=0) as sim:
            fps = 1.0 / sim.dt
            undistort = CameraUndistorter(sim.fisheye)
            floor, motion, filt, fuse = FloorDetector(), MotionEstimator(), StateFilter(fps), ObstacleFusion()
            pilot = Autopilot(fps, latency_ms=sim.latency_ms)
            steer, thr = 128, 128
            coll = off_track = reversing = 0
            for _ in range(int(25.0 * fps)):
                frame = undistort(sim.step(steer, thr))
                mask, boundary = floor(frame)
                a, w, _, _ = motion(frame, mask)
                mask, boundary = fuse(mask, boundary, motion.obstacles)
                state = filt.update(a, w)
                steer, thr = pilot.decide(mask, boundary, state, floor.seen, dropped=motion.dropped)
                t = sim.truth
                coll += int(t["collided"])
                off_track += int(not t["on_track"])
                reversing += int(thr < 128)
            laps = sim.truth["laps"]
        self.assertEqual(coll, 0)
        self.assertEqual(off_track, 0)
        self.assertLessEqual(reversing, 25)
        self.assertGreaterEqual(laps, 1.0)

    def test_track_non_oracle_miscalibration(self):
        # Sim has fisheye=0.45, latency=200+/-80ms + actuator/visual realism;
        # autopilot assumes intentionally wrong fisheye=0.35 and latency=140ms.
        with CarSim("track", seed=0) as sim:
            fps = 1.0 / sim.dt
            undistort = CameraUndistorter(0.35)
            floor, motion, filt, fuse = FloorDetector(), MotionEstimator(), StateFilter(fps), ObstacleFusion()
            pilot = Autopilot(fps, latency_ms=140.0)
            steer, thr = 128, 128
            coll = off_track = 0
            for _ in range(int(25.0 * fps)):
                frame = undistort(sim.step(steer, thr))
                mask, boundary = floor(frame)
                a, w, _, _ = motion(frame, mask)
                mask, boundary = fuse(mask, boundary, motion.obstacles)
                state = filt.update(a, w)
                steer, thr = pilot.decide(mask, boundary, state, floor.seen, dropped=motion.dropped)
                t = sim.truth
                coll += int(t["collided"])
                off_track += int(not t["on_track"])
            laps = sim.truth["laps"]
        self.assertEqual(coll, 0)
        self.assertEqual(off_track, 0)
        self.assertGreaterEqual(laps, 1.0)

    def test_lab_camo_real_camera_no_collisions(self):
        with CarSim("lab", seed=0, camo=True) as sim:
            fps = 1.0 / sim.dt
            undistort = CameraUndistorter(sim.fisheye)
            floor, motion, filt, fuse = FloorDetector(), MotionEstimator(), StateFilter(fps), ObstacleFusion()
            pilot = Autopilot(fps, latency_ms=sim.latency_ms)
            steer, thr = 128, 128
            coll = 0
            for _ in range(int(20.0 * fps)):
                frame = undistort(sim.step(steer, thr))
                mask, boundary = floor(frame)
                a, w, _, _ = motion(frame, mask)
                mask, boundary = fuse(mask, boundary, motion.obstacles)
                state = filt.update(a, w)
                steer, thr = pilot.decide(mask, boundary, state, floor.seen, dropped=motion.dropped)
                coll += int(sim.truth["collided"])
        self.assertEqual(coll, 0)

    def test_measured_car_moves_like_the_real_one(self):
        """Full lock circles and speed on the class mat, against the measurements of the real car."""
        blank = np.zeros((H, W, 3), np.uint8)
        for steer, throttle, radius, speed in ((54, 152, 0.216, None), (202, 152, 0.0775, None), (125, 158, None, 0.44)):
            with mock.patch.object(CarSim, "render", lambda _self: blank), CarSim("tapis", real_car=True) as sim:
                sim.car.trim_deg, sim.car.battery, sim.car.left_scale, sim.car.right_scale = 0.0, 1.0, 1.0, 1.0
                for _ in range(45):
                    sim.step(steer, throttle)
                if radius:
                    self.assertAlmostEqual(abs(sim.speed / sim.yaw_rate), radius, delta=0.05 * radius)
                    self.assertEqual(sim.yaw_rate > 0, steer < 128)               # left is left
                else:
                    self.assertAlmostEqual(sim.speed, speed, delta=0.05)

    def test_full_lap_of_the_class_mat_in_less_than_a_minute(self):
        with CarSim("tapis", seed=84, real_car=True) as sim:
            car, command, out, images = LanePilot(), (128, 128), 0, 0
            while sim.truth["laps"] < 1.0 and images < 60 * 25:
                car.see(sim.step(*command), sim.dt)
                command = car.drive()
                out += not sim.truth["on_track"]
                images += 1
        self.assertGreaterEqual(sim.truth["laps"], 1.0)
        self.assertLessEqual(out, 12)                                            # half a second at most

    def test_desk_mat_like_the_recordings(self):
        with CarSim("desk", seed=1) as sim:
            fps = 1.0 / sim.dt
            undistort = CameraUndistorter(sim.fisheye)
            floor, motion, filt, fuse = FloorDetector(), MotionEstimator(), StateFilter(fps), ObstacleFusion()
            pilot = Autopilot(fps, latency_ms=sim.latency_ms)
            steer, thr = 128, 128
            coll = off_mat = 0
            dist = 0.0
            for _ in range(int(16.0 * fps)):
                frame = undistort(sim.step(steer, thr))
                mask, boundary = floor(frame)
                a, w, _, _ = motion(frame, mask)
                mask, boundary = fuse(mask, boundary, motion.obstacles)
                state = filt.update(a, w)
                steer, thr = pilot.decide(mask, boundary, state, floor.seen, dropped=motion.dropped)
                coll += int(sim.truth["collided"])
                off_mat += int(not sim.truth["on_track"])
                dist += abs(sim.truth["speed"]) * sim.dt
        self.assertEqual((coll, off_mat), (0, 0))
        self.assertGreater(dist, 1.0)


if __name__ == "__main__":
    if "--integration" in sys.argv:
        sys.argv.remove("--integration")
        RUN_INTEGRATION = True
    unittest.main(verbosity=2)
