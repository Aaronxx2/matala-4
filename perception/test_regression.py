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
import unittest

import cv2
import numpy as np

from autopilot import CANDIDATES_DEG, Autopilot, commands_to_percent, free_length, free_lengths_all
from calibrate_car import build_packet, calibrate_camera_from_points, load_calib, save_calib
from drive_auto import compute_watchdog_command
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
    VehicleState,
    draw_lane_and_controls,
    lane_centerline,
    timestamped_path,
)
from simulator import CarSim, DEFAULT_FISHEYE, DEFAULT_LATENCY_MS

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


if __name__ == "__main__":
    if "--integration" in sys.argv:
        sys.argv.remove("--integration")
        RUN_INTEGRATION = True
    unittest.main(verbosity=2)
