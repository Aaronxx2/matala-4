"""Real-time FPV video lane-center & Wheel/Speed (%) control overlay (Ex4 Req 2a & To Do 6/9).

Reads any FPV video file (or live RTSP feed), estimates the drivable lane and its
yellow centerline, computes forward-only autonomous controls (`Wheel: XX%`, `Speed: XX%`),
and exports:
  - Overlay video (`--out`, timestamped by default)
  - Optional copy of original raw video (`--raw-out`)
  - Exact CSV `<time,frame,wheel,speed>` at the original frame rate (`--csv`)

Usage:
    python video_control_overlay.py ../repo/my-car-control/video/20260629103348.mp4 \
        --out outputs/real_overlay.mp4 --csv outputs/real_commands.csv
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import time

import cv2
import numpy as np

from autopilot import Autopilot, MPS_PER_THROTTLE_UNIT, STOP_M, commands_to_percent
from perception import (
    H,
    W,
    CameraUndistorter,
    FloorDetector,
    MotionEstimator,
    ObstacleFusion,
    StateFilter,
    draw_lane_and_controls,
    draw_overlay,
    lane_centerline,
    open_writer,
    timestamped_path,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Ex4 real-time yellow centerline + Wheel/Speed (%) overlay on FPV video")
    ap.add_argument("source", help="FPV video file or RTSP URL")
    ap.add_argument("--out", help="output overlay video (.mp4)")
    ap.add_argument("--raw-out", help="optional copy of original raw video (.mp4)")
    ap.add_argument("--csv", help="output commands CSV (time,frame,wheel,speed)")
    ap.add_argument("--calib", help="JSON camera/drive calibration file (from calibrate_car.py)")
    ap.add_argument("--fisheye", type=float, default=0.0, help="barrel distortion strength to undistort (0..1)")
    ap.add_argument("--planner", choices=["arcs", "disparity"], default="arcs")
    ap.add_argument("--stop-distance", type=float, default=STOP_M)
    ap.add_argument("--no-looming", action="store_true", help="disable optical-flow looming obstacle fusion")
    ap.add_argument("--debug", action="store_true", help="also draw full perception mask, tentacles and odometry")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = full video)")
    ap.add_argument("--no-timestamp", action="store_true", help="keep exact filenames without date/time suffix")
    ap.add_argument("--show", action="store_true", help="display live preview window")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {args.source}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)

    calib_cfg = {}
    if args.calib:
        with open(args.calib, "r", encoding="utf-8") as f:
            calib_cfg = json.load(f)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_path = (args.out if args.no_timestamp else timestamped_path(args.out, stamp)) if args.out else None
    raw_path = (args.raw_out if args.no_timestamp else timestamped_path(args.raw_out, stamp)) if args.raw_out else None
    csv_path = (args.csv if args.no_timestamp else timestamped_path(args.csv, stamp)) if args.csv else None

    undistort = CameraUndistorter(args.fisheye, args.calib)
    floor = FloorDetector()
    motion = MotionEstimator()
    filt = StateFilter(fps)
    fuse = ObstacleFusion()
    pilot = Autopilot(
        fps=fps,
        stop_m=args.stop_distance,
        planner=args.planner,
        latency_ms=0.0,  # Passive video replay does not react to our emitted commands
        steer_trim_deg=float(calib_cfg.get("steer_trim_deg", 0.0)),
        mps_per_unit=float(calib_cfg.get("mps_per_throttle_unit", MPS_PER_THROTTLE_UNIT)),
        throttle_deadzone=float(calib_cfg.get("throttle_deadzone", 0.0)),
        no_reverse=True,
    )

    writer = open_writer(out_path, fps) if out_path else None
    raw_writer = open_writer(raw_path, fps) if raw_path else None
    csv_rows: list[list] = []
    proc_times: list[float] = []
    frame_idx = 0

    try:
        while True:
            ok, raw = cap.read()
            if not ok:
                break
            raw_resized = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)
            if raw_writer:
                raw_writer.write(raw_resized)

            t0 = time.perf_counter()
            frame = undistort(raw_resized)
            mask, boundary = floor(frame)
            a, w, _, tracks = motion(frame, mask)
            if not args.no_looming:
                mask, boundary = fuse(mask, boundary, motion.obstacles)
            state = filt.update(a, w)
            steer, thr = pilot.decide(mask, boundary, state, floor.seen, dropped=motion.dropped)
            wheel_pct, speed_pct = commands_to_percent(steer, pilot.v_target, thr)
            center = lane_centerline(mask)
            proc_times.append(time.perf_counter() - t0)

            csv_rows.append([round(frame_idx / fps, 4), frame_idx, round(wheel_pct, 2), round(speed_pct, 2)])

            if writer or args.show:
                if args.debug:
                    vis = draw_overlay(frame, mask, boundary, state, tracks, a is not None, fuse.points)
                    pilot.draw(vis)
                    vis = draw_lane_and_controls(vis, center, wheel_pct, speed_pct, position="center")
                else:
                    vis = draw_lane_and_controls(
                        frame,
                        center,
                        wheel_pct,
                        speed_pct,
                        extra_text=f"t={frame_idx / fps:5.1f}s  f={frame_idx}",
                    )
                if writer:
                    writer.write(vis)
                if args.show:
                    cv2.imshow("Ex4 FPV Lane & Control Overlay", vis)
                    if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        break

            frame_idx += 1
            if args.max_frames and frame_idx >= args.max_frames:
                break
    finally:
        cap.release()
        if writer:
            writer.release()
        if raw_writer:
            raw_writer.release()
        if args.show:
            cv2.destroyAllWindows()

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

    if proc_times:
        avg_ms = 1000.0 * float(np.mean(proc_times))
        p95_ms = 1000.0 * float(np.percentile(proc_times, 95))
        eff_fps = 1000.0 / max(avg_ms, 1e-6)
        wheels = np.array([r[2] for r in csv_rows], dtype=float)
        speeds = np.array([r[3] for r in csv_rows], dtype=float)
        print(f"processed {frame_idx} frames (source {fps:.2f} fps)")
        print(f"  compute time   avg {avg_ms:.1f} ms/frame (p95 {p95_ms:.1f} ms) -> {eff_fps:.1f} fps")
        print(f"  wheel %        mean {wheels.mean():.1f}%  min {wheels.min():.1f}%  max {wheels.max():.1f}%")
        print(f"  speed %        mean {speeds.mean():.1f}%  min {speeds.min():.1f}%  max {speeds.max():.1f}%")


if __name__ == "__main__":
    main()
