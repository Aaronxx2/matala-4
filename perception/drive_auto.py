"""Autonomous real-car runner for the WiFi FPV RC car (Ex4 Guideline 4 & To Do 9).

Connects to the car's RTSP video stream in a dedicated background thread (draining
buffered frames so the control loop always acts on the newest image), runs the
perception + Smith-predictor autopilot loop, and sends 16-byte UDP packets at 20 Hz.

Safety features:
  - Starts in safe STANDBY (manual) mode.
  - Press M to toggle AUTO <-> MANUAL (live autonomous driving without human in the loop).
  - Press SPACE or X at any time for an instant emergency stop (returns to MANUAL).
  - Frame-loss watchdog: stops the car automatically if the RTSP stream stalls (> 0.6 s).
  - Optional full race recording: saves raw video, overlay video, and CSV (time,frame,wheel,speed).

Usage:
    python drive_auto.py --calib calib.json --race-seconds 60 --record-prefix outputs/race
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
import socket
import threading
import time

import cv2
import numpy as np

from autopilot import (
    LEFT_LOCK_DEG,
    MPS_PER_THROTTLE_UNIT,
    RIGHT_LOCK_DEG,
    STOP_M,
    THROTTLE_DEADZONE,
    Autopilot,
    commands_to_percent,
    steer_to_car,
)
from calibrate_car import send_drive, stop_car
from perception import (
    H,
    W,
    CameraUndistorter,
    FloorDetector,
    MotionEstimator,
    ObstacleFusion,
    StateFilter,
    StillDetector,
    draw_lane_and_controls,
    draw_overlay,
    lane_centerline,
    load_calib_flat,
    open_writer,
    timestamped_path,
)

DEFAULT_CAR_IP = "172.16.11.1"
DEFAULT_CONTROL_PORT = 23458
DEFAULT_RTSP_URL = "rtsp://172.16.11.1/live/ch00_1"
WATCHDOG_TIMEOUT_S = 0.6
HEARTBEAT_INTERVAL_S = 0.05  # 20 Hz UDP heartbeat


class LatestFrameGrabber:
    """Continuously drains cv2.VideoCapture on a daemon thread and exposes only the freshest frame."""

    def __init__(self, source: str):
        if str(source).startswith("rtsp://"):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0|probesize;32768|analyzeduration;0"
            )
            self.cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        else:
            self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open RTSP/video stream: {source}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 25.0)
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ts = 0.0
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame
                self._ts = time.perf_counter()
                self._seq += 1

    def get_latest(self) -> tuple[np.ndarray | None, float, int]:
        with self._lock:
            if self._frame is None:
                return None, 0.0, self._seq
            return self._frame.copy(), self._ts, self._seq

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.5)
        self.cap.release()


def compute_watchdog_command(
    frame_age_s: float,
    auto_mode: bool,
    steer: int,
    throttle: int,
    timeout_s: float = WATCHDOG_TIMEOUT_S,
) -> tuple[int, int, bool]:
    """Safety gate: force neutral stop if stream has stalled beyond timeout_s."""
    if frame_age_s > timeout_s:
        return 128, 128, True
    if not auto_mode:
        return steer, throttle, False
    return steer, throttle, False


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-time autonomous controller for the WiFi FPV RC car")
    ap.add_argument("--ip", default=DEFAULT_CAR_IP, help="car IP address")
    ap.add_argument("--port", type=int, default=DEFAULT_CONTROL_PORT, help="car UDP control port")
    ap.add_argument("--rtsp", default=DEFAULT_RTSP_URL, help="car RTSP video stream URL")
    ap.add_argument("--calib", help="JSON calibration file from calibrate_car.py")
    ap.add_argument("--fisheye", type=float, default=0.0, help="barrel distortion strength if no calib JSON")
    ap.add_argument("--latency-ms", type=float, default=None, help="override RTSP latency assumption (ms)")
    ap.add_argument("--planner", choices=["arcs", "disparity"], default="arcs")
    ap.add_argument("--stop-distance", type=float, default=STOP_M)
    ap.add_argument("--no-reverse", action="store_true", help="disable reverse recovery manoeuvres")
    ap.add_argument("--race-seconds", type=float, default=0.0, help="auto-stop after N seconds in AUTO (e.g. 60)")
    ap.add_argument("--record-prefix", help="save timestamped _raw.mp4, _overlay.mp4 and _commands.csv")
    ap.add_argument("--debug", action="store_true", help="show full perception mask + tentacles on overlay")
    args = ap.parse_args()

    calib_cfg = {}
    if args.calib:
        calib_cfg = load_calib_flat(args.calib)

    grabber = LatestFrameGrabber(args.rtsp)
    fps = grabber.fps if 5.0 <= grabber.fps <= 60.0 else 25.0
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    undistort = CameraUndistorter(args.fisheye, args.calib)
    latency_ms = float(args.latency_ms) if args.latency_ms is not None else float(
        calib_cfg.get("loop_delay_ms", calib_cfg.get("latency_ms", 130.0)))
    steer_map = calib_cfg.get("steer_map")
    left_lock = float(calib_cfg.get("max_steer_left_deg", LEFT_LOCK_DEG))
    right_lock = float(calib_cfg.get("max_steer_right_deg", RIGHT_LOCK_DEG))
    floor = FloorDetector()
    motion = MotionEstimator()
    filt = StateFilter(fps)
    at_rest = StillDetector()
    fuse = ObstacleFusion()
    pilot = Autopilot(
        fps=fps,
        stop_m=args.stop_distance,
        planner=args.planner,
        latency_ms=latency_ms,
        steer_trim_deg=float(calib_cfg.get("steer_trim_deg", 0.0)),
        mps_per_unit=float(calib_cfg.get("mps_per_throttle_unit", MPS_PER_THROTTLE_UNIT)),
        throttle_deadzone=float(calib_cfg.get("throttle_deadzone", THROTTLE_DEADZONE)),
        no_reverse=args.no_reverse,
        left_lock_deg=left_lock,
        right_lock_deg=right_lock,
        flow_speed=bool(calib_cfg.get("flow_speed_ok", True)),
        **{k: float(calib_cfg[c]) for k, c in (("acc_rate", "motor_acc_rate"), ("brake_tau", "motor_brake_tau_s"))
           if c in calib_cfg},
    )
    steer_span = int(calib_cfg["steer_span_bytes"]) if "steer_span_bytes" in calib_cfg else None
    steer_dz = int(calib_cfg.get("steer_deadzone_bytes", 16))

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    raw_path = overlay_path = csv_path = None
    raw_writer = overlay_writer = None
    if args.record_prefix:
        raw_path = timestamped_path(f"{args.record_prefix}_raw.mp4", stamp)
        overlay_path = timestamped_path(f"{args.record_prefix}_overlay.mp4", stamp)
        csv_path = timestamped_path(f"{args.record_prefix}_commands.csv", stamp)
        raw_writer = open_writer(raw_path, fps)
        overlay_writer = open_writer(overlay_path, fps)

    auto_mode = False
    auto_start_ts = 0.0
    manual_steer, manual_thr = 128, 128
    auto_steer, auto_thr = 128, 128
    cmd_steer, cmd_thr = 128, 128
    last_send = 0.0
    last_seq = -1
    prev_ts = None          # arrival time of the previous image: the real stream is not regular
    csv_rows: list[list] = []
    rec_frames = 0
    t_run_start = time.perf_counter()

    print("Connected. Starts in SAFE MANUAL STANDBY.")
    print("  M          toggle AUTO <-> MANUAL")
    print("  A/D/C/W/S  manual override driving")
    print("  SPACE / X  emergency stop + MANUAL")
    print("  Q / ESC    stop car and quit")

    try:
        while True:
            raw, ts, seq = grabber.get_latest()
            now = time.perf_counter()
            if raw is None:
                time.sleep(0.01)
                continue

            frame_age = now - ts
            if seq != last_seq:
                last_seq = seq
                dt = None if prev_ts is None else ts - prev_ts
                prev_ts = ts
                raw_resized = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)
                if raw_writer:
                    raw_writer.write(raw_resized)

                frame = undistort(raw_resized)
                mask, boundary = floor(frame)
                a, w, _, tracks = motion(frame, mask)
                mask, boundary = fuse(mask, boundary, motion.obstacles)
                state = filt.update(a, w, dt=dt)
                state.still = at_rest(raw_resized, dt or 1.0 / fps)
                if auto_mode:
                    auto_steer, auto_thr = pilot.decide(mask, boundary, state, floor.seen, dropped=motion.dropped, dt=dt)
                else:
                    pilot.stuck = pilot.blocked = pilot.reverse_left = pilot.esc_pause_left = 0
                    auto_steer, auto_thr = 128, 128

                if auto_mode and args.race_seconds > 0.0 and (now - auto_start_ts) >= args.race_seconds:
                    print(f"Race timer ({args.race_seconds:.0f}s) reached — stopping safely.")
                    auto_mode = False
                    manual_steer, manual_thr = 128, 128

                target_steer, target_thr = (auto_steer, auto_thr) if auto_mode else (manual_steer, manual_thr)
                cmd_steer, cmd_thr, tripped = compute_watchdog_command(frame_age, auto_mode, target_steer, target_thr)
                if tripped and auto_mode:
                    print("WATCHDOG: RTSP stream stalled — emergency stop!")
                    auto_mode = False
                    manual_steer, manual_thr = 128, 128

                wheel_pct, speed_pct = commands_to_percent(
                    cmd_steer,
                    pilot.v_target if auto_mode else max(0.0, (cmd_thr - 128 - pilot.throttle_deadzone) * pilot.mps_per_unit),
                    cmd_thr,
                )
                csv_rows.append([round(now - t_run_start, 4), rec_frames, round(wheel_pct, 2), round(speed_pct, 2)])
                rec_frames += 1

                center = lane_centerline(mask)
                mode_lbl = "AUTO" if auto_mode else "MANUAL"
                if auto_mode and args.race_seconds > 0.0:
                    rem = max(0.0, args.race_seconds - (now - auto_start_ts))
                    mode_lbl = f"AUTO {rem:4.1f}s"
                if args.debug:
                    vis = draw_overlay(frame, mask, boundary, state, tracks, a is not None, fuse.points)
                    pilot.draw(vis)
                    vis = draw_lane_and_controls(vis, center, wheel_pct, speed_pct, extra_text=mode_lbl, position="center")
                else:
                    vis = draw_lane_and_controls(frame, center, wheel_pct, speed_pct, extra_text=mode_lbl)

                if overlay_writer:
                    overlay_writer.write(vis)
                cv2.imshow("Ex4 Autonomous RC Car (M=Auto, SPACE=Stop, Q=Quit)", vis)

            # Always enforce RTSP stall watchdog even when no new frames arrive (seq == last_seq).
            now = time.perf_counter()
            target_steer, target_thr = (auto_steer, auto_thr) if auto_mode else (manual_steer, manual_thr)
            cmd_steer, cmd_thr, tripped = compute_watchdog_command(now - ts, auto_mode, target_steer, target_thr)
            if tripped and auto_mode:
                print("WATCHDOG: RTSP stream stalled — emergency stop!")
                auto_mode = False
                manual_steer, manual_thr = 128, 128

            # Enforce 20 Hz UDP heartbeat regardless of frame rate.
            if now - last_send >= HEARTBEAT_INTERVAL_S:
                out_steer = steer_to_car(cmd_steer, steer_span, steer_dz, steer_map, left_lock, right_lock) if auto_mode else cmd_steer
                send_drive(sock, args.ip, args.port, out_steer, cmd_thr)
                last_send = now

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("m"):
                auto_mode = not auto_mode
                if auto_mode:
                    auto_start_ts = time.perf_counter()
                    print("-> AUTO mode ENGAGED")
                else:
                    manual_steer, manual_thr = 128, 128
                    cmd_steer, cmd_thr = 128, 128
                    send_drive(sock, args.ip, args.port, 128, 128)
                    print("-> MANUAL standby")
            elif key in (ord(" "), ord("x")):
                auto_mode = False
                manual_steer = 128 if key == ord("x") else manual_steer
                manual_thr = 128
                cmd_steer, cmd_thr = manual_steer, 128
                send_drive(sock, args.ip, args.port, cmd_steer, cmd_thr)
            elif not auto_mode:
                if key == ord("a"):
                    manual_steer = max(128 - 74, manual_steer - 6)
                elif key == ord("d"):
                    manual_steer = min(128 + 74, manual_steer + 6)
                elif key == ord("c"):
                    manual_steer = 128
                elif key == ord("w"):
                    manual_thr = 128 + 22
                elif key == ord("s"):
                    manual_thr = 128 - 22
    finally:
        print("Stopping car and closing streams...")
        stop_car(sock, args.ip, args.port)
        sock.close()
        grabber.close()
        if raw_writer:
            raw_writer.release()
        if overlay_writer:
            overlay_writer.release()
        cv2.destroyAllWindows()
        if csv_path and csv_rows:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                wr = csv.writer(f)
                wr.writerow(["time", "frame", "wheel", "speed"])
                wr.writerows(csv_rows)
            print(f"csv saved:   {csv_path}")
        if raw_path:
            print(f"raw saved:   {raw_path}")
        if overlay_path:
            print(f"video saved: {overlay_path}")


if __name__ == "__main__":
    main()
