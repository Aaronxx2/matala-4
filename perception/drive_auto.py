"""Autonomous real-car runner for the WiFi FPV RC car (Ex4 Guideline 4 & To Do 9).

Connects to the car's RTSP video stream in a dedicated background thread (draining
buffered frames so the control loop always acts on the newest image), runs the pilot
and sends 16-byte UDP packets at 25 Hz.
The measured values of the car (camera, delay, motor, steering) are in `real_car_calib.json`.

Two pilots, same use:
  - `LanePilot` (lane_pilot.py), the default: narrow roads with painted borders, like the class mat.
  - `CarDriver` (below), with --wide: wide tracks and plain floors with walls and obstacles around.

Safety features:
  - Starts in safe STANDBY (manual) mode.
  - Press M to toggle AUTO <-> MANUAL (live autonomous driving without human in the loop).
  - Press SPACE or X at any time for an instant emergency stop (returns to MANUAL).
  - Frame-loss watchdog: stops the car automatically if the RTSP stream stalls (> 0.6 s).
  - Optional full race recording: saves raw video, overlay video, and CSV (time,frame,wheel,speed).

Usage:
    python drive_auto.py                                                       # then M = drive, SPACE = stop
    python drive_auto.py --race-seconds 60 --record-prefix outputs/race        # timed and recorded race
    python drive_auto.py --wide                                                # wide track, or a room
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import math
import os
from pathlib import Path
import socket
import threading
import time

import cv2
import numpy as np

from autopilot import (
    LEFT_LOCK_DEG,
    MPS_PER_THROTTLE_UNIT,
    RIGHT_LOCK_DEG,
    THR_STOP,
    THROTTLE_DEADZONE,
    V_MIN,
    Autopilot,
    commands_to_percent,
    steer_to_car,
)
from calibrate_car import send_drive, stop_car
from dash_pilot import DashPilot
from lane_pilot import LanePilot
from perception import (
    H,
    MAX_STEER_DEG,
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
HEARTBEAT_INTERVAL_S = 0.04  # 25 Hz UDP heartbeat, as during the measurements of the car
DEFAULT_CALIB = Path(__file__).resolve().parent / "real_car_calib.json"

# Throttle on the real car, in bytes from neutral (tried on the car on 2026-12-23).
THR_SLOW = 22                # slowest forward throttle that reliably moves the car
THR_MAX = 30                 # default forward limit in a straight line
THR_LIMIT = 48               # never above this, whatever --max-throttle says
THR_REVERSE = 21             # reverse is blind (no rear camera): keep it slow
CORNER_BOOST = 6             # extra throttle at full lock, or the car stalls in tight bends
FULL_SPEED_MPS = 0.55        # planned speed that gets the full throttle limit
LOW_FLOOR = 0.08             # less floor than this in the picture: nose against a wall or furniture


def take_priority() -> None:
    """The race goes before every other program of the computer: a busy computer made the car miss images and leave the road."""
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x80)        # HIGH_PRIORITY_CLASS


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


class CarDriver:
    """Camera image in, command for the real car out: perception, pilot, then measured motor and steering."""

    def __init__(self, calib: str | Path = DEFAULT_CALIB, fps: float = 25.0, max_throttle: int = THR_MAX, **pilot_args):
        cfg = load_calib_flat(calib)
        self.fps = fps
        self.max_throttle = max(THR_SLOW, int(max_throttle))
        self.mps_per_unit = float(cfg.get("mps_per_throttle_unit", MPS_PER_THROTTLE_UNIT))
        self.deadzone = float(cfg.get("throttle_deadzone", THROTTLE_DEADZONE))
        self.locks = (float(cfg.get("max_steer_left_deg", LEFT_LOCK_DEG)), float(cfg.get("max_steer_right_deg", RIGHT_LOCK_DEG)))
        self.steer_args = (cfg.get("steer_span_bytes"), int(cfg.get("steer_deadzone_bytes", 16)), cfg.get("steer_map"), *self.locks)
        self.pilot_args = dict(
            stop_m=0.10,
            latency_ms=float(cfg.get("loop_delay_ms", cfg.get("latency_ms", 130.0))),
            steer_trim_deg=float(cfg.get("steer_trim_deg", 0.0)),
            left_lock_deg=self.locks[0],
            right_lock_deg=self.locks[1],
            flow_speed=bool(cfg.get("flow_speed_ok", True)),
        )
        for arg, key in (("acc_rate", "motor_acc_rate"), ("brake_tau", "motor_brake_tau_s")):
            if key in cfg:
                self.pilot_args[arg] = float(cfg[key])
        self.pilot_args.update(pilot_args)
        self.undistort = CameraUndistorter(0.0, str(calib))
        self.floor, self.motion, self.filt = FloorDetector(), MotionEstimator(), StateFilter(fps)
        self.at_rest, self.fuse = StillDetector(), ObstacleFusion()
        self.engage()

    def engage(self) -> None:
        """Start driving afresh: forget the commands and manoeuvres of the previous run."""
        self.pilot = Autopilot(fps=self.fps, **self.pilot_args)
        self.wheel = 128             # steering wanted by the pilot (128 +- 64), before the servo correction
        self.v_cmd = 0.0             # speed really requested from the motor (m/s)
        self.low_floor = 0           # images in a row with almost no floor

    def see(self, raw: np.ndarray, dt: float | None = None) -> None:
        """Perception on one 960x540 camera image. `dt`: time since the previous one (s)."""
        self.dt = dt
        self.frame = self.undistort(raw)
        mask, boundary = self.floor(self.frame)
        self.a, w, _, self.tracks = self.motion(self.frame, mask)
        self.mask, self.boundary = self.fuse(mask, boundary, self.motion.obstacles)
        self.state = self.filt.update(self.a, w, dt=dt)
        self.state.still = self.at_rest(raw, dt or 1.0 / self.fps)

    def drive(self) -> tuple[int, int]:
        """-> (steering byte, throttle byte) for the car, from the last image seen."""
        p = self.pilot
        wheel, thr = p.decide(self.mask, self.boundary, self.state, self.floor.seen, dropped=self.motion.dropped, dt=self.dt)
        if float((self.mask > 0).mean()) < LOW_FLOOR:            # never push forward; back out if it lasts
            self.low_floor += 1
            busy = p.reverse_left or p.esc_pause_left or p._settle_left
            if self.low_floor >= 10 and float(p.lengths.max()) < p.stop_m and not p.no_reverse and not busy:
                wheel, thr = p.request_reverse(p._open_reverse_delta(self.boundary), duration_s=0.32)
            elif thr > THR_STOP:
                thr = THR_STOP
        else:
            self.low_floor = 0
        self.wheel = wheel
        steer, thr = self.to_car(wheel, thr, p.v_target)
        units = max(0.0, abs(thr - 128) - self.deadzone)
        self.v_cmd = math.copysign(units * self.mps_per_unit, thr - 128)
        p.note_applied(self.v_cmd)                               # the throttle was remapped: tell the pilot
        return steer, thr

    def centerline(self) -> np.ndarray:
        """Middle of the lane ahead, as (u, v) points of `frame`."""
        return lane_centerline(self.mask)

    def to_car(self, wheel: int, thr: int, v_target: float) -> tuple[int, int]:
        """Pilot command -> bytes for the servo and the motor of the real car."""
        sn = float(np.clip((wheel - 128) / 64.0, -1.0, 1.0))
        turn = sn * (self.locks[0] if sn < 0 else self.locks[1]) / MAX_STEER_DEG
        boost = int(round(CORNER_BOOST * turn * turn))
        if thr < THR_STOP:
            thr = 128 - THR_REVERSE - min(boost, 3)
        elif thr > THR_STOP:
            frac = float(np.clip((v_target - V_MIN) / (FULL_SPEED_MPS - V_MIN), 0.0, 1.0))
            thr = 128 + min(THR_SLOW + round(frac * (self.max_throttle - THR_SLOW)) + boost,
                            self.max_throttle + CORNER_BOOST, THR_LIMIT)
        return steer_to_car(wheel, *self.steer_args), int(thr)


def make_driver(args: argparse.Namespace) -> LanePilot | CarDriver:
    if args.wide:
        return CarDriver(args.calib, max_throttle=args.max_throttle, no_reverse=getattr(args, "no_reverse", False))
    return DashPilot(args.calib) if args.dashes else LanePilot(args.calib)


def add_driver_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--calib", default=str(DEFAULT_CALIB), help="JSON calibration file (default: the measured values of our car)")
    ap.add_argument("--dashes", action="store_true", help="simple pilot: follows the dashed line in the middle of the road")
    ap.add_argument("--wide", action="store_true", help="pilot for wide tracks and rooms, instead of narrow roads with borders")
    ap.add_argument("--max-throttle", type=int, default=THR_MAX,
                    help=f"with --wide: forward throttle limit in a straight line, {THR_SLOW} (slow) to {THR_LIMIT} (default {THR_MAX})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-time autonomous controller for the WiFi FPV RC car")
    ap.add_argument("--ip", default=DEFAULT_CAR_IP, help="car IP address")
    ap.add_argument("--port", type=int, default=DEFAULT_CONTROL_PORT, help="car UDP control port")
    ap.add_argument("--rtsp", default=DEFAULT_RTSP_URL, help="car RTSP video stream URL")
    add_driver_args(ap)
    ap.add_argument("--no-reverse", action="store_true", help="with --wide: disable reverse recovery manoeuvres")
    ap.add_argument("--race-seconds", type=float, default=0.0, help="auto-stop after N seconds in AUTO (e.g. 60)")
    ap.add_argument("--record-prefix", help="save timestamped _raw.mp4, _overlay.mp4 and _commands.csv")
    ap.add_argument("--debug", action="store_true", help="show what the pilot sees and plans on the overlay")
    args = ap.parse_args()
    take_priority()

    grabber = LatestFrameGrabber(args.rtsp)
    fps = grabber.fps if 5.0 <= grabber.fps <= 60.0 else 25.0
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    car = make_driver(args)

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

                car.see(raw_resized, dt)
                auto_steer, auto_thr = car.drive() if auto_mode else (128, 128)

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

                v_cmd = car.v_cmd if auto_mode else (cmd_thr - 128 - car.deadzone) * car.mps_per_unit
                wheel_pct, speed_pct = commands_to_percent(car.wheel if auto_mode else cmd_steer, max(0.0, v_cmd), cmd_thr)
                csv_rows.append([round(now - t_run_start, 4), rec_frames, round(wheel_pct, 2), round(speed_pct, 2)])
                rec_frames += 1

                center = car.centerline()
                mode_lbl = "AUTO" if auto_mode else "MANUAL"
                if auto_mode and args.race_seconds > 0.0:
                    rem = max(0.0, args.race_seconds - (now - auto_start_ts))
                    mode_lbl = f"AUTO {rem:4.1f}s"
                if args.debug and args.wide:
                    vis = draw_overlay(car.frame, car.mask, car.boundary, car.state, car.tracks, car.a is not None, car.fuse.points)
                    car.pilot.draw(vis)
                    vis = draw_lane_and_controls(vis, center, wheel_pct, speed_pct, extra_text=mode_lbl, position="center")
                else:
                    vis = draw_lane_and_controls(car.frame, center, wheel_pct, speed_pct, extra_text=mode_lbl)
                    if args.debug:
                        plan = car.picture()
                        vis[-plan.shape[0]:, :plan.shape[1]] = plan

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

            # Enforce the 25 Hz UDP heartbeat regardless of frame rate.
            if now - last_send >= HEARTBEAT_INTERVAL_S:
                send_drive(sock, args.ip, args.port, cmd_steer, cmd_thr)
                last_send = now

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("m"):
                auto_mode = not auto_mode
                if auto_mode:
                    car.engage()
                    auto_steer, auto_thr = 128, 128              # neutral until the next image is analysed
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
