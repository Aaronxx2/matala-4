"""Calibration toolkit for the real WiFi FPV RC car.

Produces a single JSON file (`calib.json`) consumed directly by both
`CameraUndistorter(calib_path=...)` in `perception.py` and `autopilot.py --calib ...`.

Subcommands:
    1. Camera intrinsics & lens distortion (OpenCV checkerboard):
       python calibrate_car.py camera rtsp://172.16.11.1/live/ch00_1 --out calib.json
       python calibrate_car.py camera recorded_checkerboard.mp4 --auto --out calib.json

    2. End-to-end RTSP latency & jitter (screen flash -> camera feed):
       python calibrate_car.py latency rtsp://172.16.11.1/live/ch00_1 --out calib.json

    3. Actuator deadzone, steering trim & speed gain (guided UDP test):
       python calibrate_car.py drive --ip 172.16.11.1 --port 23458 --out calib.json
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from perception import H, MAX_STEER_DEG, W

# Same 16-byte UDP protocol as repo/my-car-control/beginner_car_control.py.
BASE_PACKET = bytearray.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STEERING_OFFSET = 9
THROTTLE_OFFSET = 10
CHECKSUM_OFFSET = 14
CHECKSUM_INPUTS = (9, 10, 11)


def load_calib(path: str | Path) -> dict:
    p = Path(path)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def save_calib(path: str | Path, updates: dict) -> None:
    p = Path(path)
    data = load_calib(p)
    data.update(updates)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Saved calibration to {p.resolve()}")


def build_packet(steering: int, throttle: int) -> bytearray:
    pkt = BASE_PACKET[:]
    pkt[STEERING_OFFSET] = max(0, min(255, int(steering)))
    pkt[THROTTLE_OFFSET] = max(0, min(255, int(throttle)))
    cs = 0
    for off in CHECKSUM_INPUTS:
        cs ^= pkt[off]
    pkt[CHECKSUM_OFFSET] = cs
    return pkt


def send_drive(sock: socket.socket, ip: str, port: int, steering: int, throttle: int) -> None:
    sock.sendto(build_packet(steering, throttle), (ip, port))


def stop_car(sock: socket.socket, ip: str, port: int) -> None:
    for _ in range(10):
        send_drive(sock, ip, port, 128, 128)
        time.sleep(0.03)


# ========================== 1. CAMERA CALIBRATION ============================
def calibrate_camera_from_points(
    objpoints: list[np.ndarray],
    imgpoints: list[np.ndarray],
    size: tuple[int, int],
    fisheye_model: bool = False,
) -> dict:
    """Compute OpenCV camera_matrix and dist_coeffs from detected checkerboard corners."""
    if len(objpoints) < 5:
        raise ValueError(f"Need at least 5 checkerboard views, got {len(objpoints)}")
    if fisheye_model:
        obj = [o.reshape(1, -1, 3).astype(np.float64) for o in objpoints]
        img = [p.reshape(1, -1, 2).astype(np.float64) for p in imgpoints]
        K = np.eye(3, dtype=np.float64)
        D = np.zeros((4, 1), dtype=np.float64)
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
        rms, K, D, _, _ = cv2.fisheye.calibrate(obj, img, size, K, D, flags=flags)
    else:
        rms, K, D, _, _ = cv2.calibrateCamera(objpoints, imgpoints, size, None, None)
    return {
        "image_size": [int(size[0]), int(size[1])],
        "fisheye_model": bool(fisheye_model),
        "camera_matrix": K.tolist(),
        "dist_coeffs": D.ravel().tolist(),
        "reproj_rmse_px": round(float(rms), 4),
        "num_views": len(objpoints),
    }


def _open_capture(source: str) -> cv2.VideoCapture:
    if str(source).startswith("rtsp://"):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0|probesize;32768|analyzeduration;0"
        )
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    else:
        cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def cmd_camera(args: argparse.Namespace) -> None:
    cap = _open_capture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {args.source}")

    pattern = (args.cols, args.rows)
    objp = np.zeros((args.rows * args.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * (args.square_mm / 1000.0)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    last_center: np.ndarray | None = None
    frame_idx = 0

    print(f"Looking for {args.cols}x{args.rows} inner corners ({args.square_mm} mm squares)...")
    if not args.auto:
        print("Controls: SPACE = capture frame | C = compute & save | Q/ESC = quit")

    try:
        while True:
            ok, raw = cap.read()
            if not ok:
                break
            frame = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(
                gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK | cv2.CALIB_CB_NORMALIZE_IMAGE
            )
            if found:
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)

            if args.auto:
                if found and frame_idx % max(1, args.stride) == 0:
                    center = corners.reshape(-1, 2).mean(axis=0)
                    if last_center is None or float(np.linalg.norm(center - last_center)) > 35.0:
                        objpoints.append(objp.copy())
                        imgpoints.append(corners)
                        last_center = center
                        print(f"  captured view #{len(objpoints)} (frame {frame_idx})")
                        if len(objpoints) >= args.max_views:
                            break
            else:
                vis = frame.copy()
                if found:
                    cv2.drawChessboardCorners(vis, pattern, corners, found)
                cv2.putText(
                    vis,
                    f"views={len(objpoints)} | {'BOARD FOUND' if found else 'no board'} | SPACE capture | C compute",
                    (15, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0) if found else (0, 120, 255),
                    2,
                )
                cv2.imshow("Camera Calibration", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    return
                if key == ord(" ") and found:
                    objpoints.append(objp.copy())
                    imgpoints.append(corners)
                    print(f"  captured view #{len(objpoints)}")
                elif key == ord("c"):
                    break
            frame_idx += 1
    finally:
        cap.release()
        if not args.auto:
            cv2.destroyAllWindows()

    res = calibrate_camera_from_points(objpoints, imgpoints, (W, H), fisheye_model=args.fisheye_model)
    print(f"Calibration complete: {res['num_views']} views, reprojection RMSE = {res['reproj_rmse_px']:.3f} px")
    save_calib(args.out, res)


# ========================== 2. LATENCY MEASUREMENT ===========================
def cmd_latency(args: argparse.Namespace) -> None:
    """Measure end-to-end RTSP latency by flashing a screen window in front of the car camera."""
    cap = _open_capture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {args.source}")

    latest_luma = [0.0]
    latest_ts = [0.0]
    stop_flag = threading.Event()

    def reader():
        while not stop_flag.is_set():
            ok, f = cap.read()
            if not ok:
                continue
            latest_luma[0] = float(cv2.cvtColor(f[::4, ::4], cv2.COLOR_BGR2GRAY).mean())
            latest_ts[0] = time.perf_counter()

    th = threading.Thread(target=reader, daemon=True)
    th.start()

    win = "Latency Flash - Point car camera here (Q to abort)"
    black = np.zeros((480, 640, 3), np.uint8)
    white = np.full((480, 640, 3), 255, np.uint8)
    measurements_ms: list[float] = []

    print("Point the car camera directly at the flash window. Starting in 2 s...")
    try:
        cv2.imshow(win, black)
        cv2.waitKey(2000)
        state_white = False
        for trial in range(args.trials):
            baseline = latest_luma[0]
            state_white = not state_white
            cv2.imshow(win, white if state_white else black)
            cv2.waitKey(1)
            t0 = time.perf_counter()
            detected_ms = None
            while time.perf_counter() - t0 < 2.0:
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                    return
                delta = latest_luma[0] - baseline
                if (state_white and delta > args.threshold) or (not state_white and delta < -args.threshold):
                    detected_ms = (latest_ts[0] - t0) * 1000.0
                    break
            if detected_ms is not None and detected_ms > 0.0:
                measurements_ms.append(detected_ms)
                print(f"  trial {trial + 1:2d}/{args.trials}: {detected_ms:.1f} ms")
            else:
                print(f"  trial {trial + 1:2d}/{args.trials}: timeout (camera may not see flash window)")
            time.sleep(0.5)
    finally:
        stop_flag.set()
        th.join(timeout=1.0)
        cap.release()
        cv2.destroyAllWindows()

    if not measurements_ms:
        raise SystemExit("No valid latency measurements captured.")
    arr = np.array(measurements_ms, dtype=np.float64)
    med = float(np.median(arr))
    p95 = float(np.percentile(arr, 95))
    lo = float(np.min(arr))
    jitter = max(0.0, 0.5 * (p95 - lo))
    print(f"Latency: median={med:.1f} ms  min={lo:.1f} ms  p95={p95:.1f} ms  jitter=+/-{jitter:.1f} ms")
    save_calib(
        args.out,
        {
            "latency_ms": round(med, 1),
            "latency_jitter_ms": round(jitter, 1),
            "latency_p95_ms": round(p95, 1),
            "latency_samples_ms": [round(float(x), 1) for x in arr],
        },
    )


# ========================== 3. ACTUATOR CALIBRATION ==========================
def cmd_drive(args: argparse.Namespace) -> None:
    """Guided empirical calibration of throttle deadzone, steering trim, and speed scale."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ip, port = args.ip, args.port
    results: dict = {}

    def pulse(steer: int, thr: int, duration_s: float) -> None:
        t_end = time.perf_counter() + duration_s
        while time.perf_counter() < t_end:
            send_drive(sock, ip, port, steer, thr)
            time.sleep(0.04)
        stop_car(sock, ip, port)

    try:
        print("=== Step A: Throttle deadzone (place car on the floor with 1 m clear ahead) ===")
        deadzone = 0
        for step in range(1, 20):
            thr = 128 + step
            ans = input(f"Test throttle={thr} (+{step})? [Enter=test / y=car moved / s=skip]: ").strip().lower()
            if ans == "s":
                break
            if ans == "y":
                deadzone = max(0, step - 1)
                break
            pulse(128, thr, 0.35)
            moved = input("Did the car roll forward cleanly? [y/N]: ").strip().lower()
            if moved == "y":
                deadzone = max(0, step - 1)
                break
        results["throttle_deadzone"] = float(deadzone)
        print(f"-> throttle_deadzone = {deadzone} bytes\n")

        print("=== Step B: Steering trim (center alignment) ===")
        trim_byte = 128
        test_thr = 128 + max(deadzone + 4, 10)
        while True:
            ans = input(
                f"Trim byte={trim_byte} (offset {trim_byte - 128:+d}). "
                "[Enter=pulse 0.8s / l=pull right (-1) / r=pull left (+1) / ok=accept]: "
            ).strip().lower()
            if ans == "ok":
                break
            if ans == "l":
                trim_byte -= 1
            elif ans == "r":
                trim_byte += 1
            else:
                pulse(trim_byte, test_thr, 0.8)
        # If trim_byte < 128 (left command) is needed to drive straight, the car has a natural right bias (<0 deg).
        trim_deg = -(128.0 - trim_byte) / 64.0 * MAX_STEER_DEG
        results["steer_trim_deg"] = round(float(trim_deg), 2)
        print(f"-> steer_trim_deg = {trim_deg:+.2f} deg\n")

        print(f"=== Step C: Speed scale over {args.distance_m:.2f} m ===")
        input(f"Place car at start mark ({args.distance_m:.2f} m runway). Press Enter to start at thr={test_thr}...")
        t0 = time.perf_counter()
        stop_evt = threading.Event()

        def keep_driving():
            while not stop_evt.is_set():
                send_drive(sock, ip, port, trim_byte, test_thr)
                time.sleep(0.04)

        drv = threading.Thread(target=keep_driving, daemon=True)
        drv.start()
        input("Press Enter the instant the car crosses the finish mark! ")
        dt = time.perf_counter() - t0
        stop_evt.set()
        drv.join(timeout=0.5)
        stop_car(sock, ip, port)

        v_mps = args.distance_m / max(dt, 0.05)
        eff_units = max(1.0, (test_thr - 128.0) - deadzone)
        mps_per_unit = v_mps / eff_units
        results["mps_per_throttle_unit"] = round(float(mps_per_unit), 5)
        print(f"-> {args.distance_m:.2f} m in {dt:.2f} s = {v_mps:.2f} m/s -> mps_per_throttle_unit = {mps_per_unit:.5f}\n")
    finally:
        stop_car(sock, ip, port)
        sock.close()

    save_calib(args.out, results)


def main() -> None:
    ap = argparse.ArgumentParser(description="Real FPV RC car calibration utility")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cam = sub.add_parser("camera", help="calibrate intrinsics & distortion with an OpenCV checkerboard")
    p_cam.add_argument("source", help="RTSP URL or video file showing a checkerboard")
    p_cam.add_argument("--cols", type=int, default=9, help="inner corners horizontally")
    p_cam.add_argument("--rows", type=int, default=6, help="inner corners vertically")
    p_cam.add_argument("--square-mm", type=float, default=25.0, help="checkerboard square size in mm")
    p_cam.add_argument("--fisheye-model", action="store_true", help="fit OpenCV equidistant fisheye model")
    p_cam.add_argument("--auto", action="store_true", help="non-interactive capture from a recorded video")
    p_cam.add_argument("--stride", type=int, default=10, help="frame stride in --auto mode")
    p_cam.add_argument("--max-views", type=int, default=25, help="max views in --auto mode")
    p_cam.add_argument("--out", default="calib.json", help="output JSON calibration file")
    p_cam.set_defaults(func=cmd_camera)

    p_lat = sub.add_parser("latency", help="measure end-to-end RTSP latency & jitter via screen flash")
    p_lat.add_argument("source", default="rtsp://172.16.11.1/live/ch00_1", nargs="?", help="RTSP URL")
    p_lat.add_argument("--trials", type=int, default=12, help="number of black/white flash transitions")
    p_lat.add_argument("--threshold", type=float, default=25.0, help="luma step threshold (0-255)")
    p_lat.add_argument("--out", default="calib.json", help="output JSON calibration file")
    p_lat.set_defaults(func=cmd_latency)

    p_drv = sub.add_parser("drive", help="guided UDP calibration for deadzone, trim and speed scale")
    p_drv.add_argument("--ip", default="172.16.11.1")
    p_drv.add_argument("--port", type=int, default=23458)
    p_drv.add_argument("--distance-m", type=float, default=1.0, help="measured runway length (m)")
    p_drv.add_argument("--out", default="calib.json", help="output JSON calibration file")
    p_drv.set_defaults(func=cmd_drive)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
