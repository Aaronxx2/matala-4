"""Phone app: a web page to run the race, or to drive the car yourself. Nothing to install on the phone.

    python web_app.py                  # the real car (computer connected to the car's Wi-Fi)
    python web_app.py --sim tapis      # the class mat in the simulator, no car needed

The computer opens the page and shows a QR code: scan it with a phone on the same network.
Race:  the computer does all the driving. The phone only starts, stops and watches: no human in the loop.
Drive: you drive with the buttons of the phone, for fun or to put the car back on the start line.

The car stops by itself when the time is over, when the video is lost (> 0.6 s) or when the phone
is gone (> 2.5 s; 0.4 s when driving by hand). Every race is recorded in outputs/: raw video, overlay video and CSV.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import math
from pathlib import Path
import secrets
import socket
import threading
import time
from urllib.parse import parse_qs, urlsplit
import webbrowser

import cv2

from autopilot import Autopilot, commands_to_percent
from calibrate_car import send_drive, stop_car
from drive_auto import (
    DEFAULT_CAR_IP,
    DEFAULT_CONTROL_PORT,
    DEFAULT_RTSP_URL,
    HEARTBEAT_INTERVAL_S,
    WATCHDOG_TIMEOUT_S,
    LatestFrameGrabber,
    add_driver_args,
    make_driver,
    take_priority,
)
from perception import (
    H,
    W,
    CameraUndistorter,
    FloorDetector,
    MotionEstimator,
    ObstacleFusion,
    StateFilter,
    draw_lane_and_controls,
    lane_centerline,
    open_writer,
    timestamped_path,
)

HERE = Path(__file__).resolve().parent
DURATIONS_S = (15, 30, 60)
PHONE_TIMEOUT_S = 2.5
PAUSE_S = 0.3                # no new image for that long: the car waits, and goes on when the video is back
SETTLE_S = 0.15              # then the late images arrive first, all together: the car goes once they are through
GIVE_UP_S = 4.0              # end of the race, and new connection to the car
HAND_TIMEOUT_S = 0.4         # driving by hand: the phone repeats the command while a button is held
FPS = 25.0
STOP = (128, 128)
HAND_SPEED_MPS = 0.25


class Race:
    """What the phone and the driving loop share: is a race on, since when, and the last picture."""

    def __init__(self, record: bool = True):
        self.lock = threading.Condition()
        self.record = record
        self.ready = self.running = self.quit = False
        self.number = 0                      # races started so far
        self.seconds, self.elapsed = 60, 0.0
        self.wheel, self.speed = 50.0, 0.0
        self.laps = self.off_track = None    # known in the simulator only
        self.message = "Getting ready"
        self.phone_seen = 0.0
        self.hand, self.hand_ts = (0.0, 0.0), -1.0          # (right, forward) in -1 .. 1, and when it came
        self.jpeg, self.jpeg_id = None, 0
        self.files = None

    # ---- phone side ----
    def start(self, seconds: int) -> bool:
        with self.lock:
            if not self.ready or self.running or seconds not in DURATIONS_S:
                return False
            self.seconds, self.elapsed, self.message = seconds, 0.0, "Racing"
            self.laps = self.off_track = None
            self.phone_seen = time.perf_counter()
            self.number += 1
            self.running = True
            return True

    def stop(self, message: str = "Stopped") -> None:
        with self.lock:
            if self.running:
                self.running, self.message = False, message
                self.wheel, self.speed = 50.0, 0.0

    def wait(self, waiting: bool) -> None:
        """During a race, the car stands still until the video is back."""
        with self.lock:
            if self.running:
                self.message = "No video: the car waits" if waiting else "Racing"

    def drive(self, right: float, forward: float) -> bool:
        """Command from the buttons of the phone. Refused during a race."""
        with self.lock:
            if not self.ready or self.running or not (math.isfinite(right) and math.isfinite(forward)):
                return False
            self.hand = tuple(min(1.0, max(-1.0, v)) for v in (right, forward))
            self.hand_ts, self.message = time.perf_counter(), "You are driving"
            return True

    def by_hand(self) -> tuple[float, float] | None:
        """(right, forward) while a button of the phone is held, else None."""
        with self.lock:
            fresh = time.perf_counter() - self.hand_ts < HAND_TIMEOUT_S
            return self.hand if fresh and not self.running else None

    def state(self) -> dict:
        with self.lock:
            self.phone_seen = time.perf_counter()
            if self.message == "You are driving" and self.phone_seen - self.hand_ts > HAND_TIMEOUT_S:
                self.message = "Ready to race"
            return dict(ready=self.ready, running=self.running, seconds=self.seconds, message=self.message,
                        left=round(max(0.0, self.seconds - self.elapsed), 1), wheel=round(self.wheel), speed=round(self.speed),
                        laps=None if self.laps is None else round(self.laps, 2), off_track=self.off_track)

    # ---- driving side ----
    def set_ready(self, ready: bool, message: str) -> None:
        with self.lock:
            self.ready, self.message = ready, message

    def tick(self, elapsed: float) -> None:
        """Time over, or nobody watching any more: stop."""
        self.elapsed = elapsed
        if elapsed >= self.seconds:
            self.stop("Time is up")
        elif time.perf_counter() - self.phone_seen > PHONE_TIMEOUT_S:
            self.stop("Phone disconnected, so the car stopped")

    def show(self, raw, frame, center, wheel: float, speed: float) -> None:
        """Publish one analysed image with the middle of the lane, and record it during a race."""
        vis = draw_lane_and_controls(frame, center, wheel, speed)
        self.wheel, self.speed = wheel, speed
        if self.running:
            if self.record:
                self._save(raw, vis, wheel, speed)
        elif self.files:
            self.close_files()
        ok, buf = cv2.imencode(".jpg", cv2.resize(vis, (640, 360), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self.lock:
                self.jpeg, self.jpeg_id = buf.tobytes(), self.jpeg_id + 1
                self.lock.notify_all()

    def _save(self, raw, vis, wheel: float, speed: float) -> None:
        if self.files is None:
            stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            path = {k: timestamped_path(str(HERE / "outputs" / f"app_{k}"), stamp) for k in ("raw.mp4", "overlay.mp4", "commands.csv")}
            f = open(path["commands.csv"], "w", newline="", encoding="utf-8")
            self.files = [open_writer(path["raw.mp4"], FPS), open_writer(path["overlay.mp4"], FPS), f, csv.writer(f), 0]
            self.files[3].writerow(["time", "frame", "wheel", "speed"])
        self.files[0].write(raw)
        self.files[1].write(vis)
        self.files[3].writerow([round(self.elapsed, 3), self.files[4], round(wheel, 2), round(speed, 2)])
        self.files[4] += 1

    def close_files(self) -> None:
        if self.files:
            self.files[0].release()
            self.files[1].release()
            self.files[2].close()
            self.files = None


class Pause:
    """Gap in the video during a race: when to stop, and when to go again."""

    def __init__(self):
        self.on, self.back, self.last = False, None, 0.0

    def due(self, age: float) -> bool:
        """`age` seconds without a new image: is it time to stop? True only once."""
        if age > PAUSE_S:
            self.back = None
            if not self.on:
                self.on = True
                return True
        return False

    def over(self, ts: float) -> bool:
        """A new image came at `ts`: is it a fresh one, and not one of the late images?"""
        if self.back is None:
            self.back = self.last = ts
        pace, self.last = ts - self.last, ts
        if ts - self.back < SETTLE_S or (pace < 0.02 and ts - self.back < 5 * SETTLE_S):
            return False
        self.on, self.back = False, None
        return True


# ================================ DRIVING LOOPS =================================
def drive_car(race: Race, args) -> None:
    """The real car: live video all the time, driving only while a race is on."""
    while not race.quit:
        race.set_ready(False, "Looking for the car. Is the computer on its Wi-Fi?")
        try:
            grabber = LatestFrameGrabber(args.rtsp)
        except RuntimeError:
            time.sleep(1.0)
            continue
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        car = make_driver(args)
        cmd, engaged = STOP, 0
        last_seq, prev_ts, last_send, t_start = -1, None, 0.0, 0.0
        pause = Pause()
        opened = time.perf_counter()
        try:
            while not race.quit:
                raw, ts, seq = grabber.get_latest()
                now = time.perf_counter()
                age = now - (ts if raw is not None else opened)
                if pause.on and not race.running:            # stopped from the phone meanwhile
                    pause = Pause()
                if raw is not None and seq != last_seq and pause.on and not pause.over(ts):
                    last_seq = seq                           # late image: still waiting
                elif raw is not None and seq != last_seq:
                    if last_seq < 0:
                        race.set_ready(True, "Ready to race")
                    dt, prev_ts, last_seq = (None if prev_ts is None else ts - prev_ts), ts, seq
                    raw = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)
                    car.see(raw, dt)
                    race.wait(False)
                    if race.running and engaged != race.number:
                        car.engage()
                        engaged, t_start = race.number, now
                    if race.running:
                        race.tick(now - t_start)
                    hand = race.by_hand()
                    if race.running:
                        cmd, wheel_byte, v = car.drive(), car.wheel, car.v_cmd
                    elif hand:
                        wheel_byte = round(128 + 64 * hand[0])
                        cmd = car.to_car(wheel_byte, round(128 + 60 * hand[1]), HAND_SPEED_MPS)
                        v = (cmd[1] - 128 - car.deadzone) * car.mps_per_unit
                    else:
                        cmd, wheel_byte, v = STOP, 128, 0.0
                    wheel, speed = commands_to_percent(wheel_byte, max(0.0, v), cmd[1])
                    last_send = 0.0                          # send it at once
                    race.show(raw, car.frame, car.centerline(), wheel, speed)
                if race.running and hasattr(car, "hold") and pause.due(age):
                    last_send = 0.0                          # stop at once
                    car.hold(age)
                    race.wait(True)
                if age > WATCHDOG_TIMEOUT_S and not pause.on:
                    race.stop("Video lost, so the car stopped")
                if pause.on or age > WATCHDOG_TIMEOUT_S or not (race.running or race.by_hand()):
                    cmd = STOP
                now = time.perf_counter()
                if now - last_send >= HEARTBEAT_INTERVAL_S:
                    send_drive(sock, args.ip, args.port, *cmd)
                    last_send = now
                if age > GIVE_UP_S:
                    break                                    # connect again
                time.sleep(0.002)
        finally:
            race.stop("Car disconnected")
            stop_car(sock, args.ip, args.port)
            sock.close()
            grabber.close()
            race.close_files()


def drive_sim(race: Race, args) -> None:
    """The simulator: a new run for each race, at real speed when the computer is fast enough.

    On the class mat ("tapis"), the simulated car is the measured one, driven by the same code as the real car.
    """
    from simulator import CarSim

    while not race.quit:
        with CarSim(args.sim, seed=race.number, real_car=args.sim == "tapis") as sim:
            car = make_driver(args) if sim.car else None
            undistort = CameraUndistorter(sim.fisheye)
            floor, motion, filt, fuse = FloorDetector(), MotionEstimator(), StateFilter(FPS), ObstacleFusion()
            pilot = Autopilot(FPS, latency_ms=sim.latency_ms)
            cmd, frames, off, number, moved = STOP, 0, 0, race.number, False
            due = time.perf_counter()
            while not race.quit:
                if race.running and moved:                   # driven by hand before: race from the start line
                    break
                if race.running and frames == 0:
                    number, due = race.number, time.perf_counter()
                raw = sim.step(*cmd)
                if car:
                    car.see(raw, sim.dt)
                    frame = car.frame
                else:
                    frame = undistort(raw)
                    mask, boundary = floor(frame)
                    a, w, _, _ = motion(frame, mask)
                    mask, boundary = fuse(mask, boundary, motion.obstacles)
                    state = filt.update(a, w)
                wheel, speed = 50.0, 0.0
                if race.running:
                    if car:
                        cmd = car.drive()
                        wheel, speed = commands_to_percent(car.wheel, max(0.0, car.v_cmd), cmd[1])
                    else:
                        cmd = pilot.decide(mask, boundary, state, floor.seen, dropped=motion.dropped)
                        wheel, speed = commands_to_percent(cmd[0], pilot.v_target, cmd[1])
                    frames += 1
                    if "laps" in sim.truth:
                        off += not sim.truth["on_track"]
                        race.laps, race.off_track = float(sim.truth["laps"]), round(off * sim.dt, 1)
                    race.tick(frames * sim.dt)
                elif hand := race.by_hand():
                    cmd, moved = (round(128 + 64 * hand[0]), round(128 + 35 * hand[1])), True
                    wheel, speed = commands_to_percent(cmd[0], HAND_SPEED_MPS if hand[1] > 0 else 0.0, cmd[1])
                    if car:
                        cmd = car.to_car(cmd[0], round(128 + 60 * hand[1]), HAND_SPEED_MPS)
                else:
                    cmd = STOP
                race.show(raw, frame, car.centerline() if car else lane_centerline(mask), wheel, speed)
                if frames and not race.running:              # race over: back to the start line for the next one
                    break
                if not race.ready:
                    race.set_ready(True, "Ready to race")
                due = max(due + sim.dt, time.perf_counter() - 0.2)
                time.sleep(max(0.0, due - time.perf_counter()))
            race.close_files()
            while not (race.quit or race.running or race.by_hand()) and frames and number == race.number:
                time.sleep(0.05)                             # keep the final picture until the next start


# ================================== WEB PAGE ====================================
def lan_ip() -> str:
    """Address of this computer on its main network (nothing is sent)."""
    for target in ("8.8.8.8", DEFAULT_CAR_IP):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            try:
                s.connect((target, 80))
                return s.getsockname()[0]
            except OSError:
                continue
    return "127.0.0.1"


def qr_png(text: str) -> bytes:
    code = cv2.QRCodeEncoder.create().encode(text)
    code = cv2.copyMakeBorder(code, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    return cv2.imencode(".png", cv2.resize(code, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST))[1].tobytes()


def make_handler(race: Race, key: str, phone_url: str):
    page = (HERE / "web_app.html").read_bytes()
    qr = qr_png(phone_url)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, kind: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _route(self) -> tuple[str, dict] | None:
            """Path and parameters, or None (and an answer) without the key of the QR code."""
            url = urlsplit(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if hmac.compare_digest(q.get("k", "").encode(), key.encode()):
                return url.path, q
            self._send(b"Scan the QR code shown on the computer to open the app.", "text/plain; charset=utf-8", 403)
            return None

        def do_GET(self) -> None:
            route = self._route()
            if route is None:
                return
            if route[0] == "/":
                self._send(page, "text/html; charset=utf-8")
            elif route[0] == "/state":
                self._send(json.dumps(race.state()).encode(), "application/json")
            elif route[0] == "/qr.png":
                self._send(qr, "image/png")
            elif route[0] == "/video":
                self._video()
            else:
                self._send(b"Not found", "text/plain", 404)

        def do_POST(self) -> None:
            route = self._route()
            if route is None:
                return
            if route[0] == "/start":
                s = route[1].get("s", "")
                ok = race.start(int(s) if s.isdecimal() else 0)
                self._send(json.dumps({"ok": ok}).encode(), "application/json", 200 if ok else 409)
            elif route[0] == "/drive":
                try:
                    ok = race.drive(float(route[1].get("x", 0)), float(route[1].get("y", 0)))
                except ValueError:
                    ok = False
                self._send(json.dumps({"ok": ok}).encode(), "application/json", 200 if ok else 409)
            elif route[0] == "/stop":
                race.stop()
                self._send(b'{"ok": true}', "application/json")
            else:
                self._send(b"Not found", "text/plain", 404)

        def _video(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = 0
            while not race.quit:
                with race.lock:
                    race.lock.wait_for(lambda: race.jpeg_id != last or race.quit, timeout=1.0)
                    jpeg, last_new = race.jpeg, race.jpeg_id
                if jpeg is None or last_new == last:
                    continue
                last = last_new
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg) + jpeg + b"\r\n")

        def log_message(self, *_args) -> None:
            pass

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False                              # on Windows, two copies could share the port and fight for the car

    def handle_error(self, _request, _client) -> None:
        pass                                                 # a phone that leaves in the middle of the video


def main() -> None:
    ap = argparse.ArgumentParser(description="Phone app for the autonomous RC car race")
    ap.add_argument("--sim", metavar="WORLD", help="use the simulator: track, suzuka, monaco, tapis, lab or desk")
    add_driver_args(ap)
    ap.add_argument("--ip", default=DEFAULT_CAR_IP)
    ap.add_argument("--port", type=int, default=DEFAULT_CONTROL_PORT)
    ap.add_argument("--rtsp", default=DEFAULT_RTSP_URL)
    ap.add_argument("--http-port", type=int, default=8000)
    ap.add_argument("--no-record", action="store_true", help="do not save the races in outputs/")
    ap.add_argument("--no-browser", action="store_true", help="do not open the page on this computer")
    args = ap.parse_args()
    take_priority()

    race, key = Race(record=not args.no_record), secrets.token_urlsafe(6)
    phone_url = f"http://{lan_ip()}:{args.http_port}/?k={key}"
    try:
        server = Server(("0.0.0.0", args.http_port), make_handler(race, key, phone_url))
    except OSError:
        raise SystemExit("The app is already running in another terminal. Close it there first (Ctrl+C), then start again.")

    def drive() -> None:
        try:
            (drive_sim if args.sim else drive_car)(race, args)
        finally:
            race.stop()
            race.set_ready(False, "The program has stopped. Look at the computer.")

    driver = threading.Thread(target=drive)
    driver.start()
    print(f"Phone (same network as this computer): {phone_url}")
    print("Ctrl+C here to quit.")
    if not args.no_browser:
        webbrowser.open(f"http://localhost:{args.http_port}/?k={key}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        race.quit = True                                     # the driving loop stops the car before it ends
        driver.join()
        server.server_close()


if __name__ == "__main__":
    main()
