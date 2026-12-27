"""Pilot for narrow roads: draws the ground, reads the borders, and plans manoeuvres, reverse included.

    car = LanePilot()                      # same use as drive_auto.CarDriver
    car.see(raw, dt); steer, throttle = car.drive()

1. ground_map.py draws the ground around the car and says where the car is on it.
2. The road is what can be reached without crossing a border. A wall behind the car, across the road it came from,
   gives the direction: the goal is the farthest visible point of the road on the other side.
3. From the position the car will have when the command arrives, hundreds of sequences of short arcs, forward and
   reverse, with the real steering angles of the car, are compared. The first arc of the best one is driven.
"""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path

import cv2
import numpy as np

from ground_map import CAM_FWD_M, CELL_M, SIZE, GroundMap, RoadReader, TurnMeter, wrap
from perception import CAM_HEIGHT_M, CAR_LENGTH_M, CAR_WIDTH_M, CX, CY, F_PX, H, WHEELBASE_M, CameraUndistorter, load_calib_flat

REAR_M = 0.5 * WHEELBASE_M                                   # rear axle behind the centre of the car
STOP = 128


class LanePilot:
    # --- driving
    V_FORWARD, V_REVERSE = 0.24, 0.20                        # m/s
    STEP_M, DEPTH, KEEP = 0.030, 11, 260                     # length of an arc, arcs in a sequence, sequences kept
    COMPUTING_MS = 35.0                                      # from the image to the command
    MARGIN_M = 0.007                                         # wanted around the car
    TURN_ERROR = 0.012                                       # of the turn seen on the walls between two images (rad)
    WALL_M = 0.10                                            # distance of the wall behind the car
    # --- cost of a sequence (s)
    STOP_S = 0.14                                            # the car still moves that long after the throttle is cut
    SWITCH_S = 0.9                                           # change of direction
    TURN_S = 0.30                                            # per radian between the car and the road at the end
    CLOSE_S = 1.2                                            # per second spent very close to a border
    CLOSE_M = 0.012                                          # very close = less than that beyond the margin
    WIGGLE_S = 0.02                                          # change of steering between two arcs
    LEARN_TURN = 0.4                                         # 0 = keep the measured steering
    REVERSE_S = 0.4                                          # per second spent in reverse

    def __init__(self, calib: str | Path = Path(__file__).with_name("real_car_calib.json"), fps: float = 25.0, undistort=None):
        cfg = load_calib_flat(calib)
        self.fps = fps
        self.offsets, self.degrees = np.array(cfg["steer_map"], float).T          # byte - 128, wheel angle (< 0 = left)
        self.deadzone, self.mps_per_unit = float(cfg["throttle_deadzone"]), float(cfg["mps_per_throttle_unit"])
        self.acc_rate, self.brake_tau = float(cfg["motor_acc_rate"]), float(cfg["motor_brake_tau_s"])
        # images until the one that shows the effect of a command, then the same in seconds
        self.delay = max(2, round((float(cfg["loop_delay_ms"]) + self.COMPUTING_MS) / 1000 * fps + 0.6))
        self.delay_s = self.shortest = self.delay / fps
        self.period = 1.0 / fps                                                    # usual time between two images
        lo, hi = self.degrees.min(), self.degrees.max()
        self.angles = np.array([lo, 0.55 * lo, 0.2 * lo, 0.12 * hi, 0.3 * hi, 0.6 * hi, hi])
        self.undistort = undistort or CameraUndistorter(0.0, str(calib))
        self.ground, self.reader, self.meter = GroundMap(self.undistort), RoadReader(), TurnMeter(self.undistort)
        self.ground.set_camera_tilt(float(cfg.get("pitch_deg", 0.0)), float(cfg.get("roll_deg", 0.0)))
        self.gain = 1.0                                                            # real speed / expected speed (battery)
        self.turn = {-1: 1.0, 1: 1.0}                                              # real turn / expected turn, left and right
        half = 0.5 * CAR_LENGTH_M - 0.5 * CAR_WIDTH_M + 0.006
        self.circles = np.array([-half, -half / 3, half / 3, half])               # the car = 4 circles
        self.radius = 0.5 * CAR_WIDTH_M + 0.002
        self.engage()

    def engage(self) -> None:
        """New run from here. What was learnt about the car (battery, steering, tilt of the camera) is kept."""
        self.ground.reset()
        self.reader.road = None
        self.clock = 0.0                                                           # time of the last image
        self.sent = deque([(-9.0, 0.0, STOP)], maxlen=40)                          # commands: time, wheel angle, throttle
        self.speed = 0.0                                                           # at the time of the last image
        self.gain = float(np.clip(self.gain, 0.8, 1.25))
        self.turn = {side: float(np.clip(v, 0.85, 1.15)) for side, v in self.turn.items()}
        self.told = True                                                           # was a command sent since the last image?
        self.steady = 0
        self.count = np.zeros(3)                                                   # expected distance, real one, images
        self.turned = {-1: np.zeros(2), 1: np.zeros(2)}                            # expected and real turn since the last lesson
        self.trail = [(0.0, 0.0, 0.0, 0.0)]                                        # where the car went forward: x, y, heading, distance
        self.wall_at, self.wall = -self.WALL_M, (-self.WALL_M, 0.0, 0.0)           # wall behind the car: distance along the trail, position
        self.at = self.ground.origin.copy()
        self.turn_of = 0                                                           # the road is read again every other image
        self.road_ok = False
        self.why = ""                                                              # what the car is doing
        self.gear, self.pause, self.wheel, self.v_cmd = 0, 0, STOP, 0.0
        self.plan = None
        self.last_angle = 0.0
        self.lost = 0

    # ------------------------------ model of the car -------------------------
    def _next_speed(self, v: float, throttle: int, dt: float) -> float:
        units = abs(throttle - 128) - self.deadzone
        target = math.copysign(max(0.0, units) * self.mps_per_unit * self.gain, throttle - 128)
        rate = self.acc_rate if abs(target) > abs(v) and target * v >= 0 else 1.0 / self.brake_tau
        return v + (target - v) * min(1.0, rate * dt)

    @staticmethod
    def _move(x, y, th, dist, angle_deg):
        """The car goes `dist` metres (< 0 = reverse) with a constant wheel angle (> 0 = right)."""
        k = -np.tan(np.radians(angle_deg)) / WHEELBASE_M
        turn = k * dist
        mid = th + 0.5 * turn
        rx, ry = x - REAR_M * np.cos(th), y - REAR_M * np.sin(th)                  # rear axle: moves along the car
        chord = dist * np.sinc(0.5 * turn / math.pi)
        th = th + turn
        return rx + chord * np.cos(mid) + REAR_M * np.cos(th), ry + chord * np.sin(mid) + REAR_M * np.sin(th), th

    def _command(self, t: float) -> tuple[float, int]:
        """Command in force at time t. Counted in seconds: the computer may skip images."""
        return next(((a, thr) for sent, a, thr in reversed(self.sent) if sent <= t + 0.002), (0.0, STOP))

    def _real(self, angle):
        """Wheel angle that the car really takes, learnt while driving."""
        return np.where(np.asarray(angle) < 0, np.asarray(angle) * self.turn[-1], np.asarray(angle) * self.turn[1])

    def _learn_car(self, old, turn: float, expected: float, angle: float) -> None:
        """Compares the motion seen on the ground with the expected one: battery and steering change every time."""
        self.steady = self.steady + 1 if abs(expected) * self.fps > 0.85 * self.V_REVERSE else 0
        if self.ground.score < 0.6 or self.steady < 6:                            # not while the motor speeds up
            return
        new = self.ground.pose
        done = (new[0] - old[0]) * math.cos(old[2]) + (new[1] - old[1]) * math.sin(old[2])
        self.count += (abs(expected), done * math.copysign(1.0, expected), 1)
        if self.count[2] >= 12:
            ratio = float(np.clip(self.count[1] / self.count[0], 0.7, 1.4))
            self.gain = float(np.clip(self.gain * ratio ** 0.4, 0.6, 1.5))
            self.count[:] = 0
        side = -1 if angle < 0 else 1
        if abs(turn) > 0.008:
            self.turned[side] += (abs(turn), wrap(new[2] - old[2]) * math.copysign(1.0, turn))
        if self.turned[side][0] > 0.35:
            ratio = float(np.clip(self.turned[side][1] / self.turned[side][0], 0.7, 1.4))
            self.turn[side] = float(np.clip(self.turn[side] * ratio ** self.LEARN_TURN, 0.75, 1.3))
            self.turned[side][:] = 0

    # ------------------------------ perception -------------------------------
    def see(self, raw: np.ndarray, dt: float | None = None) -> None:
        dt = min(dt or 1.0 / self.fps, 0.3)                                        # a slow computer skips images
        if not self.told:
            self.sent.append((self.clock, 0.0, STOP))
        self.told = False
        self.clock += dt
        # a slow computer is busy nearly all the time between two images: its commands leave that much later
        self.period += 0.2 * (dt - self.period)
        self.delay_s = self.shortest + max(0.0, 0.85 * self.period - self.COMPUTING_MS / 1000)
        self.delay = max(2, round(self.delay_s * self.fps))
        angle, throttle = self._command(self.clock - self.delay_s)
        before = self.speed
        self.speed = self._next_speed(self.speed, throttle, dt)
        x, y, th = self.ground.pose
        nx, ny, nth = self._move(x, y, th, 0.5 * (before + self.speed) * dt, self._real(angle))
        old = self.ground.pose.copy()
        seen = self.meter.turn(raw)                                               # turn seen on the walls, better than the expected one
        if seen is None:
            ok = self.ground.update(raw, nx - x, ny - y, nth - th)
        else:
            go = 0.5 * (before + self.speed) * dt
            middle = th + 0.5 * seen
            sx = go * math.cos(middle) - REAR_M * (math.cos(th) - math.cos(th + seen))
            sy = go * math.sin(middle) - REAR_M * (math.sin(th) - math.sin(th + seen))
            ok = self.ground.update(raw, sx, sy, seen, turn_error=self.TURN_ERROR)
        self.lost = 0 if ok else self.lost + 1
        if ok:
            self.reader.learn(self.ground)
            self._learn_car(old, nth - th, 0.5 * (before + self.speed) * dt, angle)
        x, y, th = self.ground.pose
        far = [math.hypot(x - t[0], y - t[1]) for t in self.trail]
        k = max(int(np.argmin(far[-60:])) + len(far) - len(far[-60:]), 0)
        lx, ly, _, way = self.trail[k]
        if far[k] > 0.008 and self.speed > 0 and (x - lx) * math.cos(th) + (y - ly) * math.sin(th) > 0:
            del self.trail[k + 1:]                                                # after a reverse, the new way replaces the old one
            way += far[k]
            self.trail.append((x, y, th, way))
            del self.trail[:-200]
        # the wall behind the car follows it along the trail, and never comes back when the car reverses
        if way - self.WALL_M > self.wall_at:
            self.wall_at = way - self.WALL_M
            wx, wy, wth, at = min(self.trail, key=lambda t: abs(t[3] - self.wall_at))
            if self.wall_at < at:                                                 # before the start of the trail
                wx, wy = wx - (at - self.wall_at) * math.cos(wth), wy - (at - self.wall_at) * math.sin(wth)
            self.wall = wx, wy, wth
        self.raw = raw

    # ------------------------------ road -------------------------------------
    def _cell(self, x, y):
        """Position -> cell of the road maps (which are not redone at each image)."""
        o = self.at
        return (x - o[0]) / CELL_M, (y - o[1]) / CELL_M

    def _wall(self, free: np.ndarray) -> np.ndarray:
        """Closes the road behind the car, from border to border, by the shortest way -> cells just after the wall."""
        x, y, th = self.wall
        cx, cy = self._cell(x, y)
        r = np.arange(0, 0.30 / CELL_M)
        best = None
        for turn in np.radians((0, 15, -15, 30, -30, 45, -45, 60, -60)):          # in a hairpin, the road is not square to the car
            ends, total = [], 0
            for side in (-1, 1):
                dx, dy = -side * math.sin(th + turn), side * math.cos(th + turn)
                u = np.clip(np.round((cx + dx * r) / 2).astype(int), 0, SIZE // 2 - 1)
                v = np.clip(np.round((cy + dy * r) / 2).astype(int), 0, SIZE // 2 - 1)
                hit = np.flatnonzero(self.border2[v, u])
                k = int(hit[0]) + 1 if len(hit) else len(r) - 1
                ends.append((int(round((cx + dx * k) / 2)), int(round((cy + dy * k) / 2))))
                total += k
            if best is None or total < best[0] - 3:
                best = (total, ends)
        cv2.line(free, *best[1], 0, 3)
        after = np.zeros_like(free)
        for d in (0.02, 0.03, 0.04):
            cv2.circle(after, (int(round((cx + d / CELL_M * math.cos(th)) / 2)), int(round((cy + d / CELL_M * math.sin(th)) / 2))), 2, 1, -1)
        return after & free

    @staticmethod
    def _spread(free: np.ndarray, start: np.ndarray, limit: int = 260) -> np.ndarray:
        """Distance (cells of 8 mm) from `start` to each free cell, going around the borders."""
        cross, square = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), np.ones((3, 3), np.uint8)
        front = cv2.bitwise_and(start, free)
        steps = np.zeros(free.shape, np.uint16)                                   # images of the spread that saw each cell done
        done, size, i = front, cv2.countNonZero(front), 0
        while size and i < limit:
            steps += done
            done = cv2.bitwise_or(cv2.bitwise_and(cv2.dilate(done, square if i % 2 else cross), free), done)
            now = cv2.countNonZero(done)
            i += 1
            if now == size:
                break
            size = now
        return np.where(done > 0, i - steps.astype(np.int16), 999).astype(np.int16)

    def read_road(self, pose) -> bool:
        self.at = self.ground.origin.copy()
        border, known = self.reader.read(self.ground)
        # thin slices of ground never seen: same as what is around them
        size = np.ones((11, 11), np.uint8)
        hole = (cv2.morphologyEx(known.astype(np.uint8), cv2.MORPH_CLOSE, size) > 0) & ~known
        border |= hole & (cv2.morphologyEx(border.astype(np.uint8), cv2.MORPH_CLOSE, size) > 0)
        known = known | hole
        if self.trail[-1][3] < 0.10:                                              # start: the car was put on the road, facing it
            a, b = (tuple(int(v) for v in self._cell(d, 0.0)) for d in (0.0, 0.13))
            start = cv2.line(np.zeros(border.shape, np.uint8), a, b, 1, int(0.055 / CELL_M)) > 0
            border, known = border & ~start, known | start
        x, y, th = pose
        # the ground under and beside the car was never seen at the start: taken as road
        cx, cy = self._cell(x, y)
        near = np.zeros(border.shape, np.uint8)
        cv2.circle(near, (int(cx), int(cy)), int(0.11 / CELL_M), 1, -1)
        usable = known | (near > 0)
        blocked = (border | ~usable).astype(np.uint8)
        self.clear = cv2.distanceTransform(1 - blocked, cv2.DIST_L2, 5) * CELL_M                 # to the border or the unknown
        self.clear_border = cv2.distanceTransform(1 - border.astype(np.uint8), cv2.DIST_L2, 5) * CELL_M
        self.border2 = border.reshape(SIZE // 2, 2, SIZE // 2, 2).any(axis=(1, 3))
        room = cv2.resize(self.clear, (SIZE // 2, SIZE // 2), interpolation=cv2.INTER_AREA)
        for need in (0.026, 0.020, 0.014):                                       # way wide enough for the car
            free = (room > need).astype(np.uint8)
            open_road = free.copy()
            away = self._spread(free, self._wall(free))
            reach = np.where(away < 900, away, -1)
            if reach.max() > 14:
                break
        else:
            return False
        self.away = reach
        goal = (reach >= reach.max() - 3).astype(np.uint8)
        self.togo = self._spread(open_road, goal).astype(np.float32) * 2 * CELL_M     # through the wall if the car is behind it
        far = self.togo > 7
        self.togo[far] = 2.0
        m = cv2.GaussianBlur(self.togo, (0, 0), 1.5)
        self.slope = -cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3), -cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3)
        self.goal_m = float(reach.max()) * 2 * CELL_M
        return True

    # ------------------------------ manoeuvres -------------------------------
    def _look(self, img, x, y, half=False):
        u, v = self._cell(x, y)
        if half:
            u, v = 0.5 * u, 0.5 * v
        n = img.shape[0] - 1
        return img[np.clip(np.round(v), 0, n).astype(np.intp), np.clip(np.round(u), 0, n).astype(np.intp)]

    def _room(self, x, y, th):
        """Free space around the car (m), < 0 when a border is under it."""
        c, s = np.cos(th), np.sin(th)
        return np.min([self._look(self.clear_border, x + r * c, y + r * s) for r in self.circles], axis=0) - self.radius

    def _end_cost(self, x, y, th):
        togo = self._look(self.togo, x, y, True)
        way = np.arctan2(self._look(self.slope[1], x, y, True), self._look(self.slope[0], x, y, True))
        off = np.abs((th - way + math.pi) % (2 * math.pi) - math.pi)
        off = np.where(togo < 0.03, 0.0, off)
        return togo / self.V_FORWARD + self.TURN_S * off

    def search(self, pose, gear: int, angle: float, speed_now: float = 0.0, margin: float | None = None):
        """-> (gear, wheel angle, plan) of the best sequence of arcs from `pose`."""
        margin = self.MARGIN_M if margin is None else margin
        n = len(self.angles)
        x, y, th = (np.array([v]) for v in pose)
        cost, g, a = np.zeros(1), np.array([gear]), np.array([angle])
        first = np.array([-1])
        here = float(self._room(x, y, th)[0])
        best = None
        gears, wheels = np.repeat([1, -1], n), np.tile(self.angles, 2)
        real = dict(zip(self.angles, self._real(self.angles)))
        real_wheels = np.array([real[v] for v in wheels])
        parents, history = [], []
        for level in range(self.DEPTH):
            m = len(x)
            i = np.repeat(np.arange(m), 2 * n)
            ng, na = np.tile(gears, m), np.tile(wheels, m)
            nx, ny, nth, ra = x[i], y[i], th[i], np.tile(real_wheels, m)
            speed = np.where(ng > 0, self.V_FORWARD, self.V_REVERSE)
            c = cost[i] + self.STEP_M / speed * np.where(ng > 0, 1.0, 1.0 + self.REVERSE_S) + self.WIGGLE_S * np.abs(na - a[i]) / 10
            c += np.where((ng != g[i]) & (g[i] != 0), self.SWITCH_S, 0.0)
            alive = np.ones(len(i), bool)
            # change of direction: first the distance needed to stop, with the wheels as they are
            if level == 0:
                roll = np.where(ng * speed_now < 0, speed_now * self.STOP_S, 0.0)
            else:
                roll = np.where(ng != g[i], g[i] * np.where(g[i] > 0, self.V_FORWARD, self.V_REVERSE) * self.STOP_S, 0.0)
            if roll.any():
                nx, ny, nth = self._move(nx, ny, nth, roll, self._real(a[i]))
                room = self._room(nx, ny, nth)
                alive &= (roll == 0) | (room > margin) | (level < 1)
                c += np.where(roll != 0, self.CLOSE_S * self.STOP_S * np.clip(1 - (room - self.MARGIN_M) / self.CLOSE_M, 0, 2), 0.0)
            for _ in range(2):
                nx, ny, nth = self._move(nx, ny, nth, ng * self.STEP_M / 2, ra)
                room = self._room(nx, ny, nth)
                alive &= (room > margin) | ((room > here + 0.0015) & (level < 3))           # already too close: get away
                c += self.CLOSE_S * self.STEP_M / speed / 2 * np.clip(1 - (room - self.MARGIN_M) / self.CLOSE_M, 0, 1)
            k = np.flatnonzero(alive)
            if not len(k):
                break
            nx, ny, nth, c, ng, na, i = nx[k], ny[k], nth[k], c[k], ng[k], na[k], i[k]
            total = c + self._end_cost(nx, ny, nth)
            order = np.argsort(total)
            key = (np.round(nx[order] / 0.012).astype(np.int64) * 7919 + np.round(ny[order] / 0.012).astype(np.int64)) * 97 \
                + np.round(nth[order] / 0.2).astype(np.int64) * 2 + (ng[order] > 0)
            _, unique = np.unique(key, return_index=True)
            order = order[np.sort(unique)][:self.KEEP]
            x, y, th, cost, g, a, parent = nx[order], ny[order], nth[order], c[order], ng[order], na[order], i[order]
            parents.append(parent)
            history.append((x, y, th, g, a))
            t = float(total[order[0]])
            best = (t, level, 0)                                                 # the longest sequences are the best informed
            if float(self._look(self.togo, x[:1], y[:1], True)[0]) < 0.02:
                break
        if best is None:
            return 0, angle, []
        t, level, j = best
        steps = []
        for l in range(level, -1, -1):
            X, Y, T, G_, A = history[l]
            steps.append((float(X[j]), float(Y[j]), float(T[j]), int(G_[j]), float(A[j])))
            j = int(parents[l][j])
        steps.reverse()
        return steps[0][3], steps[0][4], steps

    # ------------------------------ commands ---------------------------------
    def drive(self) -> tuple[int, int]:
        # where the car will be when this command acts
        x, y, th = self.ground.pose
        v, dt = self.speed, 1.0 / self.fps
        for i in range(1, self.delay):
            angle, throttle = self._command(self.clock + i * dt - self.delay_s)
            w = self._next_speed(v, throttle, dt)
            x, y, th = self._move(x, y, th, 0.5 * (v + w) * dt, self._real(angle))
            v = w
        pose = (float(x), float(y), float(th))
        gear, angle, self.plan = 0, 0.0, []
        if self.reader.road is not None and self.lost < 8:
            if self.turn_of % 2 == 0 or not self.road_ok:
                self.road_ok = self.read_road(pose)
            self.turn_of += 1
            for margin in (self.MARGIN_M, -0.004, -0.05) if self.road_ok else ():       # on a border: get out all the same
                gear, angle, self.plan = self.search(pose, self.gear, self.last_angle, v, margin)
                if gear:
                    break
        self.why = "forward" if gear > 0 else "reverse" if gear < 0 else "no way" if self.road_ok else "no road"
        if gear == 0:
            throttle = STOP
        elif self.gear and gear != self.gear and abs(v) > 0.03:          # stop before changing direction
            throttle, self.why = STOP, "change"
        else:
            self.gear = gear
            want = self.V_FORWARD if gear > 0 else self.V_REVERSE
            units = self.deadzone + want / (self.mps_per_unit * self.gain)
            if abs(v) < 0.6 * want:
                units += 5                                               # the motor is slow to start
            throttle = 128 + gear * int(round(min(units, 34)))
        self.last_angle = angle
        self.sent.append((self.clock, angle, throttle))
        self.told = True
        self.wheel = int(round(128 + 64 * (angle / abs(self.degrees.min()) if angle < 0 else angle / self.degrees.max())))
        self.v_cmd = 0.0 if throttle == STOP else gear * (self.V_FORWARD if gear > 0 else self.V_REVERSE)
        return int(round(128 + float(np.interp(angle, self.degrees, self.offsets)))), throttle

    def to_car(self, wheel: int, thr: int, v_target: float) -> tuple[int, int]:
        """Driving by hand: wheel (128 +- 64) and direction (thr - 128) -> bytes for the car. The pilot goes on
        learning the car and its camera meanwhile."""
        part = float(np.clip((wheel - 128) / 64.0, -1.0, 1.0))
        angle = part * (abs(self.degrees.min()) if part < 0 else self.degrees.max())
        gear = int(np.sign(thr - 128))
        throttle = 128 + gear * int(round(min(self.deadzone + v_target / (self.mps_per_unit * self.gain), 34)))
        self.sent.append((self.clock, angle, throttle))
        self.told = True
        return int(round(128 + float(np.interp(angle, self.degrees, self.offsets)))), throttle

    # ------------------------------ pictures ---------------------------------
    @property
    def frame(self) -> np.ndarray:
        """Last image without the distortion of the lens."""
        return self.undistort(self.raw)

    def centerline(self) -> np.ndarray:
        """Middle of the road ahead, as (u, v) points of `frame`."""
        if self.reader.road is None or self.lost >= 8 or not (self.told and self.road_ok or self.read_road(tuple(self.ground.pose))):
            return np.zeros((0, 2), np.int32)
        x, y, th = self.ground.pose
        cx, cy = (int(np.clip(v / 2, 0, SIZE // 2 - 1)) for v in self._cell(x, y))
        near = self.away[max(cy - 2, 0):cy + 3, max(cx - 2, 0):cx + 3]
        if not (near >= 0).any():
            return np.zeros((0, 2), np.int32)
        points, last = [], None
        first = int(near.max())
        for d in range(first, min(int(self.away.max()) - 4, first + int(0.45 / CELL_M / 2)), 2):     # same distance = across the road
            v, u = np.nonzero((self.away >= d) & (self.away < d + 2))
            if not len(u):
                break
            middle = np.array([u.mean(), v.mean()])
            if last is not None and np.hypot(*(middle - last)) > 6:
                break
            last = middle
            points.append(self.at + (2 * middle + 0.5) * CELL_M)
        if len(points) < 5:
            return np.zeros((0, 2), np.int32)
        p = np.array(points)
        p = np.stack([np.convolve(np.pad(p[:, i], 2, mode="edge"), np.ones(5) / 5, mode="valid") for i in (0, 1)], 1) - (x, y)
        ahead, left = p[:, 0] * math.cos(th) + p[:, 1] * math.sin(th) - CAM_FWD_M, -p[:, 0] * math.sin(th) + p[:, 1] * math.cos(th)
        k = ahead > 0.045
        stop = len(k) if k.all() else int(np.argmin(k)) if k[0] else int(np.argmax(k))            # the part in front, in one piece
        begin = 0 if k[0] else stop
        keep = slice(begin, len(k) if begin else stop)
        ahead, left = ahead[keep], left[keep]
        cut = np.flatnonzero(ahead <= 0.045)
        ahead, left = (ahead[:cut[0]], left[:cut[0]]) if len(cut) else (ahead, left)
        pitch, roll = self.ground.lean + self.ground.tilt
        u = CX - F_PX * left / ahead
        v = CY + F_PX * (CAM_HEIGHT_M / ahead - (pitch - roll * left / ahead))
        return np.rint(np.stack([u, v], 1)[(np.abs(u - CX) < 2 * CX) & (v < 2 * H)]).astype(np.int32)

    def picture(self, size: int = 220) -> np.ndarray:
        """The ground as the car draws it: borders in red, car in blue, manoeuvre in yellow (reverse in pink)."""
        g = self.ground
        im = np.clip(g.color, 0, 255).astype(np.uint8)
        if self.reader.road is not None:
            border, _ = self.reader.read(g)
            im[border] = (0.4 * im[border] + np.array((0, 0, 150))).astype(np.uint8)
        k = size / SIZE
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
        at = lambda px, py: tuple(int(round(v / CELL_M * k)) for v in (px - g.origin[0], py - g.origin[1]))
        for step in self.plan or []:
            cv2.circle(im, at(step[0], step[1]), 2, (0, 255, 255) if step[3] > 0 else (255, 0, 255), -1)
        x, y, th = g.pose
        c, s = math.cos(th), math.sin(th)
        box = [at(x + a * c - b * s, y + a * s + b * c) for a, b in ((.035, .015), (.035, -.015), (-.035, -.015), (-.035, .015))]
        cv2.polylines(im, [np.array(box, np.int32)], True, (255, 200, 0), 1, cv2.LINE_AA)
        return im[::-1].copy()                                    # y goes up
