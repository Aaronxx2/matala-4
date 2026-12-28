"""Simple pilot: follows the dashed line in the middle of the road.

    car = DashPilot()                      # same use as LanePilot
    car.see(raw, dt); steer, throttle = car.drive()

Each image is flattened into a view from above. The dashes that follow one another ahead of the car make the path, and
the car aims at a point of the path a little further on. The only memory is that path: it moves with the car, for the
part hidden under the bonnet and for the images where the dashes are not seen. The car turns badly to the left: when
the path turns more than it can, it reverses a little with the wheels to the right, which brings its nose to the left.
"""
from __future__ import annotations

from collections import deque
import math

import cv2
import numpy as np

from ground_map import CELL_M, NEAR_M, SIDE_M, CAM_FWD_M, RoadReader
from lane_pilot import REAR_M, STOP, LanePilot
from perception import CAM_HEIGHT_M, CX, CY, F_PX, H, WHEELBASE_M


class GroundSpeed:
    """Speed of the car read on the ground: the view of a moment ago, turned by the rotation seen on the walls and moved
    forward by the right distance, falls on the view of now. The battery makes the speed change by half for the same command."""
    AGO_S = 0.10                                    # age of the older view, at least
    STEP_M = 0.004
    SAME = 0.88                                     # likeness of two views taken from the same place

    def __init__(self, ground):
        near = ground.seen & (ground.z + CAM_FWD_M < 0.30)
        self.seen = ground.seen.astype(np.float32)
        self.around = np.maximum(cv2.blur(self.seen, (15, 15)), 1e-3)
        self.near = cv2.erode(near.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        self.past = deque(maxlen=8)
        self.views = deque(maxlen=4)                                 # the last ones, whatever the rotation

    @staticmethod
    def _alike(a: np.ndarray, b: np.ndarray) -> float:
        """1 = the same drawing on the ground."""
        return float(a @ b) / max(math.sqrt(float(a @ a) * float(b @ b)), 1e-6)

    def read(self, view: np.ndarray, dt: float, turn: float | None) -> float | None:
        """New view, seconds and rotation since the last one -> speed (m/s), or None. 0 = the car does not move."""
        if turn is None:
            self.past.clear()
        light = view.astype(np.float32).mean(axis=2) * self.seen
        ink = np.clip(1.0 - light / np.maximum(cv2.blur(light, (15, 15)) / self.around, 1.0), 0.0, 1.0) * self.seen
        now = ink[self.near]
        still = len(self.views) == 4 and self._alike(self.views[0], now) > self.SAME
        self.views.append(now)
        ago, turned, old = 0.0, 0.0, None
        if self.past:
            ago, turned = dt, turn
            for ink_then, dt_then, turn_then in reversed(self.past):
                old = ink_then
                if ago >= self.AGO_S or dt_then is None:
                    break
                ago, turned = ago + dt_then, turned + turn_then
        self.past.append((ink, dt if turn is not None else None, turn))
        if still:
            return 0.0
        if old is None or not self.AGO_S <= ago < 0.35:
            return None
        c, s = math.cos(turned), math.sin(turned)
        x0, y0 = NEAR_M + CAM_FWD_M, -SIDE_M
        fit = []
        for go in np.arange(0.0, 0.6 * ago, self.STEP_M):
            x = go * math.cos(turned / 2) - REAR_M * (1 - c)
            y = go * math.sin(turned / 2) + REAR_M * s
            new_to_old = np.array([[c, s, (s * x0 + c * y0 + y - y0) / CELL_M], [-s, c, (c * x0 - s * y0 + x - x0) / CELL_M]])
            then = cv2.warpAffine(old, new_to_old, old.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)[self.near]
            fit.append(self._alike(then, now))
        k = int(np.argmax(fit))
        if not 0 < k < len(fit) - 1 or fit[k] < 0.5:
            return None
        top = 0.5 * (fit[k - 1] - fit[k + 1]) / min(fit[k - 1] - 2 * fit[k] + fit[k + 1], -1e-6)
        return (k + top) * self.STEP_M / ago


class DashPilot(LanePilot):
    MARK = 0.80                                     # a dash is at most this bright next to the road around it
    DASH_M = (0.008, 0.105)                         # length of a dash: longer = border of the road
    GAP_M = 0.085                                   # longest gap between two dashes
    AIM_M = 0.115                                   # the car aims at the path that far ahead of its rear axle
    OFF_M = 0.035                                   # full left would leave the path by more than that: reverse
    BACK_M = 0.13                                   # longest reverse
    BACK_TO = 20.0                                  # it ends when the nose is that close to the path (deg): it still rolls a little
    ROLL_M = 0.03                                   # the car still goes that far forward before it reverses
    INSIDE_M = -0.010                               # the reverse may end that far inside the bend
    FAR_M = 0.32                                    # further, the lines are too blurred (from the centre of the car)
    BLIND_M = 0.16                                  # distance driven without seeing any dash
    CLEAR_M = 0.02                                  # a mark closer than that to a long line is a piece of this line
    BEND, TIGHT_M = 0.45, 0.08                      # the road turns by BEND + gap / TIGHT_M at most between two dashes
    # --- the real car, measured on the boards on 27 December 2026
    V_FORWARD = 0.24                                # with a full battery the car went at 0.36, and left the road in the bends
    SLOWEST = 20                                    # smallest throttle (bytes from neutral)
    GAIN = 1.6                                      # real speed on the boards / speed measured on 25 December, learnt while driving
    PITCH_DEG = -1.0                                # of the camera: 0 to -3 from one run to another
    REACT_S = 0.17                                  # from the image to the first effect of its command
    LAG_S = 0.04                                    # then the wheels take that long to turn
    LOAD = 1.5                                      # throttle lost at full right (bytes), learnt while driving

    def __init__(self, *args, **kwargs):
        self.load, self.bite = self.LOAD, 0.9                         # `bite`: real turn / expected turn, to the right
        super().__init__(*args, **kwargs)
        self.gain = self.GAIN
        self.lessons, self.least = 0, self.SLOWEST
        self.ground.set_camera_tilt(self.PITCH_DEG, 0.0)
        self.ground_speed = GroundSpeed(self.ground)
        self.shortest = self.REACT_S

    def _roll(self, v: float, deg: float, angle: float, throttle: int, dt: float) -> tuple[float, float]:
        """Speed and wheel angle after `dt` with this command: the wheels take time, and turning costs speed."""
        deg += (angle - deg) * min(1.0, dt / self.LAG_S)
        units = max(0.0, abs(throttle - STOP) - self.deadzone - self.load * (deg / 27.3) ** 2)
        target = math.copysign(units * self.mps_per_unit * self.gain, throttle - STOP)
        rate = self.acc_rate if abs(target) > abs(v) and target * v >= 0 else 1.0 / self.brake_tau
        return v + (target - v) * min(1.0, rate * dt), deg

    def engage(self) -> None:
        gain = self.gain
        super().engage()
        self.gain = gain                                             # what was learnt is kept for the next run
        self.deg = 0.0                                               # angle of the wheels now (> 0 = right)
        self.forward_s = 0.0                                         # going forward since
        self.still = 0.0                                             # does not move in spite of the throttle since
        self.held = False                                            # stopped since the last image, for lack of video
        self.path = np.array([(-0.05, 0.0), (0.12, 0.0)])            # x ahead, y to the left of the car (m)
        self.dashes = []
        self.blind = 0.0                                             # driven since the last dash seen (m)
        self.back = 0.0                                              # left to reverse (m)
        self.search = 0.15                                           # left to reverse when lost (m)

    def hold(self, after: float) -> None:
        """No image any more: the car was told to stop, `after` seconds after the last one."""
        self.sent.append((self.clock + after, self.last_angle, STOP))
        self.told = self.held = True

    def _coast(self, dt: float) -> tuple[float, float, float]:
        """Motion of the car during a gap in the video, command after command."""
        x = y = turn = 0.0
        h = 0.02
        for i in range(round(dt / h)):
            angle, throttle = self._command(self.clock - dt + i * h - self.delay_s)
            before = self.speed
            self.speed, self.deg = self._roll(self.speed, self.deg, angle, throttle, h)
            x, y, turn = self._move(x, y, turn, 0.5 * (before + self.speed) * h, self._turning(self.deg))
        self.forward_s, self.held = 0.0, False
        self.ground_speed.past.clear()
        return x, y, turn

    def _turning(self, deg: float) -> float:
        """Wheel angle that turns as much as the car really does."""
        return deg * self.bite if deg > 0 else deg

    def _learn(self, v: float, seen: float, dt: float, angle: float, throttle: int) -> None:
        """Speed read on the ground, against the expected one: battery, bends, steering."""
        units = max(throttle - STOP - self.deadzone, 1.0)
        self.lessons += 1
        rate = max(0.05, 0.25 / self.lessons ** 0.5)                 # fast at first: the first bend comes early
        if abs(angle - self.deg) < 3:
            if abs(self.deg) < 14:
                expected = (units - self.load * (self.deg / 27.3) ** 2) * self.mps_per_unit
                self.gain += rate * (float(np.clip(v / max(expected, 0.05), 0.7, 2.2)) - self.gain)
            else:
                lost = (units - v / (self.mps_per_unit * self.gain)) / (self.deg / 27.3) ** 2
                self.load += 0.05 * (float(np.clip(lost, 0.0, 8.0)) - self.load)
            if self.deg > 6:
                expected = self.speed * math.tan(math.radians(self.deg)) / WHEELBASE_M
                self.bite += 0.04 * (float(np.clip(-seen / dt / max(expected, 0.1), 0.6, 1.3)) - self.bite)
        self.speed += max(0.2, rate) * (v - self.speed)

    def _follow(self, raw: np.ndarray, view: np.ndarray, dt: float) -> tuple[float, float, float, float]:
        """Motion of the car since the last image, and distance."""
        angle, throttle = self._command(self.clock - self.delay_s)
        before = self.speed
        for _ in range(2):
            self.speed, self.deg = self._roll(self.speed, self.deg, angle, throttle, dt / 2)
        self.forward_s = self.forward_s + dt if throttle > STOP else 0.0
        seen = self.meter.turn(raw)
        v = self.ground_speed.read(view, dt, seen)
        stuck = self.still > 0.2
        self.still = self.still + dt if v == 0.0 and self.forward_s > 0.45 else 0.0
        if self.still > 0.2 and not stuck:
            self.least = min(max(self.least, throttle - STOP) + 1, 25)                     # this throttle is not enough today
        if v is not None and self.forward_s > 0.45 and v > 0.08:
            self._learn(v, seen, dt, angle, throttle)
        go = 0.5 * (before + self.speed) * dt
        x, y, turn = self._move(0.0, 0.0, 0.0, go, self._turning(self.deg))
        if seen is not None:                                         # turn seen on the walls, better than the expected one
            turn = seen
            x = go * math.cos(turn / 2) - REAR_M * (1 - math.cos(turn))
            y = go * math.sin(turn / 2) + REAR_M * math.sin(turn)
        return x, y, turn, go

    # ------------------------------ perception -------------------------------
    def see(self, raw: np.ndarray, dt: float | None = None) -> None:
        dt = min(dt or 1.0 / self.fps, 5.0 if self.held else 0.3)
        if not self.told:
            self.sent.append((self.clock, 0.0, STOP))
        self.told = False
        self.clock += dt
        if not self.held:
            self.period += 0.2 * (dt - self.period)
        self.delay_s = self.shortest + max(0.0, 0.85 * self.period - self.COMPUTING_MS / 1000)
        self.delay = max(2, round(self.delay_s * self.fps))
        view = self.ground.flatten(raw)
        if self.held:
            x, y, turn = self._coast(dt)
            go = math.hypot(x, y)
            self.meter.turn(raw)                                     # its last image is too old: start again from this one
        else:
            x, y, turn, go = self._follow(raw, view, dt)
        c, s = math.cos(turn), math.sin(turn)
        p = self.path - (x, y)
        self.path = np.stack([p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c], 1)
        self.blind += abs(go)
        self.raw = raw
        self.dashes = self.chain(self.marks(view))
        if self.dashes:
            self.blind, self.search = 0.0, 0.15
            seen = np.concatenate([np.array(d) for d in self.dashes])
            to_start, to_end = (np.hypot(*(self.path - p).T) for p in (seen[0], seen[-1]))
            if to_start.min() > 0.05:                                # found again after being lost: go there
                self.path = np.concatenate([np.zeros((1, 2)), seen])
            else:                                                    # what is behind, what is seen, and the rest of the bend out of view
                a, b = int(np.argmin(to_start)), int(np.argmin(to_end))
                rest = self.path[b + 2:b + 42] if to_end[b] < 0.03 and b >= a else np.zeros((0, 2))
                if len(rest) > 4:                                    # it must go on in the direction of the last dash
                    t, last = rest[4] - seen[-1], seen[-1] - seen[-2]
                    if t @ last < 0.5 * np.hypot(*t) * np.hypot(*last):
                        rest = rest[:0]
                self.path = np.concatenate([self.path[max(a - 14, 0):max(a - 1, 0)], seen, rest])
            self.path = self._even(self.path)
        self.road_ok = self.blind < self.BLIND_M

    @staticmethod
    def _even(p: np.ndarray) -> np.ndarray:
        """Same path with a point every centimetre, without its small corners."""
        way = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        keep = np.r_[True, np.diff(way) > 1e-4]
        way, p = way[keep], p[keep]
        if len(p) < 2:
            return p
        t = np.arange(0.0, way[-1] + 0.005, 0.01)
        q = np.stack([np.interp(t, way, p[:, i]) for i in (0, 1)], 1)
        if len(q) > 6:
            m = np.stack([np.convolve(np.pad(q[:, i], 2, mode="reflect", reflect_type="odd"), np.ones(5) / 5, mode="valid") for i in (0, 1)], 1)
            q = m
        return q

    def marks(self, view: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Small lines of the flattened view, dark on a light road or light on a dark road: their two ends (x, y)."""
        seen = self.ground.seen
        level = RoadReader.lab(view)[:, :, 0]
        rows = int((0.20 - NEAR_M) / CELL_M)
        near = level[:rows][seen[:rows]]
        road = float(np.median(near)) if len(near) else 128.0
        if road < 85.0:
            level = 255.0 - level
        square = np.ones((11, 11), np.uint8)
        around = cv2.dilate(np.where(seen, level, 0), square)
        around = cv2.erode(np.where(around > 0, around, 255), square)
        mark = (seen & (self.ground.z + CAM_FWD_M < self.FAR_M) & (level < self.MARK * around)).astype(np.uint8)
        n, label, stats, _ = cv2.connectedComponentsWithStats(mark, connectivity=8)
        found = []
        self.solid = np.zeros(mark.shape, np.uint8)                  # borders of the road: our dashes are never behind one
        for k in range(1, n):
            a, b, w, h, area = stats[k]
            long = math.hypot(w, h) * CELL_M
            if long > self.DASH_M[1] + 0.02:
                self.solid[b:b + h, a:a + w] |= (label[b:b + h, a:a + w] == k).astype(np.uint8)
            if area < 3 or not self.DASH_M[0] < long < self.DASH_M[1] + 0.02:
                continue
            v, u = np.nonzero(label[b:b + h, a:a + w] == k)
            p = np.stack([(v + b) * CELL_M + NEAR_M + CAM_FWD_M, (u + a) * CELL_M - SIDE_M], 1)
            middle = p.mean(axis=0)
            q = p - middle
            _, axes = np.linalg.eigh(q.T @ q)
            t, side = q @ axes[:, 1], q @ axes[:, 0]
            if np.ptp(t) + CELL_M > self.DASH_M[1] or np.ptp(side) > 0.02 + 0.2 * np.ptp(t):
                continue
            found.append((middle + axes[:, 1] * t.min(), middle + axes[:, 1] * t.max()))
        # far away, the end of a border is blurred and breaks into small pieces, which look like dashes
        r = int(round(self.CLEAR_M / CELL_M))
        near = cv2.dilate(self.solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        self.solid = cv2.dilate(self.solid, np.ones((3, 3), np.uint8))
        return [m for m in found if not near[self._cell(0.5 * (m[0] + m[1]))]]

    @staticmethod
    def _cell(p) -> tuple[int, int]:
        """Row and column of a point of the view, for a point inside it."""
        return round(float((p[0] - NEAR_M - CAM_FWD_M) / CELL_M)), round(float((p[1] + SIDE_M) / CELL_M))

    def _behind(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Is there a solid line between these two points?"""
        n = int(np.hypot(*(b - a)) / 0.003) + 2
        p = a + (b - a) * np.linspace(0.0, 1.0, n)[:, None]
        r, c = np.round((p[:, 0] - NEAR_M - CAM_FWD_M) / CELL_M).astype(int), np.round((p[:, 1] + SIDE_M) / CELL_M).astype(int)
        ok = (r >= 0) & (r < self.solid.shape[0]) & (c >= 0) & (c < self.solid.shape[1])
        return bool(self.solid[r[ok], c[ok]].any())

    def chain(self, marks) -> list[tuple[np.ndarray, np.ndarray]]:
        """The dashes of our road, from the nearest: each one goes on in the direction of the last one."""
        ahead = self.path[self.path[:, 0] > 0.0]
        if len(ahead) < 2:
            ahead = self.path[-2:]
        lost = self.blind > 0.6 * self.BLIND_M                       # then any dash ahead will do
        chain, end, way = [], None, None
        left = list(marks)
        while left:
            best = None
            for i, (a, b) in enumerate(left):
                for s, e in ((a, b), (b, a)):
                    d = (e - s) / max(float(np.hypot(*(e - s))), 1e-6)
                    if end is None:                                  # first dash: close to the path already known
                        k = int(np.argmin(np.hypot(*(ahead - s).T)))
                        j = min(k, len(ahead) - 2)
                        t = ahead[j + 1] - ahead[j]
                        t = t / max(float(np.hypot(*t)), 1e-6)
                        r = s - ahead[k]
                        off, on = abs(float(r[1] * t[0] - r[0] * t[1])), abs(float(r @ t))
                        turn = math.acos(float(np.clip(d @ t, -1, 1)))
                        k = 0 if lost else k
                        if lost:
                            turn = abs(math.atan2(d[1], d[0]))
                            if turn > 1.2:
                                continue
                            cost = float(np.hypot(*s)) + 0.05 * turn
                        elif off > 0.030 + 0.4 * on or on > 0.12 or turn > 0.9 or s[0] > 0.30:
                            continue
                        else:
                            cost = off + 0.03 * turn + 0.5 * float(s[0])
                    else:
                        r = s - end
                        gap = float(np.hypot(*r))
                        if gap > self.GAP_M:
                            continue
                        bend = math.acos(float(np.clip((r @ way) / max(gap, 1e-6), -1, 1))) if gap > 0.008 else 0.0
                        turn = math.acos(float(np.clip(d @ way, -1, 1)))
                        if bend > min(1.5, self.BEND + gap / self.TIGHT_M) or turn > 2.0:
                            continue
                        cost = gap + 0.04 * bend + 0.03 * turn
                    if (best is None or cost < best[0]) and not self._behind(ahead[0] if end is None and lost else ahead[k] if end is None else end, s):
                        best = (cost, i, s, e, d)
            if best is None:
                break
            _, i, s, e, d = best
            chain.append((s, e))
            end, way = e, d if way is None or np.hypot(*(e - s)) > 0.015 else 0.5 * (d + way)
            way = way / np.hypot(*way)
            left.pop(i)
        return chain

    # ------------------------------ driving ----------------------------------
    @staticmethod
    def _centre(pose):
        """Pose whose rear axle is at the centre of `pose`: to measure the distance from the centre of the car."""
        x, y, th = pose
        return x + REAR_M * math.cos(th), y + REAR_M * math.sin(th), th

    def _aim(self, x: float, y: float, th: float, far: float):
        """Point of the path at `far` from the rear axle, seen from there (ahead, left), and direction of the path there."""
        p = self.path
        t = p[-1] - p[-min(len(p), 5)]
        t = t / max(float(np.hypot(*t)), 1e-6)
        p = np.concatenate([p, p[-1] + t * np.arange(0.01, 0.25, 0.01)[:, None]])      # straight on after the last dash
        rx, ry = x - REAR_M * math.cos(th), y - REAR_M * math.sin(th)
        d = np.hypot(p[:, 0] - rx, p[:, 1] - ry)
        k = int(np.argmin(d))
        m = min(k + int(np.argmax(d[k:] > far)) if (d[k:] > far).any() else len(p) - 1, len(p) - 1)
        q, w = p[m] - (rx, ry), p[m] - p[max(m - 3, 0)]
        c, s = math.cos(th), math.sin(th)
        way = math.atan2(w[1], w[0]) - th
        return q[0] * c + q[1] * s, -q[0] * s + q[1] * c, (way + math.pi) % (2 * math.pi) - math.pi

    def drive(self) -> tuple[int, int]:
        # where the car will be when the wheels have followed this command
        x, y, th, v, deg, dt = 0.0, 0.0, 0.0, self.speed, self.deg, 0.02
        for i in range(round((self.delay_s + 0.7 * self.LAG_S) / dt)):
            angle, throttle = self._command(self.clock + i * dt - self.delay_s)
            w, deg = self._roll(v, deg, angle, throttle, dt)
            x, y, th = self._move(x, y, th, 0.5 * (v + w) * dt, self._turning(deg))
            v = w
        lo, hi = float(self.degrees.min()), float(self.degrees.max())
        ahead, side, way = self._aim(x, y, th, self.AIM_M)
        k = 2.0 * side / max(ahead * ahead + side * side, 1e-4)
        angle = -math.degrees(math.atan(WHEELBASE_M * k))
        angle = float(np.clip(angle / self.bite if angle > 0 else angle, lo, hi))
        if ahead < 0:
            angle = lo if side > 0 else hi
        gear = 1
        if self.back > 0:                                             # reversing: until the nose is on the path again
            self.back -= max(-v, 0.0) * self.period
            _, _, turn_left = self._aim(x, y, th, 0.09)
            if turn_left < math.radians(self.BACK_TO) or self.back <= 0:
                self.back = 0.0
            else:
                gear, angle = -1, hi
        elif self.road_ok and angle <= lo + 0.1:                      # full left: is it enough?
            out = 0.0
            for far in (0.05, 0.09, 0.13):
                _, off, _ = self._aim(*self._centre(self._move(x, y, th, far, lo)), 0.0)
                out = max(out, off)
            if out > self.OFF_M:                                      # no: reverse from the place where that ends on the path
                start = self._move(x, y, th, self.ROLL_M, lo)
                for back in np.arange(0.03, self.BACK_M + 0.005, 0.01):
                    end = self._move(*start, -back, hi)
                    _, off, turn = self._aim(*end, 0.06)
                    if turn < math.radians(self.BACK_TO):
                        break
                if off > self.INSIDE_M:
                    self.back, gear, angle = float(back) + 0.02, -1, hi
        if not self.road_ok:                                          # lost: back a little, to see the dashes again
            gear, angle, self.back = 0, 0.0, 0.0
            if self.search > 0:
                gear = -1
                self.search -= max(-v, 0.0) * self.period
        self.why = "forward" if gear > 0 else "reverse" if gear < 0 else "no dashes"
        if gear == 0:
            throttle = STOP
        elif self.gear and gear != self.gear and abs(v) > 0.04:       # stop before changing direction
            throttle, self.why = STOP, "change"
        else:
            self.gear = gear
            want = self.V_FORWARD if gear > 0 else self.V_REVERSE
            units = self.deadzone + want / (self.mps_per_unit * self.gain) + (5 if abs(v) < 0.4 * want else 0)
            units += min(self.load, 6.0) * (angle / 27.3) ** 2         # or the car nearly stops at full right
            if self.still > 0.2:                                       # stuck: more throttle until it moves
                units += 5 + 6 * (self.still - 0.2)
            throttle = STOP + gear * int(round(min(max(units, self.least), 34)))
        self.last_angle = angle
        self.sent.append((self.clock, angle, throttle))
        self.told = True
        self.wheel = int(round(128 + 64 * (angle / abs(lo) if angle < 0 else angle / hi)))
        self.v_cmd = 0.0 if throttle == STOP else gear * (self.V_FORWARD if gear > 0 else self.V_REVERSE)
        return int(round(128 + float(np.interp(angle, self.degrees, self.offsets)))), throttle

    # ------------------------------ pictures ---------------------------------
    def centerline(self) -> np.ndarray:
        """The path ahead, as (u, v) points of `frame`."""
        ahead, left = self.path[:, 0] - CAM_FWD_M, self.path[:, 1]
        ahead, left = ahead[ahead > 0.045], left[ahead > 0.045]
        if len(ahead) < 2 or not self.road_ok:
            return np.zeros((0, 2), np.int32)
        pitch, roll = self.ground.lean
        u, v = CX - F_PX * left / ahead, CY + F_PX * (CAM_HEIGHT_M / ahead - (pitch - roll * left / ahead))
        return np.rint(np.stack([u, v], 1)[(np.abs(u - CX) < 2 * CX) & (v < 2 * H)]).astype(np.int32)

    def picture(self, size: int = 220) -> np.ndarray:
        """The ground seen now, with the path in yellow."""
        im = np.clip(self.ground.flatten(self.raw), 0, 255).astype(np.uint8)
        for x, y in self.path:
            r, c = int(round((x - CAM_FWD_M - NEAR_M) / CELL_M)), int(round((y + SIDE_M) / CELL_M))
            if 0 <= r < im.shape[0] and 0 <= c < im.shape[1]:
                im[r, c] = (0, 255, 255)
        im = cv2.rotate(im[:, ::-1], cv2.ROTATE_180)[:, ::-1]          # ahead = up, left = left
        k = size / max(im.shape[:2])
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        return cv2.copyMakeBorder(im, 0, size - im.shape[0], 0, size - im.shape[1], cv2.BORDER_CONSTANT)
