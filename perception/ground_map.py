"""Picture of the ground drawn by the car while it drives, and position of the car on it.

    ground = GroundMap(undistorter)
    ok = ground.update(raw, dx, dy, dtheta)    # raw camera image, motion expected since the last one
    ground.pose                                 # x, y (m) and heading (rad) of the car, from where it started

Each image is flattened into a view from above, moved over the ground already drawn until both agree (Gauss-Newton on
the position, the heading, and the small tilt of the camera), then added to the drawing. Nothing about the track is
known beforehand. The drawing follows the car: a square of about 1 m.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from perception import CAM_HEIGHT_M, CAM_TO_FRONT_M, CAR_LENGTH_M, H, W

CELL_M = 0.004
SIZE = 288                                          # cells per side of the drawing (1.15 m)
BLOCK_PX = 10                                       # size of the blocks checked for a frozen image
CAM_FWD_M = 0.5 * CAR_LENGTH_M - CAM_TO_FRONT_M     # lens ahead of the centre of the car
NEAR_M, FAR_M, SIDE_M = 0.054, 0.40, 0.30           # part of the ground that is read
TILT_FREE = 0.003                                   # shaking of the camera between two images (rad)
NOISE_FLOOR, NOISE_GAIN = 4.0, 200.0                  # how much a match on a plain ground is worth
KEEP_OLD = 0.8
MIN_SCORE = 0.45                                    # agreement under which the match is not trusted


def _bar(angle_deg: float, cells: int = 9) -> np.ndarray:
    """Short line in one direction, to follow the lines painted on the ground."""
    m, c = np.zeros((cells, cells), np.uint8), cells // 2
    dx, dy = round(c * math.cos(math.radians(angle_deg))), round(c * math.sin(math.radians(angle_deg)))
    return cv2.line(m, (c - dx, c - dy), (c + dx, c + dy), 1)


BARS = [_bar(a) for a in np.arange(0, 180, 22.5)]


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class TurnMeter:
    """How much the car turned between two images, seen on what is above the floor: walls, furniture. The road alone
    can mislead (straight lines, dashes that all look alike), and the car does not always turn as it is told."""

    STEP = 0.0040                                                    # rad per column of the strip

    def __init__(self, undistorter):
        az, h = np.meshgrid(np.arange(-224, 224) * self.STEP, np.linspace(-0.46, -0.05, 100))
        u, v = undistorter.raw_pixels(np.tan(az), h / np.cos(az))      # a turn moves the whole strip sideways
        self.maps = ((u + 0.5) / 2 - 0.5).astype(np.float32), ((v + 0.5) / 2 - 0.5).astype(np.float32)
        self.last = None

    def turn(self, raw: np.ndarray) -> float | None:
        """Angle since the last image (rad, > 0 = to the left), None when it cannot be read."""
        half = cv2.resize(cv2.cvtColor(raw[:H // 2 + 20], cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        strip = cv2.remap(half, *self.maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        last, self.last = self.last, strip
        if last is None:
            return None
        p = cv2.goodFeaturesToTrack(last, 90, 0.01, 7)
        if p is None or len(p) < 12:
            return None
        # rough turn first: the middle of the last strip is searched in the new one, both reduced
        a, b = (cv2.resize(s, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) for s in (last, strip))
        found = cv2.matchTemplate(b, a[2:-2, 28:-28], cv2.TM_CCOEFF_NORMED)
        _, best, _, at = cv2.minMaxLoc(found)
        rough = 4.0 * (at[0] - 28) if best > 0.5 else 0.0
        lk = dict(winSize=(21, 21), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        shift = np.array((rough, 0.0), np.float32)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(last, strip, p, p + shift, **lk)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(strip, last, q, q - shift, **lk)
        good = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (np.abs(back - p).max(axis=(1, 2)) < 1.5)
        if good.sum() < 10:
            return None
        move = (q - p)[good, 0, 0]
        middle = float(np.median(move))
        agree = np.abs(move - middle) < 3.0                          # people walking do not agree with the walls
        return float(move[agree].mean()) * self.STEP if agree.mean() > 0.5 else None


class GroundMap:
    def __init__(self, undistorter):
        z, l = np.meshgrid(np.arange(NEAR_M, FAR_M, CELL_M), np.arange(-SIDE_M, SIDE_M + 1e-6, CELL_M), indexing="ij")
        self.z, self.l, self.shape = z.astype(np.float32), l.astype(np.float32), z.shape
        self.undistorter = undistorter
        self.tilt = np.zeros(2)                                      # pitch, roll (rad) not yet in the tables below
        self.finder = TiltFinder(self)
        self.set_camera_tilt(0.0, 0.0)
        self.reset()

    def _tables(self, lean: np.ndarray) -> None:
        """Where each ground cell is in the raw image, for a camera that leans that much (pitch, roll)."""
        z, l = self.z.astype(float), self.l.astype(float)
        self.lean, self.tilt = np.array(lean, float), np.zeros(2)
        u, v = self.undistorter.raw_pixels(-l / z, CAM_HEIGHT_M / z - (self.lean[0] - self.lean[1] * l / z))
        self.seen = (u > 4) & (u < W - 5) & (v > 0) & (v < H - 4)
        # A cell covers many image pixels: near the car it is read in a reduced image, and always at 3 points side by
        # side, or the thin lines of the road would have holes.
        l3 = (l[:, :, None] + np.array((-1, 0, 1)) * CELL_M / 3).reshape(len(l), -1)
        z3 = np.repeat(z, 3, axis=1)
        u3, v3 = self.undistorter.raw_pixels(-l3 / z3, CAM_HEIGHT_M / z3 - (self.lean[0] - self.lean[1] * l3 / z3))
        self.reads = [(k, np.nonzero(where.any(1))[0], ((u3 + 0.5) / k - 0.5).astype(np.float32), ((v3 + 0.5) / k - 0.5).astype(np.float32))
                      for k, where in ((4, z < 0.12), (2, (z >= 0.12) & (z < 0.2)), (1, z >= 0.2))]
        self.block_uv = ((u + 0.5) / BLOCK_PX - 0.5).astype(np.float32), ((v + 0.5) / BLOCK_PX - 0.5).astype(np.float32)
        self.inner = cv2.erode(self.seen.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=0).astype(np.float32)
        self.quality = (np.minimum(1.0, (0.10 / z) ** 2) * self.seen).astype(np.float32)
        self.trust = (1.0 / (1.0 + (z / 0.25) ** 2)).astype(np.float32)
        self.levels = []                                             # coarse then fine: blur (cells), cells used
        for blur, step in ((3.0, 3), (1.3, 2)):
            pick = np.zeros(self.shape, bool)
            pick[::step, ::step] = True
            pick &= self.seen
            norm = np.maximum(cv2.GaussianBlur(self.seen.astype(np.float32), (0, 0), blur), 1e-3)[:, :, None]
            self.levels.append((blur, pick, norm, z[pick], l[pick], self.trust[pick].astype(float)))

    def reset(self) -> None:
        """New drawing. The tilt of the camera, once found, is kept."""
        if np.abs(self.tilt).max() > 0.001:
            self._tables(self.lean + self.tilt)
        self.pose = np.zeros(3)
        self.finder.reset()
        self.origin = np.array([-0.5 * SIZE * CELL_M] * 2)           # position of the corner of the drawing
        self.color = np.zeros((SIZE, SIZE, 3), np.float32)           # rows = y, columns = x
        self.weight = np.zeros((SIZE, SIZE), np.float32)             # 0 = never seen
        self.when = np.full((SIZE, SIZE), -1e9, np.float32)          # image number of the last view
        self.images = self.unsure = 0
        self.lines = np.zeros((SIZE, SIZE), np.float32)              # black lines seen lately, see RoadReader.read
        self.lines_at = -1
        self.now = None                                              # last view: part of the drawing, colours, cells seen
        self.score = 1.0
        self.last_raw = None

    # ------------------------------ reading ----------------------------------
    def flatten(self, raw: np.ndarray) -> np.ndarray:
        out = np.zeros((*self.shape, 3), np.float32)
        im, done = raw, 1
        for k, rows, u, v in reversed(self.reads):
            if k != done:
                im, done = cv2.resize(im, None, fx=done / k, fy=done / k, interpolation=cv2.INTER_AREA), k
            r = slice(int(rows[0]), int(rows[-1]) + 1)
            wide = cv2.remap(im, u[r], v[r], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            out[r] = cv2.resize(wide.astype(np.float32), (self.shape[1], len(wide)), interpolation=cv2.INTER_AREA)
        out[~self.seen] = 0
        return out

    def fresh_cells(self, raw: np.ndarray) -> np.ndarray:
        """Cells whose image really changed: the video codec does not send again the blocks that change little, so
        they show the ground of an earlier moment."""
        last, self.last_raw = self.last_raw, raw
        if last is None:
            return self.seen
        size = (W // BLOCK_PX, H // BLOCK_PX)
        moved = cv2.resize(cv2.absdiff(raw, last), size, interpolation=cv2.INTER_AREA).max(axis=2) > 0
        fresh = cv2.remap(moved.astype(np.float32), *self.block_uv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return self.seen & (fresh > 0.99)

    # ------------------------------ matching ---------------------------------
    def _drawing(self, blur: float, box):
        """Blurred drawing with its slopes (per metre) and where it is known, in the part of the ground in view."""
        w = np.minimum(self.weight[box], 1.0)
        norm = cv2.GaussianBlur(w, (0, 0), blur)
        m = cv2.GaussianBlur(self.color[box] * w[:, :, None], (0, 0), blur) / np.maximum(norm, 1e-3)[:, :, None]
        k = 1 / (8 * CELL_M)
        slopes = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3, scale=k), cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3, scale=k)
        return m, *slopes, (norm > 0.35).astype(np.float32)

    def _view(self, pose):
        """Rows and columns of the drawing that the camera can see from `pose`, with some room around."""
        a = np.array([-0.7, -0.35, 0.0, 0.35, 0.7]) + pose[2]
        x = np.r_[pose[0], pose[0] + 0.52 * np.cos(a)]
        y = np.r_[pose[1], pose[1] + 0.52 * np.sin(a)]
        lo = [int(np.clip((v.min() - 0.05 - o) / CELL_M, 0, SIZE - 32)) for v, o in ((x, self.origin[0]), (y, self.origin[1]))]
        hi = [int(np.clip((v.max() + 0.05 - o) / CELL_M, a + 32, SIZE)) for v, o, a in ((x, self.origin[0], lo[0]), (y, self.origin[1], lo[1]))]
        self.corner = self.origin + np.array(lo) * CELL_M
        return np.s_[lo[1]:hi[1], lo[0]:hi[0]]

    def _cells(self, x, y):
        return (((x - self.corner[0]) / CELL_M).astype(np.float32).reshape(1, -1),
                ((y - self.corner[1]) / CELL_M).astype(np.float32).reshape(1, -1))

    def _match(self, drawing, values, z, l, trust, p, steps, prior, stiff):
        m, gx, gy, known = drawing
        p = p.copy()
        look = lambda img, at: cv2.remap(img, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[0]
        for k in range(steps + 1):
            x, y, th, pitch, roll = p
            zz = 1.0 / np.maximum(1.0 / z + (pitch - roll * l / z) / CAM_HEIGHT_M, 0.5)
            ll, f = l * zz / z, zz + CAM_FWD_M
            c, s = math.cos(th), math.sin(th)
            X, Y = x + f * c - ll * s, y + f * s + ll * c
            at = self._cells(X, Y)
            w = trust * (look(known, at) > 0.9)
            sw = float(w.sum())
            if sw < 60:
                return p, 0.0, None
            M = look(m, at)
            mm, mv = (w @ M) / sw, (w @ values) / sw
            A, B = M - mm, values - mv
            saa, sab, sbb = float((w @ (A * A)).sum()), float((w @ (A * B)).sum()), float((w @ (B * B)).sum())
            score = sab / math.sqrt(max(saa * sbb, 1e-6))
            gain = float(np.clip(sab / max(saa, 1e-6), 0.4, 2.5))
            if k == steps:
                return p, score, (math.sqrt(sbb / max(saa, 1e-6)), mm, mv, sbb / sw)
            r = B - gain * A
            size = np.sqrt((r * r).sum(1))
            wr = w * np.minimum(1.0, 1.5 * float(np.median(size)) / np.maximum(size, 1e-3))
            Gx, Gy = gain * look(gx, at), gain * look(gy, at)
            dz = -zz * zz / CAM_HEIGHT_M                              # effect of the pitch on the depth
            ax, ay = c - (ll / zz) * s, s + (ll / zz) * c             # motion of a cell when its depth grows
            slope = Gx * ax[:, None] + Gy * ay[:, None]
            J = np.stack([Gx, Gy, Gx * (y - Y)[:, None] + Gy * (X - x)[:, None], slope * dz[:, None],
                          slope * (-dz * ll / zz)[:, None]]).reshape(5, -1)
            noise = max(float((wr * size * size).sum() / max(float(wr.sum()), 1e-6)), NOISE_FLOOR) * NOISE_GAIN
            Jw = J * np.repeat(wr, 3) / noise
            Hm = Jw @ J.T + np.diag(stiff)
            g = Jw @ r.reshape(-1) + stiff * (prior - p)
            lim = np.array((0.02, 0.02, 0.15, 0.02, 0.02))
            p += np.clip(np.linalg.solve(Hm, g), -lim, lim)

    def camera_tilt_deg(self) -> np.ndarray:
        """Pitch (> 0: looks down more than expected) and roll of the camera, found while driving."""
        return np.degrees(self.lean + self.tilt)

    def set_camera_tilt(self, pitch_deg: float, roll_deg: float) -> None:
        self.measured = np.radians((pitch_deg, roll_deg))
        self._tables(self.measured)

    def update(self, raw: np.ndarray, dx: float = 0.0, dy: float = 0.0, dtheta: float = 0.0, spread: float = 1.0,
               turn_error: float = 0.10) -> bool:
        """New image. `dx`, `dy`, `dtheta`: motion expected since the last one (and error of `dtheta`, in rad)
        -> position trusted?"""
        top, fresh = self.flatten(raw), self.fresh_cells(raw)
        view = top
        guess = np.array([*(self.pose + (dx, dy, dtheta)), *self.tilt])
        ok = True
        still = math.hypot(dx, dy) < 0.0005 and self.images > 0 and fresh.sum() < 0.3 * self.seen.sum()
        if still:                                                      # stopped, and the video does not change either
            self.sure = self.score >= MIN_SCORE
            return True
        if self.images:
            stiff = 1.0 / np.array([0.02 * spread, 0.02 * spread, turn_error * spread, TILT_FREE, TILT_FREE]) ** 2
            p, info, box = guess, None, self._view(guess)
            data = []
            for blur, pick, norm, z, l, trust in self.levels:
                values = (cv2.GaussianBlur(top, (0, 0), blur) / norm)[pick].astype(float)
                data.append((self._drawing(blur, box), values, z, l, trust * fresh[pick]))
            p, _, _ = self._match(*data[0], p, 5, guess, stiff)
            p, self.score, info = self._match(*data[1], p, 4, guess, stiff)
            if self.score < MIN_SCORE and spread > 0:                  # wider search around the expected position
                tries = [guess + (a * 0.02, b * 0.02, c * 0.17, 0, 0) for a in (-1, 0, 1) for b in (-1, 0, 1)
                         for c in ((-1, 0, 1) if turn_error > 0.05 else (0,))]
                found = sorted((self._match(*data[0], t, 4, t, stiff) for t in tries), key=lambda f: -f[1])[:3]
                for q, _, _ in found:
                    q, s, i = self._match(*data[1], q, 4, q, stiff)
                    if s > self.score + 0.05:
                        p, self.score, info = q, s, i
            ok = info is not None and (self.score >= MIN_SCORE or info[3] < 12.0)      # 12: plain ground, nothing to match
            if ok and self.score >= MIN_SCORE:
                self.pose = p[:3]
                gain, mm, mv, _ = info
                # brightness of the drawing, which itself stays close to that of the camera
                gain = float(np.clip(gain, 0.7, 1.4)) ** 0.9
                top = (top - mv.astype(np.float32)) / gain + (0.9 * mm + 0.1 * mv).astype(np.float32)
            else:
                self.pose = guess[:3]
        self.sure = ok
        self.unsure = 0 if ok else self.unsure + 1
        if self.unsure >= 10:                                          # lost: draw again from here
            self.weight[:] = 0
            self.lines[:] = 0
            self.finder.reset()
            self.unsure, ok = 0, True
        self.images += 1
        self._recentre()
        if ok:
            self.finder.add(view, fresh, raw)
            self._draw(top, fresh)
            if np.abs(self.tilt).max() > 0.010:                        # the view must show the ground up to 40 cm
                self._tables(self.lean + self.tilt)
                self.finder.read_again()
        return ok

    # ------------------------------ drawing ----------------------------------
    def _recentre(self) -> None:
        shift = np.round((self.pose[:2] - self.origin) / CELL_M - 0.5 * SIZE).astype(int)
        if np.abs(shift).max() < 24:
            return
        M = np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]])
        move = lambda a, v: cv2.warpAffine(a, M, (SIZE, SIZE), flags=cv2.INTER_NEAREST, borderValue=v)
        self.color, self.weight, self.when = move(self.color, (0, 0, 0)), move(self.weight, 0), move(self.when, -1e9)
        self.lines = move(self.lines, 0)
        self.origin = self.origin + shift * CELL_M
        self.now = None                                                # it was placed on the drawing before the move

    def _draw(self, top: np.ndarray, fresh: np.ndarray) -> None:
        x, y, th = self.pose
        # ground cells around the view -> cells of the flattened view (with the tilt)
        c, s = math.cos(th), math.sin(th)
        cam = np.array([x + CAM_FWD_M * c, y + CAM_FWD_M * s])
        lo = np.maximum(((cam - FAR_M * 1.1 - self.origin) / CELL_M).astype(int), 0)
        hi = np.minimum(((cam + FAR_M * 1.1 - self.origin) / CELL_M).astype(int) + 1, SIZE)
        gx, gy = np.meshgrid(self.origin[0] + np.arange(lo[0], hi[0]) * CELL_M - cam[0],
                             self.origin[1] + np.arange(lo[1], hi[1]) * CELL_M - cam[1])
        zz, ll = gx * c + gy * s, -gx * s + gy * c
        safe = np.maximum(zz, 1e-3)
        z = 1.0 / np.maximum(1.0 / safe - (self.tilt[0] - self.tilt[1] * ll / safe) / CAM_HEIGHT_M, 0.5)
        col = ((ll * z / safe + SIDE_M) / CELL_M).astype(np.float32)
        row = np.where(zz > 0.02, (z - NEAR_M) / CELL_M, -9).astype(np.float32)
        q = cv2.remap(self.quality * fresh, col, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        new = cv2.remap(top, col, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        box = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
        whole = cv2.remap(self.inner, col, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        q[(q < 0.03) | (whole < 0.99)] = 0                           # not the edge of the view, half empty
        self.now = box, new, q > 0
        old = self.weight[box]
        a = q / np.maximum(q + KEEP_OLD * old, 1e-6)                      # the nearest views count most
        self.color[box] += a[:, :, None] * (new - self.color[box])
        self.weight[box] = np.where(q > 0, np.maximum(KEEP_OLD * old + q, old * 0.9), old)
        self.when[box][q > 0] = self.images


class TiltFinder:
    """How the camera leans (pitch, roll). One degree is enough to misread the far ground by 20 %, and it changes with
    the car and the ground. Two views of the same ground taken a few centimetres apart agree only with the right tilt."""

    NEAR, WANTED, FAR = 0.035, 0.08, 0.13              # distance between the two views (m)
    STEP_M = 0.010                                     # a new comparison after that distance
    BELIEVED = 0.030                                   # doubt at the start (rad)
    CLEAR = 0.009, 0.016                               # a ground without drawings says less than that: not used (rad)
    REACH = 0.060                                      # the tilt never goes further from the measured one (rad)
    ERROR = 0.008, 0.020                               # doubt of one comparison, at best: pitch, roll (rad)
    STALE = 0.25                                       # weight of what the video did not send again (it changed little)
    DRIFT = 0.0010                                     # change of the tilt between two comparisons (rad)

    def __init__(self, ground: GroundMap):
        self.ground = ground
        Z, L = np.meshgrid(np.arange(0.075, 0.38, 0.008), np.arange(-0.22, 0.221, 0.010), indexing="ij")
        self.Z, self.L = Z.ravel(), L.ravel()
        self.doubt = np.eye(2) * self.BELIEVED ** 2
        self.reset()

    def reset(self) -> None:
        """New run: the views are forgotten, not the tilt."""
        self.views, self.done_at, self.used = [], None, 0

    def _look(self, img, mask, Z, L, tilt):
        """Reads a flattened view at the ground points (Z ahead, L to the left) with this tilt."""
        safe = np.maximum(Z, 1e-3)
        z = 1.0 / np.maximum(1.0 / safe - (tilt[0] - tilt[1] * L / safe) / CAM_HEIGHT_M, 0.5)
        at = ((L * z / safe + SIDE_M) / CELL_M).astype(np.float32)[None], ((z - NEAR_M) / CELL_M).astype(np.float32)[None]
        weight = cv2.remap(mask, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[0] * (Z > 0.05)
        return cv2.remap(img, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0], weight

    def _compare(self, a, b, p, steps):
        """Gauss-Newton on p = motion (forward, left, turn) from view a to view b, pitch, roll."""
        brake = np.diag((1 / 0.03, 1 / 0.03, 1 / 0.2, 1 / 0.05, 1 / 0.05)) ** 2            # short steps where the views say little
        def read(p):
            A, oa = self._look(*a, self.Z, self.L, p[3:])
            x, y, c, s = self.Z + CAM_FWD_M - p[0], self.L - p[1], math.cos(p[2]), math.sin(p[2])
            B, ob = self._look(*b, x * c + y * s - CAM_FWD_M, -x * s + y * c, p[3:])
            return A, B, np.minimum(oa, ob) * (np.minimum(oa, ob) > 0.9 * self.STALE)
        for k in range(steps + 1):
            A, B, ok = read(p)
            if np.count_nonzero(ok) < 300:
                return p, 0.0, None
            w = ok / (1.0 + (self.Z / 0.25) ** 2)
            sw = w.sum()
            A0, B0 = A - (w @ A) / sw, B - (w @ B) / sw
            saa, sab, sbb = (float((w @ (u * v)).sum()) for u, v in ((A0, A0), (A0, B0), (B0, B0)))
            score = sab / math.sqrt(max(saa * sbb, 1e-6))
            gain = float(np.clip(sab / max(saa, 1e-6), 0.5, 2.0))
            r = B0 - gain * A0
            size = np.sqrt((r * r).sum(1))
            wr = w * np.minimum(1.0, 1.5 * float(np.median(size[ok > 0])) / np.maximum(size, 1e-3))
            J = []
            for i, h in enumerate((0.002, 0.002, 0.008, 0.002, 0.002)):
                q = p.copy()
                q[i] += h
                A1, B1, o = read(q)
                d = ((B1 - B) - gain * (A1 - A)) / h * ((o > 0) & (ok > 0))[:, None]
                J.append((d - (wr @ d) / max(float(wr.sum()), 1e-6)).ravel())
            J = np.array(J)
            noise = max(float((wr * size * size).sum() / max(float(wr.sum()), 1e-6)), NOISE_FLOOR) * NOISE_GAIN
            H5 = (J * np.repeat(wr, 3) / noise) @ J.T + brake
            if k == steps:
                return p, score, np.linalg.inv(H5)[3:, 3:]
            g = (J * np.repeat(wr, 3) / noise) @ r.ravel()
            lim = np.array((0.015, 0.015, 0.1, 0.02, 0.02))
            p = p - np.clip(np.linalg.solve(H5, g), -lim, lim)

    def read_again(self) -> None:
        """The tables of the drawing changed: flatten the last views with the new ones."""
        self.views = [(self.ground.flatten(v[3]), 0.5 * self.ground.inner, v[2], v[3]) for v in self.views[-12:]]

    def add(self, top: np.ndarray, fresh: np.ndarray, raw: np.ndarray) -> bool:
        """New flattened view, with the position of the car already found -> True when the tilt was corrected."""
        g = self.ground
        x, y, th = pose = g.pose.copy()
        gap = lambda q: math.hypot(x - q[0], y - q[1])
        if self.views and gap(self.views[-1][2]) < 0.008 and abs(wrap(th - self.views[-1][2][2])) < 0.1:
            return False
        mask = g.inner * np.where(fresh, 1.0, self.STALE).astype(np.float32)
        self.views = [v for v in self.views if gap(v[2]) < 0.2][-20:] + [(top.copy(), mask, pose, raw.copy())]
        near = [v for v in self.views if self.NEAR < gap(v[2]) < self.FAR and abs(wrap(th - v[2][2])) < 0.6]
        if not near or self.done_at is not None and gap(self.done_at) < self.STEP_M:
            return False
        old = min(near, key=lambda v: abs(gap(v[2]) - self.WANTED))
        c, s = math.cos(old[2][2]), math.sin(old[2][2])
        dx, dy = x - old[2][0], y - old[2][1]
        p = np.array([dx * c + dy * s, -dx * s + dy * c, wrap(th - old[2][2]), *g.tilt])
        self.done_at = pose
        for blur, steps in ((4.0, 4), (1.6, 4)):
            views = []
            for img, m, *_ in (old, self.views[-1]):
                n = np.maximum(cv2.GaussianBlur(m, (0, 0), blur), 1e-3)[:, :, None]
                views.append((cv2.GaussianBlur(img * m[:, :, None], (0, 0), blur) / n, m))
            p, score, cov = self._compare(*views, p, steps)
            self.last = p, score
            if cov is None:
                return False
        off = p[3:] - g.tilt
        self.doubt = self.doubt + np.eye(2) * self.DRIFT ** 2
        if score < 0.9 or (np.sqrt(np.diag(cov)) > self.CLEAR).any() or np.abs(g.lean + p[3:] - g.measured).max() > self.REACH:
            return False
        cov = cov + np.diag(self.ERROR) ** 2
        if off @ np.linalg.solve(self.doubt + cov, off) > 16:
            return False
        K = self.doubt @ np.linalg.inv(self.doubt + cov)
        step = K @ off
        self.doubt = (np.eye(2) - K) @ self.doubt
        g.tilt = g.tilt + step
        self.used += 1
        # what was drawn with another tilt counts less, but it is still known
        g.weight = np.maximum(g.weight * math.exp(-float(np.abs(step).max()) / 0.006), np.minimum(g.weight, 0.4))
        return True


class RoadReader:
    """Which cells of the drawing can the car drive on? Road = colour of the ground under the car. A long line or
    a coloured area is a border; small marks alone on the road (dashes, arrows, chequered line) are not."""

    LIGHT, DARK, COLOR = 26.0, 40.0, 13.0           # difference with the road (OpenCV Lab levels)
    BRIGHT = 62.0                                   # same, for a wide area: wider than a line, it can be a reflection
    LIGHT_ROAD = 140.0                              # a road lighter than this has no white lines, only reflections
    INK, INK_LEVEL = 0.68, 20.0                     # black line: this much darker than all around, and than the road
    PALE, SHARP = 0.88, 0.08                        # blurred line: this pale at most, with that share of real black
    PALE_LIGHT, SHARP_LIGHT = 0.70, 0.5             # same on a light road, where the joints of the sheets show too
    DARK_ROAD = 85.0                                # a road darker than this has no black lines
    INK_M = 0.105                                   # longest black dash painted on the road
    CHEQUER = 9.0                                   # contrast of the corners of a chequered line
    MARK_M = 0.046                                  # longest mark painted on the road

    def __init__(self):
        self.road = None                            # Lab colour of the road

    def learn(self, ground: GroundMap) -> None:
        """Colour of the ground just ahead of the car at first, then of the ground it has driven on."""
        x, y, th = ground.pose
        c, s = math.cos(th), math.sin(th)
        f, l = np.meshgrid(np.arange(0.07, 0.17, 0.006) if self.road is None else np.arange(-0.03, 0.031, 0.006), np.arange(-0.02, 0.021, 0.005))
        i = np.round((y + f * s + l * c - ground.origin[1]) / CELL_M).astype(int).ravel()
        j = np.round((x + f * c - l * s - ground.origin[0]) / CELL_M).astype(int).ravel()
        ok = ground.weight[i, j] > 0.1
        if ok.sum() < 40:
            return
        lab = self.lab(ground.color[i[ok], j[ok]][None])[0]
        if self.road is None:
            self.road = np.median(lab, axis=0)
        else:
            near = np.abs(lab - self.road).max(axis=1) < 20
            if near.sum() > 30:
                self.road += 0.03 * (np.median(lab[near], axis=0) - self.road)

    @staticmethod
    def lab(bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(np.clip(bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)

    def chequered(self, level: np.ndarray, known: np.ndarray) -> np.ndarray:
        """Start or finish line: many corners where light and dark squares meet, along both directions."""
        m = cv2.GaussianBlur(level, (0, 0), 1.0)
        xx, yy, xy = (cv2.Sobel(m, cv2.CV_32F, *o, ksize=3, scale=k) for o, k in (((2, 0), 0.25), ((0, 2), 0.25), ((1, 1), 0.25)))
        corner = np.sqrt(np.maximum(xy * xy - xx * yy, 0.0))
        strong = (corner > self.CHEQUER) & (corner >= cv2.dilate(corner, np.ones((3, 3), np.uint8)))
        count, area = (cv2.boxFilter(v.astype(np.float32), -1, (9, 9), normalize=False) for v in (strong & known, known))
        many = ((count >= 3) & (count > 0.055 * area)).astype(np.uint8)                          # 5 corners in 3.6 cm
        return cv2.morphologyEx(cv2.dilate(many, np.ones((7, 7), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0

    def ink(self, level: np.ndarray, known: np.ndarray) -> np.ndarray:
        """How dark each cell is next to its surroundings, for the black lines: whatever the colour of the road."""
        square = np.ones((11, 11), np.uint8)
        around = cv2.dilate(np.where(known, level, 0), square)                              # unknown cells do not count
        around = cv2.erode(np.where(around > 0, around, 255), square)
        return np.where(known & (level < self.road[0] - 0.4 * self.INK_LEVEL), level / np.maximum(around, 1), 1.0)

    def solid(self, dark: np.ndarray) -> np.ndarray:
        """Black lines without the dashes. A pale part (blur) counts when it goes on in the direction of a black part,
        so the joint between two sheets of paper, pale and across the road, does not."""
        if self.road[0] < self.DARK_ROAD:
            return np.zeros(dark.shape, np.uint8)
        most, least = (self.PALE_LIGHT, self.SHARP_LIGHT) if self.road[0] > self.LIGHT_ROAD else (self.PALE, self.SHARP)
        thick = np.ones((3, 3), np.uint8)                                      # or a line at an angle is a staircase
        black = cv2.dilate((dark < self.INK).astype(np.uint8), thick) > 0
        pale = cv2.dilate((dark < most).astype(np.uint8), thick)
        line = np.zeros_like(pale)
        for bar in BARS:
            part = cv2.morphologyEx(pale, cv2.MORPH_OPEN, bar)
            n, label, stats, _ = cv2.connectedComponentsWithStats(part, connectivity=8)
            share = np.bincount(label[black], minlength=n) / np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
            share[0] = 0
            line |= (share > least)[label].astype(np.uint8)
        _, label, stats, _ = cv2.connectedComponentsWithStats(line, connectivity=8)
        keep = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) * CELL_M > self.INK_M
        keep[0] = False
        line = cv2.erode(cv2.copyMakeBorder(keep[label].astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_REPLICATE), np.ones((2, 2), np.uint8))
        return cv2.morphologyEx(line[1:-1, 1:-1], cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    def read(self, ground: GroundMap) -> tuple[np.ndarray, np.ndarray]:
        """-> (border cells, known cells), booleans of the size of the drawing."""
        known = ground.weight > 0.04
        lab = self.lab(ground.color)
        d = lab - self.road
        level = np.where(known, lab[:, :, 0], self.road[0]).astype(np.float32)
        depth = self.ink(level, known)
        ink = (depth < self.INK) & (self.road[0] >= self.DARK_ROAD)
        # the lens changes the colours near its edge, and more so on a road of a strong colour
        limit = max(self.COLOR, 0.65 * math.hypot(self.road[1] - 128, self.road[2] - 128))
        colored = known & ~ink & (np.hypot(d[:, :, 1], d[:, :, 2]) > limit)
        lines = cv2.morphologyEx(level, cv2.MORPH_TOPHAT, np.ones((11, 11), np.uint8))       # what is lighter than all around
        light = known & ~colored & (self.road[0] < self.LIGHT_ROAD) & ((lines > self.LIGHT) & (d[:, :, 0] > 0.6 * self.LIGHT) | (d[:, :, 0] > self.BRIGHT))
        dark = known & ~colored & ~ink & (d[:, :, 0] < -self.DARK)
        flag = self.chequered(level, known)
        light &= ~flag
        dark &= ~flag
        border = cv2.morphologyEx(colored.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        near_color = cv2.dilate(border, np.ones((3, 3), np.uint8)) > 0
        for marks in (light, dark):
            n, label, stats, _ = cv2.connectedComponentsWithStats(marks.astype(np.uint8), connectivity=4)
            size = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) * CELL_M
            touch = np.bincount(label[near_color], minlength=n) > 0
            keep = (size > self.MARK_M) | (touch & (stats[:, cv2.CC_STAT_AREA] >= 3))
            keep[0] = False
            border |= keep[label].astype(np.uint8)
        # a line seen in one view counts, even if the drawing is blurred there, until three views do not see it any more
        if ground.now is not None and ground.lines_at != ground.images:
            box, view, seen = ground.now
            line = self.solid(np.where(flag[box], 1.0, self.ink(self.lab(view)[:, :, 0], seen)))
            ground.lines[box] = np.maximum(ground.lines[box] * np.where(seen, 0.75, 1.0), line)
            ground.lines_at = ground.images
        border |= (ground.lines > 0.45).astype(np.uint8)
        return cv2.morphologyEx(border, cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8)) > 0, known
