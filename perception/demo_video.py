"""Demo video: what the car sees and what the program detects, next to the race filmed from outside with a phone.

    python demo_video.py --no-phone                        # last race, without phone video
    python demo_video.py                                   # asks for the phone video, takes the last race
    python demo_video.py phone.mp4 --start 3.2             # the car starts 3.2 s after the beginning of the phone video
    python demo_video.py phone.mp4 --race 2026-12-27_19-33-06
    python demo_video.py phone.mp4 --blur                  # to publish it: everything above the ground is blurred (people)

The two videos are put together on the first image where the car moves: found by the program in the video of the car,
shown by you in the phone video. The result is outputs/demo_<race>.mp4, without sound.

On the images of the car: yellow = path followed, green = dashes of our road, blue = borders. The yellow line on the video
and the wheel and speed values are the ones of the race; the dashes and borders are read again in the recorded images by
the same program (dash_pilot.py, races driven with --dashes).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from dash_pilot import CAM_FWD_M, CELL_M, NEAR_M, SIDE_M, STOP, DashPilot
from perception import CAM_HEIGHT_M, CX, CY, F_PX, H, W, open_writer

OUTPUTS = Path(__file__).resolve().parent / "outputs"
FPS = 25.0
PANEL = 280                  # height of the panel under the images of the car
GREEN, BLUE, YELLOW, WHITE, GREY = (60, 220, 60), (255, 150, 40), (0, 255, 255), (255, 255, 255), (150, 150, 150)
BEFORE_S = 1.5               # shown before the start
SEARCH_S = 40.0              # the start is looked for in the beginning of the phone video
MOVED = 3.5                  # mean change of the image (grey levels) that means the car has started
SKY = int(CY) - 8            # the ground is under this line of the image of the car; people's faces are far above it


class Video:
    """Images of a video read in order, asked for by time in seconds."""

    def __init__(self, path: Path, times: list[float] | None = None):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot read {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.times, self.count = times, 0
        self.image = self.next = None
        self.next_t = 0.0
        self._read()
        self.image = self.next

    def _read(self) -> None:
        ok, image = self.cap.read()
        if ok and self.times is not None:                        # our own videos: the times are in the CSV file
            ok = self.count < len(self.times)
            t = self.times[self.count] if ok else 0.0
        else:                                                    # phones do not film at a regular pace
            t = max(self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, self.next_t) if self.count else 0.0
            if self.count and t <= self.next_t:
                t = self.count / self.fps
        self.next, self.next_t = (image, t) if ok else (None, self.next_t)
        self.count += 1

    def at(self, t: float) -> np.ndarray:
        """Last image taken before time t. The times asked for must go up."""
        while self.next is not None and self.next_t <= t:
            self.image = self.next
            self._read()
        return self.image

    @property
    def over(self) -> bool:
        return self.next is None


def race_files(stamp: str | None, folder: Path = OUTPUTS) -> tuple[str, Path, Path, list[float], list[tuple[float, float]]]:
    """Race of that date, or the last one -> date, raw video, video with the yellow line, time and (wheel, speed) of each image."""
    found = sorted(folder.glob(f"app_commands_{stamp or '*'}.csv"))
    if not found:
        raise SystemExit("No race found in outputs/. Do a race with web_app.py first.")
    stamp = found[-1].stem.removeprefix("app_commands_")
    with open(found[-1], newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    times = [float(row["time"]) for row in rows]
    if len(times) < 2:
        raise SystemExit(f"The race {stamp} is empty.")
    return stamp, folder / f"app_raw_{stamp}.mp4", folder / f"app_overlay_{stamp}.mp4", times, \
        [(float(row["wheel"]), float(row["speed"])) for row in rows]


def car_start(raw: Path, times: list[float]) -> float:
    """Time of the first image where the car moves, in the video of the car."""
    video, first = cv2.VideoCapture(str(raw)), None
    for t in times:
        ok, image = video.read()
        if not ok:
            break
        small = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(image, (160, 90)), cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(float)
        first = small if first is None else first
        if np.abs(small - first).mean() > MOVED:
            return t
    return times[0]


def ask_file() -> Path:
    import tkinter
    from tkinter import filedialog
    root = tkinter.Tk()
    root.withdraw()
    name = filedialog.askopenfilename(title="Video filmed with the phone", initialdir=Path.home() / "Downloads",
                                      filetypes=[("Videos", "*.mp4 *.mov *.m4v *.avi *.mkv"), ("All files", "*.*")])
    root.destroy()
    if not name:
        raise SystemExit("No video chosen.")
    return Path(name)


def ask_start(phone: Path) -> float:
    """Shows the beginning of the phone video: the user stops on the first image where the car moves."""
    print("Reading the phone video...")
    video, images, times = Video(phone), [], []
    while not video.over and video.next_t < SEARCH_S:
        t = video.next_t
        image = video.at(t)
        k = 640 / max(image.shape[:2])
        images.append(cv2.imencode(".jpg", cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))[1])
        times.append(t)
    name, bar = "When does the car start?", "image"
    cv2.namedWindow(name)
    cv2.createTrackbar(bar, name, 0, max(len(images) - 1, 1), lambda _: None)
    print("Slide to the first image where the car moves (keys A and D: one image back, one image on), then press Enter.")
    while True:
        i = min(cv2.getTrackbarPos(bar, name), len(images) - 1)
        image = cv2.imdecode(images[i], cv2.IMREAD_COLOR)
        cv2.putText(image, f"{times[i]:.2f} s   A / D, then Enter", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(name, image)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("a"), ord("d")):
            cv2.setTrackbarPos(bar, name, int(np.clip(i + (1 if key == ord("d") else -1), 0, len(images) - 1)))
        elif key == 13:
            cv2.destroyAllWindows()
            return times[i]
        elif key == 27 or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
            raise SystemExit("Stopped.")


def blur_above_ground(image: np.ndarray) -> np.ndarray:
    """Hides the room and the people: 24 x 7 colours are left above the ground. The wheel and speed box stays."""
    out = image.copy()
    few = cv2.resize(image[:SKY], (24, 7), interpolation=cv2.INTER_AREA)
    out[:SKY] = cv2.resize(few, (W, SKY), interpolation=cv2.INTER_CUBIC)
    out[12:97, W - 240:W - 11] = image[12:97, W - 240:W - 11]
    return out


def put(page: np.ndarray, text: str, x: int, y: int, size: float = 0.6, color=WHITE, thick: int = 1) -> None:
    cv2.putText(page, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)


class CarView:
    """Image of the car with what the program detects, and under it the view from above, the wheel and the speed."""

    def __init__(self, raw: Path, overlay: Path, times: list[float], commands: list[tuple[float, float]],
                 blur: bool = False):
        self.blur = blur
        self.raw, self.overlay = Video(raw, times), Video(overlay, times)
        self.times, self.commands = times, commands
        self.pilot, self.i, self.page = DashPilot(), -1, None

    def at(self, t: float) -> np.ndarray:
        """Page at time t of the race. The times asked for must go up."""
        while self.i < 0 or (self.i + 1 < len(self.times) and self.times[self.i + 1] <= t):
            self.i += 1
            now = self.times[self.i]
            image = self.raw.at(now)
            self.pilot.see(image, now - self.times[self.i - 1] if self.i else None)
            if self.i == 0:
                self.pilot.engage()
                self.pilot.see(image)
            wheel, speed = self.commands[self.i]                 # the memory of the program follows the real commands
            right = (wheel - 50) / 50
            angle = right * (-self.pilot.degrees.min() if right < 0 else self.pilot.degrees.max())
            self.pilot.sent.append((self.pilot.clock, float(angle), STOP + 22 if speed > 0 else STOP))
            self.pilot.told = True
            self.page = None
        if self.page is None:
            self.page = self._draw(self.overlay.at(self.times[self.i]))
        return self.page

    def _on_image(self, ahead: np.ndarray, left: np.ndarray) -> np.ndarray:
        """Points of the ground, from the centre of the car -> points of the image."""
        ahead = np.maximum(ahead - CAM_FWD_M, 0.02)
        pitch, roll = self.pilot.ground.lean
        u, v = CX - F_PX * left / ahead, CY + F_PX * (CAM_HEIGHT_M / ahead - (pitch - roll * left / ahead))
        return np.rint(np.clip(np.stack([u, v], 1), -4000, 4000)).astype(np.int32)

    def _draw(self, image: np.ndarray) -> np.ndarray:
        page = np.full((H + PANEL, W, 3), 24, np.uint8)
        if self.blur:
            image = blur_above_ground(image)
        view = image.copy()
        lines = cv2.erode(self.pilot.solid, np.ones((3, 3), np.uint8))
        big = cv2.GaussianBlur(cv2.resize(lines * 255, None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR), (5, 5), 0)
        shapes, _ = cv2.findContours((big > 100).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        cells = [(p[:, 0].astype(float) - 1.5) / 4 for p in shapes if len(p) > 8]
        if cells:
            cv2.fillPoly(view, [self._on_image(NEAR_M + CAM_FWD_M + p[:, 1] * CELL_M, p[:, 0] * CELL_M - SIDE_M) for p in cells],
                         BLUE, cv2.LINE_AA)
        view = cv2.addWeighted(view, 0.7, image, 0.3, 0)
        for a, b in self.pilot.dashes:
            a, b = self._on_image(*np.stack([a, b]).T)
            cv2.line(view, tuple(map(int, a)), tuple(map(int, b)), GREEN, 7, cv2.LINE_AA)
        view[:100, W - 245:] = image[:100, W - 245:]               # the wheel and the speed stay readable
        page[:H] = view
        self._above(page)
        self._gauges(page)
        return page

    def _above(self, page: np.ndarray) -> None:
        """The ground seen from above: what the program works on."""
        ground = np.clip(self.pilot.ground.flatten(self.pilot.raw), 0, 255).astype(np.uint8)
        far = int((0.34 - NEAR_M - CAM_FWD_M) / CELL_M)
        k = (PANEL - 20) / far
        size = (int(ground.shape[1] * k), int(far * k))
        im = cv2.resize(ground[:far], size, interpolation=cv2.INTER_LINEAR)
        solid = cv2.resize(self.pilot.solid[:far], size, interpolation=cv2.INTER_NEAREST) > 0
        im[solid] = (0.4 * im[solid] + 0.6 * np.array(BLUE)).astype(np.uint8)

        def spot(p):
            return int(((p[1] + SIDE_M) / CELL_M + 0.5) * k), int(((p[0] - NEAR_M - CAM_FWD_M) / CELL_M + 0.5) * k)

        for a, b in self.pilot.dashes:
            cv2.line(im, spot(a), spot(b), GREEN, 5, cv2.LINE_AA)
        path = self.pilot.path[self.pilot.path[:, 0] > NEAR_M + CAM_FWD_M]
        for p in path:
            cv2.circle(im, spot(p), 2, YELLOW, -1)
        im = cv2.flip(im, -1)                                      # ahead = up, left = left
        page[H + 10:H + 10 + im.shape[0], 10:10 + im.shape[1]] = im
        put(page, "Seen from above", 20, H + 34, 0.6)
        self.right_of = 10 + im.shape[1]

    def _gauges(self, page: np.ndarray) -> None:
        wheel, speed = self.commands[self.i]
        x0, x1, y = self.right_of + 40, W - 40, H + 96
        middle, at = (x0 + x1) // 2, int(x0 + (x1 - x0) * wheel / 100)
        side = "straight" if abs(wheel - 50) < 2 else "right" if wheel > 50 else "left"
        put(page, f"Wheel {wheel:.0f} %   {side}", x0, y - 32, 0.8, WHITE, 2)
        cv2.rectangle(page, (x0, y - 12), (x1, y + 12), (60, 60, 60), -1)
        cv2.rectangle(page, (min(middle, at), y - 12), (max(middle, at), y + 12), YELLOW, -1)
        cv2.line(page, (middle, y - 18), (middle, y + 18), WHITE, 2)
        for text, x in (("0 left", x0), ("50", middle - 11), ("100 right", x1 - 78)):
            put(page, text, x, y + 36, 0.5, GREY)
        put(page, f"Speed {speed:.0f} %", x0, y + 78, 0.8, WHITE, 2)
        put(page, f"Dashes {len(self.pilot.dashes)}", middle + 10, y + 78, 0.8, WHITE, 2)
        for text, color, x in (("path followed", YELLOW, x0), ("dashes", GREEN, x0 + 140), ("borders", BLUE, x0 + 225)):
            cv2.rectangle(page, (x, y + 118), (x + 16, y + 134), color, -1)
            put(page, text, x + 24, y + 132, 0.5)


def make(phone: Path | None, start: float, stamp: str | None = None, folder: Path = OUTPUTS, blur: bool = False) -> Path:
    """Writes the demo video -> its path. `start`: when the car starts in the phone video."""
    stamp, raw, overlay, times, commands = race_files(stamp, folder)
    begin = car_start(raw, times)
    inside, outside = CarView(raw, overlay, times, commands, blur), Video(phone) if phone else None
    width = 0
    if outside:                                                  # as big as possible on the left of the page
        h, w = outside.image.shape[:2]
        k = min(W / w, (H + PANEL) / h)
        width, height = int(w * k) // 2 * 2, int(h * k) // 2 * 2
        top = (H + PANEL - height) // 2
    path = folder / f"demo_{stamp}{'_blurred' if blur else ''}.mp4"
    writer = open_writer(str(path), FPS, (width + W, H + PANEL))
    t = -min(BEFORE_S, start) if outside else -min(BEFORE_S, begin)
    end = times[-1] - begin + 0.5
    while t < end and not (outside and outside.over and t > 0):
        page = np.zeros((H + PANEL, width + W, 3), np.uint8)
        page[:, width:] = inside.at(begin + t)
        if outside:
            page[top:top + height, :width] = cv2.resize(outside.at(start + t), (width, height), interpolation=cv2.INTER_AREA)
        put(page, f"{max(t, 0.0):4.1f} s", width + 14, 36, 0.9, WHITE, 2)
        writer.write(page)
        t += 1 / FPS
    writer.release()
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Race filmed with a phone, next to what the car sees")
    ap.add_argument("phone", nargs="?", help="video filmed with the phone (default: choose it in a window)")
    ap.add_argument("--no-phone", action="store_true", help="only what the car sees")
    ap.add_argument("--race", help="date of the race, as in the file names of outputs/ (default: the last one)")
    ap.add_argument("--start", type=float, help="when the car starts in the phone video, in seconds (default: show it in a window)")
    ap.add_argument("--blur", action="store_true", help="blur everything above the ground in the video of the car, to publish it")
    args = ap.parse_args()
    print("Race:", race_files(args.race)[0])
    phone = None if args.no_phone else Path(args.phone) if args.phone else ask_file()
    start = args.start if args.start is not None else ask_start(phone) if phone else 0.0
    print("Making the video...")
    print("Done:", make(phone, start, args.race, blur=args.blur))


if __name__ == "__main__":
    main()
