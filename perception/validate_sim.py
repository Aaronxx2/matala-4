"""
Plays a command sequence in the simulator, runs perception.py on the frames,
and compares the estimates with the ground truth.

    python validate_sim.py --world lab --out sim_lab.mp4
"""
import argparse
import csv
from datetime import datetime
import math

import cv2
import numpy as np

from perception import (CameraUndistorter, FloorDetector, MotionEstimator, ObstacleFusion, StateFilter,
                        draw_overlay, centre_free_m, H, MAX_STEER_DEG, WHEELBASE_M, open_writer, timestamped_path)
from simulator import CarSim, add_camera_args, camera_kwargs


def pursuit_byte(sim, lookahead=0.35):
    """Reference driver (cheats: uses the true pose) that follows the track centreline."""
    tr = sim.track
    i = int(np.argmin(np.hypot(tr[:, 0] - sim.x, tr[:, 1] - sim.y)))
    j = i
    while np.hypot(*(tr[j % len(tr)] - tr[i])) < lookahead:
        j += 1
    tx, ty = tr[j % len(tr)]
    alpha = math.atan2(ty - sim.y, tx - sim.x) - sim.theta
    delta = math.degrees(math.atan(2 * WHEELBASE_M * math.sin(alpha) / lookahead))
    return int(round(np.clip(128 - delta / MAX_STEER_DEG * 64, 0x40, 0xC0)))

# (duration s, steering byte, throttle byte) — throttle deltas exceed THR_DEADZONE=15
SCRIPT = [(1.0, 128, 128), (3.0, 128, 152), (4.0, 112, 152), (4.0, 144, 152), (2.0, 128, 152),
          (1.5, 128, 128), (2.0, 128, 104), (3.0, 100, 152), (3.0, 150, 156), (1.0, 128, 128)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="lab")
    ap.add_argument("--seconds", type=float, default=None, help="optional max simulation duration (s)")
    ap.add_argument("--out")
    ap.add_argument("--csv")
    ap.add_argument("--calib", help="JSON camera calibration file for undistortion")
    ap.add_argument("--est-fisheye", type=float, default=None, help="override fisheye assumed by perception (non-oracle test)")
    ap.add_argument("--no-undistort", action="store_true", help="disable fisheye undistortion")
    ap.add_argument("--no-timestamp", action="store_true", help="keep exact output filenames without date/time suffix")
    add_camera_args(ap)
    args = ap.parse_args()
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_path = (args.out if args.no_timestamp else timestamped_path(args.out, stamp)) if args.out else None
    csv_path = (args.csv if args.no_timestamp else timestamped_path(args.csv, stamp)) if args.csv else None
    with CarSim(args.world, **camera_kwargs(args)) as sim:
        fps = 1 / sim.dt
        est_fisheye = 0.0 if args.no_undistort else (
            args.est_fisheye if args.est_fisheye is not None else sim.fisheye
        )
        undistort = CameraUndistorter(est_fisheye, args.calib if not args.no_undistort else None)
        floor, motion, filt, fuse = FloorDetector(), MotionEstimator(), StateFilter(fps), ObstacleFusion()
        writer = open_writer(out_path, fps) if out_path else None
        rows = []
        if sim.track is None:
            script = SCRIPT
        else:
            drive_s = max(1.0, args.seconds - 2.0) if args.seconds is not None else 30.0
            script = [(1.0, None, 128), (drive_s, None, 152), (1.0, None, 128)]
        max_frames = int(round(args.seconds * fps)) if args.seconds is not None else None
        off = []
        try:
            for dur, sb, tb in script:
                for _ in range(int(dur * fps)):
                    if max_frames is not None and len(rows) >= max_frames:
                        break
                    frame = undistort(sim.step(sb if sb is not None else pursuit_byte(sim), tb))
                    off.append(sim.truth.get("track_offset_m", 0.0))
                    mask, boundary = floor(frame)
                    a, w, _, tracks = motion(frame, mask)
                    mask, boundary = fuse(mask, boundary, motion.obstacles)
                    s = filt.update(a, w)
                    t = sim.truth
                    rows.append([len(rows) / fps, t["speed"], s.speed, t["yaw_rate"], s.yaw_rate,
                                 t["steer_deg"], s.steer_deg, float((mask > 0).mean()),
                                 centre_free_m(boundary), int(t["collided"])])
                    if writer:
                        vis = draw_overlay(frame, mask, boundary, s, tracks, a is not None, fuse.points)
                        cv2.putText(vis, f"TRUE v={t['speed']:+.2f} yaw={math.degrees(t['yaw_rate']):+.0f} steer={t['steer_deg']:+.1f}",
                                    (10, H - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        writer.write(vis)
                if max_frames is not None and len(rows) >= max_frames:
                    break
        finally:
            if writer:
                writer.release()
        has_track = sim.track is not None
    if out_path:
        print(f"video saved: {out_path}")
    r = np.array(rows)
    if csv_path:
        with open(csv_path, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["t", "v_true", "v_est", "yaw_true", "yaw_est", "steer_true", "steer_est",
                         "floor_frac", "free_m", "collision"])
            wr.writerows(rows)
        print(f"csv saved:   {csv_path}")
    mv = np.abs(r[:, 1]) > 0.08
    print(f"world={args.world}  frames={len(r)}  collisions={int(r[:, 9].sum())}")
    for name, i, m, unit in (("speed", 1, slice(None), "m/s"), ("yaw rate", 3, slice(None), "rad/s"),
                             ("steering (while moving)", 5, mv, "deg")):
        t, e = r[m, i], r[m, i + 1]
        if len(t) < 2 or np.std(t) < 1e-6:
            rmse = float(np.sqrt(np.mean((t - e) ** 2))) if len(t) else float("nan")
            print(f"  {name:24s} RMSE {rmse:.3f} {unit:5s}  (insufficient variance, n={len(t)})")
            continue
        print(f"  {name:24s} RMSE {np.sqrt(np.mean((t - e) ** 2)):.3f} {unit:5s}  "
              f"correlation {np.corrcoef(t, e)[0, 1]:+.3f}  slope {np.polyfit(t, e, 1)[0]:+.2f}")
    print("  floor detected (median)  %.0f %% of the image" % (100 * np.median(r[:, 7])))
    if has_track:
        print("  max offset from track centreline  %.3f m" % max(off))
    t0 = 0.0
    for dur, sb, tb in script:
        i0 = int((t0 + dur / 2) * fps)
        i1 = min(len(r), int((t0 + dur) * fps))
        if i0 >= len(r) or i1 <= i0:
            break
        k = slice(i0, i1)
        print(f"  {t0:4.1f}-{t0 + dur:4.1f}s steer={sb} thr={tb} | v {r[k, 1].mean():+.2f}/{r[k, 2].mean():+.2f}"
              f" | yaw {r[k, 3].mean():+.2f}/{r[k, 4].mean():+.2f} | steer {r[k, 5].mean():+5.1f}/{r[k, 6].mean():+5.1f}")
        t0 += dur


if __name__ == "__main__":
    main()
