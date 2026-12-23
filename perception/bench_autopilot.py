"""Multi-seed closed-loop benchmark of the classic autopilot (one run proves nothing).

Every (world, seed) pair runs in its own process; the seed changes the floor, glare,
steering trim, battery gain, latency jitter and UDP drops. `world+N` puts N poles on
the track, `lab-camo` uses floor-coloured poles.

    python bench_autopilot.py                                  # default suite
    python bench_autopilot.py --worlds track suzuka+4 --seeds 8 --seconds 30
    python bench_autopilot.py --code-dir ../old_version        # same suite with another copy of the code
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

DEFAULT_WORLDS = ["track", "suzuka", "monaco", "lab", "lab-camo", "desk", "track+4", "suzuka+4", "monaco+4"]


def run_one(code_dir: str, spec: str, seed: int, seconds: float) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, code_dir)
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    import simulator
    from autopilot import Autopilot
    from perception import CameraUndistorter, FloorDetector, MotionEstimator, ObstacleFusion, StateFilter

    name, _, n_poles = spec.partition("+")
    camo = name.endswith("-camo")
    world = name.removesuffix("-camo")
    orig = simulator.FpsPhysicsWorld
    if n_poles:
        def with_poles(**kw):
            line, hw = np.asarray(kw["track_rc"]), kw["track_w_rc"] / 2
            rng, n = np.random.default_rng(seed + 17), int(n_poles)
            for k in range(n):                       # one pole per share of the lap, > 1.5 m from the start
                i = int(75 + (k + rng.uniform(0.15, 0.85)) / n * (len(line) - 100))
                t = line[(i + 3) % len(line)] - line[i]
                t /= np.linalg.norm(t)
                lat = rng.uniform(-1, 1) * (hw - simulator.POLE_R - 0.04)
                kw["poles_rc"].append(line[i] + lat * np.array([-t[1], t[0]]))
            return orig(**kw)
        simulator.FpsPhysicsWorld = with_poles
    try:
        with simulator.CarSim(world, seed=seed, camo=camo) as sim:
            fps = 1.0 / sim.dt
            undistort = CameraUndistorter(sim.fisheye)
            floor, motion, filt, fuse = FloorDetector(), MotionEstimator(), StateFilter(fps), ObstacleFusion()
            pilot = Autopilot(fps, latency_ms=sim.latency_ms)
            steer, thr = 128, 128
            n = int(seconds * fps)
            coll = events = off = rev = 0
            was_coll = False
            dist = 0.0
            v_err, dsteer = [], []
            for _ in range(n):
                frame = undistort(sim.step(steer, thr))
                mask, boundary = floor(frame)
                a, w, _, _ = motion(frame, mask)
                mask, boundary = fuse(mask, boundary, motion.obstacles)
                state = filt.update(a, w)
                prev = steer
                steer, thr = pilot.decide(mask, boundary, state, floor.seen, dropped=motion.dropped)
                t = sim.truth
                dist += t["speed"] * sim.dt
                hit = bool(t["collided"])
                coll += hit
                events += hit and not was_coll
                was_coll = hit
                off += not t.get("on_track", True)
                rev += thr < 128
                dsteer.append(abs(steer - prev))
                v_err.append(state.speed - t["speed"])
            if sim.track is not None:                # speed made good along the lap (cutting or circling does not count)
                seg = np.diff(np.vstack([sim.track, sim.track[:1]]), axis=0)
                dist = t["laps"] * float(np.hypot(*seg.T).sum())
    finally:
        simulator.FpsPhysicsWorld = orig
    return dict(world=spec, seed=seed, speed=dist / seconds, coll=coll, events=events, off=100 * off / n,
                rev=100 * rev / n, jerk=float(np.mean(dsteer)), v_rmse=float(np.sqrt(np.mean(np.square(v_err)))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", nargs="+", default=DEFAULT_WORLDS)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument("--code-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--json", help="save the raw results")
    args = ap.parse_args()

    t0 = time.time()
    jobs = [(w, s) for w in args.worlds for s in range(args.first_seed, args.first_seed + args.seeds)]
    res = []
    with ProcessPoolExecutor(args.jobs, max_tasks_per_child=1) as ex:
        futs = {ex.submit(run_one, args.code_dir, w, s, args.seconds): (w, s) for w, s in jobs}
        for f in as_completed(futs):
            res.append(f.result())
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1), encoding="utf-8")

    print(f"{'world':10s} {'m/s':>5s} {'worst':>6s} {'runs hit':>9s} {'hits':>5s} {'hit fr.':>7s} "
          f"{'off %':>6s} {'runs off':>9s} {'rev %':>6s} {'d-steer':>7s} {'v rmse':>7s}")
    for w in [*args.worlds, "ALL"]:
        r = [x for x in res if w in (x["world"], "ALL")]
        m = lambda k: sum(x[k] for x in r) / len(r)
        print(f"{w:10s} {m('speed'):5.2f} {min(x['speed'] for x in r):6.2f} "
              f"{sum(x['events'] > 0 for x in r):5d}/{len(r):<3d} {sum(x['events'] for x in r):5d} "
              f"{sum(x['coll'] for x in r):7d} {m('off'):6.2f} {sum(x['off'] > 0 for x in r):5d}/{len(r):<3d} "
              f"{m('rev'):6.1f} {m('jerk'):7.1f} {m('v_rmse'):7.3f}")
    print(f"{len(jobs)} runs of {args.seconds:.0f} s in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
