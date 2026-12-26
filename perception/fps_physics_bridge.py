"""Bridge between the RC car simulator and the `fps-physics` Rust engine (`agent.exe`).

Uses Froude scaling (length * S, time * sqrt(S), velocity * sqrt(S), acceleration 1:1)
so 1G gravity, tire grip, suspension load transfer and collisions stay physically
consistent between the 1:67.5 RC car (7.0 x 3.0 cm, 4.0 cm wheelbase) and the full-scale vehicle model in `fps-physics`.
"""
from __future__ import annotations

import atexit
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from perception import MAX_STEER_DEG, WHEELBASE_M

DEFAULT_ENGINE_DIR = Path(__file__).resolve().parent / "fps-physics"     # engine shipped with the project

ENGINE_DT = 1.0 / 120.0
LENGTH_SCALE = 2.70 / WHEELBASE_M     # 0.040 m measured RC wheelbase -> 2.70 m full-scale wheelbase (1:67.5)
TIME_SCALE = math.sqrt(LENGTH_SCALE)  # Froude similarity: preserves 1G accelerations & friction
MAX_ROAD_WAYPOINTS = 120          # fps-physics MapElement::Road limit is 128

# Nominal RC ESC & actuator constants (measured on real car: 0.01985 m/s per unit above 15.8 deadzone)
RC_SPEED_PER_UNIT = 0.020         # m/s per effective throttle unit above deadzone
RC_TAU_SPEED = 0.25               # s, first-order motor/ESC lag in RC time
PHYS_MAX_STEER_DEG = 27.5         # physical steering stop (>= measured right lock 27.3 deg)


def resolve_engine_dir(engine_dir: str | Path | None = None) -> Path:
    if engine_dir is not None:
        return Path(engine_dir)
    env = os.environ.get("FPS_PHYSICS_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent
    for local in (here / "fps-physics", here.parent / "fps-physics"):
        for exe in ("agent.exe", "agent"):                       # Windows, ou Linux (ex. Google Colab)
            if (local / "bin" / exe).is_file() or (local / "target" / "release" / exe).is_file():
                return local
    return DEFAULT_ENGINE_DIR


def resolve_binary(name: str, engine_dir: str | Path | None = None) -> Path:
    root = resolve_engine_dir(engine_dir)
    names = (name, name[:-4]) if name.endswith(".exe") else (name,)       # sous Linux : sans .exe
    for n in names:
        for rel in (Path("bin") / n, Path("target") / "release" / n):
            cand = root / rel
            if cand.is_file():
                return cand
    raise FileNotFoundError(
        f"Cannot find {name} under {root} (checked bin/ and target/release/). "
        f"On Linux / macOS, build it first: cd perception/fps-physics && cargo build --release --bin agent"
    )


def rc_to_engine_xz(x_rc: float, y_rc: float, w_rc: float, h_rc: float) -> tuple[float, float]:
    """RC 2D world (+x East, +y North) -> engine XZ (+X East, +Z North, centered at 0)."""
    return (x_rc - 0.5 * w_rc) * LENGTH_SCALE, (y_rc - 0.5 * h_rc) * LENGTH_SCALE


def engine_to_rc_xy(x_eng: float, z_eng: float, w_rc: float, h_rc: float) -> tuple[float, float]:
    return 0.5 * w_rc + x_eng / LENGTH_SCALE, 0.5 * h_rc + z_eng / LENGTH_SCALE


def rc_theta_to_engine_yaw_deg(theta_rc: float) -> float:
    """RC theta (CCW from +x East) -> engine yaw_deg (CW from +Z North)."""
    return math.degrees(0.5 * math.pi - theta_rc)


def engine_quat_to_rc_theta(rot: list[float]) -> float:
    qx, qy, qz, qw = rot
    fwd_x = 2.0 * (qx * qz + qw * qy)
    fwd_z = 1.0 - 2.0 * (qx * qx + qy * qy)
    return math.atan2(fwd_z, fwd_x)


def downsample_closed_track(
    track_rc: np.ndarray,
    w_rc: float,
    h_rc: float,
    y_eng: float,
    max_points: int = MAX_ROAD_WAYPOINTS,
    min_seg_m: float = 0.5,
) -> list[list[float]]:
    n = len(track_rc)
    m = min(n, max_points)
    idx = np.linspace(0, n, m, endpoint=False).astype(int)
    pts: list[list[float]] = []
    for x_rc, y_rc in track_rc[idx]:
        xe, ze = rc_to_engine_xz(float(x_rc), float(y_rc), w_rc, h_rc)
        if not pts or math.hypot(xe - pts[-1][0], ze - pts[-1][2]) >= min_seg_m:
            pts.append([round(xe, 3), round(y_eng, 3), round(ze, 3)])
    while len(pts) > 3 and math.hypot(pts[0][0] - pts[-1][0], pts[0][2] - pts[-1][2]) < min_seg_m:
        pts.pop()
    return pts


def build_world_blueprint(
    name: str,
    w_rc: float,
    h_rc: float,
    start_x: float,
    start_y: float,
    start_theta: float,
    *,
    track_rc: np.ndarray | None = None,
    track_w_rc: float = 0.55,
    poles_rc: list[np.ndarray] | None = None,
    pole_r_rc: float = 0.03,
    overhangs_rc: list[tuple[np.ndarray, np.ndarray, float, float]] | None = None,
    camo: bool = False,
    for_playground: bool = False,
) -> tuple[dict[str, Any], int]:
    """Build a validated `MapBlueprint` dict for `fps-physics`.

    Returns `(blueprint, road_segment_count)`.
    In headless CarSim mode (`for_playground=False`), actor 0 is placed on top of the
    north perimeter wall so its capsule cannot interfere with the car inside the arena,
    and road slabs sit nearly flush (2 cm) without curbs to match the flat painted track.
    """
    # MapBuilder perimeter walls have half-thickness 0.5 m centered at +-ground.size/2,
    # so adding 1.0 m makes the clear inner wall faces match RC [0, w] x [0, h] exactly.
    wall_height = 4.0
    ground_x = round(w_rc * LENGTH_SCALE + 1.0, 3)
    ground_z = round(h_rc * LENGTH_SCALE + 1.0, 3)

    car_x, car_z = rc_to_engine_xz(start_x, start_y, w_rc, h_rc)
    car_yaw_deg = round(rc_theta_to_engine_yaw_deg(start_theta), 3)

    has_track = track_rc is not None
    road_y = 0.08 if for_playground else 0.02
    road_thickness = 0.16 if for_playground else 0.04
    car_y = round((road_y if has_track else 0.0) + 0.02, 3)

    if for_playground:
        # Place the on-foot player spawn safely beside the car inside the arena.
        left_x = -math.sin(start_theta)
        left_y = math.cos(start_theta)
        sx = min(max(car_x + left_x * 6.0, -0.5 * w_rc * LENGTH_SCALE + 2.0), 0.5 * w_rc * LENGTH_SCALE - 2.0)
        sz = min(max(car_z + left_y * 6.0, -0.5 * h_rc * LENGTH_SCALE + 2.0), 0.5 * h_rc * LENGTH_SCALE - 2.0)
        spawn = [round(sx, 3), round(road_y + 0.05 if has_track else 0.05, 3), round(sz, 3)]
    else:
        # Keep actor 0 grounded on the north wall top, well outside the drivable arena.
        spawn = [0.0, round(wall_height + 0.02, 3), round(-0.5 * ground_z, 3)]

    elements: list[dict[str, Any]] = [
        {
            "type": "car",
            "label": "RC Car (1:67.5 Froude)",
            "preset": "rally_awd",
            "position": [round(car_x, 3), car_y, round(car_z, 3)],
            "yaw_deg": car_yaw_deg,
            "color": "orange",
            "spoiler": False,
            "auto_transmission": True,
        }
    ]

    road_segments = 0
    if has_track:
        pts = downsample_closed_track(track_rc, w_rc, h_rc, road_y)
        road_segments = len(pts)
        # Suzuka has a flat figure-8 intersection; curbs would create ridges across the crossing.
        use_curbs = bool(for_playground and name != "suzuka")
        elements.append(
            {
                "type": "road",
                "label": f"{name} circuit",
                "points": pts,
                "closed": True,
                "width": round(track_w_rc * LENGTH_SCALE, 3),
                "thickness": road_thickness,
                "curbs": use_curbs,
                "barriers": False,
                "material": "asphalt",
                "texture": "asphalt",
                "texture_scale": 0.65,
                "friction": 0.80,
            }
        )

    if poles_rc:
        pole_r_eng = round(pole_r_rc * LENGTH_SCALE, 3)
        pole_h_eng = 8.0
        for idx, p in enumerate(poles_rc):
            px, pz = rc_to_engine_xz(float(p[0]), float(p[1]), w_rc, h_rc)
            elements.append(
                {
                    "type": "cylinder",
                    "label": f"Pole {idx + 1}",
                    "position": [round(px, 3), 0.0, round(pz, 3)],
                    "radius": pole_r_eng,
                    "height": pole_h_eng,
                    "motion": "static",
                    "material": "concrete" if camo else "metal",
                    "color": "concrete" if camo else "silver",
                    "texture": "concrete" if camo else "hazard",
                    "texture_scale": 1.0,
                }
            )

    if overhangs_rc:
        bar_thick_eng = round(0.04 * LENGTH_SCALE, 3)
        for idx, (p1, p2, base_rc, top_rc) in enumerate(overhangs_rc):
            mid = 0.5 * (np.asarray(p1, float) + np.asarray(p2, float))
            d = np.asarray(p2, float) - np.asarray(p1, float)
            length_eng = round(float(np.hypot(d[0], d[1])) * LENGTH_SCALE, 3)
            if length_eng < 0.2:
                continue
            mx, mz = rc_to_engine_xz(float(mid[0]), float(mid[1]), w_rc, h_rc)
            # Align box width (+X) along segment (d[0], d[1]).
            yaw_deg = round(-math.degrees(math.atan2(float(d[1]), float(d[0]))), 3)
            elements.append(
                {
                    "type": "box",
                    "label": f"Overhang {idx + 1}",
                    "position": [round(mx, 3), round(base_rc * LENGTH_SCALE, 3), round(mz, 3)],
                    "size": [length_eng, round((top_rc - base_rc) * LENGTH_SCALE, 3), bar_thick_eng],
                    "yaw_deg": yaw_deg,
                    "motion": "static",
                    "material": "metal",
                    "color": "concrete",
                    "texture": "metal",
                    "texture_scale": 1.0,
                }
            )

    ground = {
        "size": [ground_x, ground_z],
        "material": "grass" if has_track else "concrete",
        "color": "grass" if has_track else "concrete",
        "texture": "grass" if has_track else "concrete",
        "texture_scale": 0.45 if has_track else 0.55,
        "friction": 0.55 if has_track else 0.80,
        "walls": True,
        "wall_height": wall_height,
        "wall_color": "concrete",
        "wall_texture": "concrete",
    }

    blueprint = {
        "name": f"rc-{name}",
        "mode": "driving",
        "gravity": 9.81,
        "spawn": spawn,
        "ground": ground,
        "elements": elements,
    }
    return blueprint, road_segments


def make_rc_vehicle_spec(vehicle_id: int, chassis_entity: int) -> dict[str, Any]:
    """RC-calibrated VehicleSpec matching `WHEELBASE_M * LENGTH_SCALE` and `MAX_STEER_DEG`.

    Uses a single forward gear (electric RC motor), no artificial high-speed steering
    attenuation or countersteer gyro, and AWD traction with Pacejka tires.
    """
    half_wb = 0.5 * WHEELBASE_M * LENGTH_SCALE  # 1.35 m -> 2.70 m wheelbase
    half_track = 0.86
    mount_y = -0.10
    radius = 0.36
    width = 0.26
    rest = 0.40
    travel = 0.24

    def wheel(x: float, z: float, steerable: bool, brake_bias: float, pair: int) -> dict[str, Any]:
        return {
            "offset": [x, mount_y, z],
            "radius": radius,
            "width": width,
            "suspension_rest": rest,
            "suspension_travel": travel,
            "spring_stiffness": 28_000.0,
            "damping_compression": 3_400.0,
            "damping_rebound": 4_600.0,
            "max_suspension_force": 28_000.0,
            "steerable": steerable,
            "driven": True,
            "handbrake": True,
            "brake_bias": brake_bias,
            "grip_scale": 1.0,
            "anti_roll_pair": pair,
        }

    return {
        "id": vehicle_id,
        "chassis_entity": chassis_entity,
        "drive_type": "awd",
        "wheels": [
            wheel(-half_track, half_wb, True, 0.60, 1),
            wheel(half_track, half_wb, True, 0.60, 0),
            wheel(-half_track, -half_wb, False, 0.40, 3),
            wheel(half_track, -half_wb, False, 0.40, 2),
        ],
        "max_steer_angle": math.radians(PHYS_MAX_STEER_DEG),
        "steer_speed": 1.15,              # 1.15 * TIME_SCALE(8.216) ~= 9.45 rad/s in RC time
        "high_speed_steer_factor": 1.0,
        "steer_speed_ref": 24.0,
        "ackermann": 0.85,
        "countersteer_assist": 0.0,
        "tire_grip": 1.25,
        "pacejka_b": 10.0,
        "pacejka_c": 1.80,
        "pacejka_e": 0.94,
        "load_sensitivity": 0.10,
        "rolling_resistance": 0.018,
        "roll_influence": 0.30,
        "anti_roll_stiffness": 14_000.0,
        "max_engine_torque": 240.0,
        "idle_rpm": 1_000.0,
        "peak_torque_rpm": 3_800.0,
        "redline_rpm": 9_000.0,
        "gear_ratios": [3.40],
        "reverse_ratio": 3.40,
        "final_drive": 3.80,
        "auto_transmission": True,
        "shift_up_rpm": 8_500.0,
        "shift_down_rpm": 1_500.0,
        "max_brake_torque": 3_200.0,
        "handbrake_torque": 3_200.0,
        "abs_enabled": True,
        "tcs_enabled": True,
        "lsd_locking": 0.50,
        "drag_coefficient": 0.35,
        "downforce_coefficient": 0.10,
        "seat_offset": [-0.36, 0.68, -0.05],
        "exit_offset": [-1.80, 0.05, 0.0],
        "wheel_color": [0.13, 0.13, 0.14],
    }


def _esc_pedals(
    target_v_eng: float,
    forward_speed: float,
    gear: int,
) -> tuple[float, float, bool]:
    """Map desired engine forward speed -> `(throttle, brake, handbrake)` for auto_transmission.

    Respects `vehicles.rs` auto-reverse shift gates (+0.45 m/s into reverse, -0.35 m/s
    back to 1st) so stopping never accidentally triggers reverse and vice versa.
    """
    tau_eng = RC_TAU_SPEED * TIME_SCALE  # ~2.05 s engine time <-> 0.25 s RC time
    drive_gain = 0.27                    # throttle per m/s^2 desired acceleration
    brake_gain = 0.18                    # brake per m/s^2 desired deceleration
    # Compensate vehicles.rs's 0.01 throttle deadband + aerodynamic drag.
    aero_ff = 0.012 + 0.0005 * forward_speed * forward_speed

    if abs(target_v_eng) < 0.05:
        if gear > 0 and forward_speed > 0.50:
            a_dec = forward_speed / tau_eng
            return 0.0, float(min(max(a_dec * brake_gain, 0.12), 1.0)), False
        if gear < 0 and forward_speed < -0.45:
            a_dec = -forward_speed / tau_eng
            return float(min(max(a_dec * brake_gain, 0.12), 1.0)), 0.0, False
        return 0.0, 0.0, True

    if target_v_eng > 0.0:
        if gear < 0:
            if forward_speed <= -0.35:
                return float(min(max(-forward_speed * 0.35 + 0.15, 0.20), 1.0)), 0.0, False
            return 0.25, 0.0, False
        a_cmd = (target_v_eng - forward_speed) / tau_eng
        if a_cmd > 0.0:
            thr = aero_ff + a_cmd * drive_gain
            return float(min(max(thr, 0.0), 1.0)), 0.0, False
        if a_cmd < -0.03 and forward_speed > 0.55:
            return 0.0, float(min(max((-a_cmd) * brake_gain, 0.0), 1.0)), False
        return 0.0, 0.0, False

    # Reverse requested (target_v_eng < 0)
    if gear >= 1:
        if forward_speed >= 0.45:
            return 0.0, float(min(max(forward_speed * 0.35 + 0.15, 0.20), 1.0)), False
        return 0.0, 0.25, False
    # In gear < 0: brake pedal drives backward, throttle pedal brakes.
    a_cmd = (forward_speed - target_v_eng) / tau_eng  # >0 means accelerate further backward
    if a_cmd > 0.0:
        rev_thr = aero_ff + a_cmd * drive_gain
        return 0.0, float(min(max(rev_thr, 0.0), 1.0)), False
    if a_cmd < -0.03 and forward_speed < -0.45:
        return float(min(max((-a_cmd) * brake_gain, 0.0), 1.0)), 0.0, False
    return 0.0, 0.0, False


class FpsPhysicsClient:
    """Line-delimited JSON v3 client for `fps-physics/bin/agent.exe`."""

    def __init__(self, engine_dir: str | Path | None = None):
        self.exe = resolve_binary("agent.exe", engine_dir)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            [str(self.exe)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            creationflags=creationflags,
        )
        atexit.register(self.close)
        caps = self.request({"op": "capabilities"})
        if caps.get("protocol") != 3:
            self.close()
            raise RuntimeError(f"Unsupported fps-physics protocol: {caps}")

    def request(self, cmd: dict[str, Any]) -> Any:
        return self.request_many([cmd])[0]

    def request_many(self, cmds: list[dict[str, Any]]) -> list[Any]:
        """Pipeline a batch of NDJSON commands in a single write/flush round-trip."""
        if not cmds:
            return []
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError("fps-physics agent process is not running")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        payload = "".join(json.dumps(c, separators=(",", ":")) + "\n" for c in cmds)
        self._proc.stdin.write(payload)
        self._proc.stdin.flush()
        results: list[Any] = []
        for _ in cmds:
            line = self._proc.stdout.readline()
            if not line:
                stderr = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"fps-physics agent exited unexpectedly: {stderr.strip()}")
            reply = json.loads(line)
            if not reply.get("ok"):
                err = reply.get("error", {})
                raise RuntimeError(f"fps-physics error ({err.get('code')}): {err.get('message')}")
            results.append(reply["result"])
        return results

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is None:
            return
        self._proc = None
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            if proc.poll() is None:
                proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        finally:
            for stream in (proc.stdout, proc.stderr):
                if stream and not stream.closed:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def __del__(self) -> None:
        self.close()


class FpsPhysicsWorld:
    """Manages one RC simulation world inside `fps-physics`."""

    def __init__(
        self,
        name: str,
        w_rc: float,
        h_rc: float,
        start_x: float,
        start_y: float,
        start_theta: float,
        *,
        dt_rc: float,
        track_rc: np.ndarray | None = None,
        track_w_rc: float = 0.55,
        poles_rc: list[np.ndarray] | None = None,
        pole_r_rc: float = 0.03,
        overhangs_rc: list[tuple[np.ndarray, np.ndarray, float, float]] | None = None,
        camo: bool = False,
        engine_dir: str | Path | None = None,
    ):
        self.w_rc = w_rc
        self.h_rc = h_rc
        self.dt_rc = dt_rc
        self.client = FpsPhysicsClient(engine_dir)

        bp, road_segments = build_world_blueprint(
            name,
            w_rc,
            h_rc,
            start_x,
            start_y,
            start_theta,
            track_rc=track_rc,
            track_w_rc=track_w_rc,
            poles_rc=poles_rc,
            pole_r_rc=pole_r_rc,
            overhangs_rc=overhangs_rc,
            camo=camo,
            for_playground=False,
        )
        built = self.client.request({"op": "build_map", "blueprint": bp})
        v0 = built["vehicles"][0]
        self.chassis_entity: int = int(v0["chassis_entity"])
        # Classify ground and flush road slabs geometrically (static bodies with center y < 0.25 m)
        # instead of assuming entity ID ordering in map_builder.
        n_entities = int(built.get("summary", {}).get("entities", 0))
        self._non_obstacle_ids: set[int] = set()
        if n_entities > 0:
            bodies = self.client.request_many(
                [{"op": "body", "id": eid} for eid in range(1, n_entities + 1)]
            )
            for b in bodies:
                bid = int(b["id"])
                if bid == self.chassis_entity:
                    continue
                if b.get("motion") == "static" and float(b["position"][1]) < 0.25:
                    self._non_obstacle_ids.add(bid)
        if not self._non_obstacle_ids:
            self._non_obstacle_ids = {1}
            if road_segments > 0:
                self._non_obstacle_ids.update(
                    range(self.chassis_entity + 1, self.chassis_entity + 1 + road_segments)
                )

        # Swap default preset vehicle (id=1) for our RC-calibrated vehicle (id=2).
        self.vehicle_id = 2
        _, self.vehicle_state = self.client.request_many(
            [
                {"op": "remove_vehicle", "id": int(v0["id"])},
                {"op": "add_vehicle", "vehicle": make_rc_vehicle_spec(self.vehicle_id, self.chassis_entity)},
            ]
        )

        self._active_contacts: set[int] = set()
        self._tick_accum = 0.0

        # Let suspension settle cleanly on the wheels before frame 0.
        _, obs, self.vehicle_state = self.client.request_many(
            [
                {
                    "op": "set_vehicle_input",
                    "id": self.vehicle_id,
                    "input": {"throttle": 0.0, "brake": 0.0, "steer": 0.0, "handbrake": True},
                },
                {"op": "step", "ticks": 60},
                {"op": "vehicle", "id": self.vehicle_id},
            ]
        )
        self._process_events(obs.get("events", []))

    def _process_events(self, events: list[dict[str, Any]]) -> bool:
        had_obstacle_contact = False
        cid = self.chassis_entity
        for rec in events:
            ev = rec.get("event", {})
            etype = ev.get("type")
            if etype not in ("contact_started", "contact_ended"):
                continue
            a, b = ev.get("a"), ev.get("b")
            if a == cid:
                other = b
            elif b == cid:
                other = a
            else:
                continue
            if other in self._non_obstacle_ids:
                continue
            if etype == "contact_started":
                self._active_contacts.add(other)
                had_obstacle_contact = True
            else:
                self._active_contacts.discard(other)
        return had_obstacle_contact

    def read_rc_state(self, collided: bool = False) -> dict[str, Any]:
        vs = self.vehicle_state
        pos = vs["position"]
        x_rc, y_rc = engine_to_rc_xy(pos[0], pos[2], self.w_rc, self.h_rc)
        theta_rc = engine_quat_to_rc_theta(vs["rotation"])
        speed_rc = float(vs["forward_speed"]) / TIME_SCALE
        yaw_rate_rc = -float(vs["angular_velocity"][1]) * TIME_SCALE
        steer_rc = -float(vs["steer_angle"])
        return {
            "x": x_rc,
            "y": y_rc,
            "theta": theta_rc,
            "speed": speed_rc,
            "yaw_rate": yaw_rate_rc,
            "steer": steer_rc,
            "collided": collided,
        }

    def step(self, steer_byte: float, throttle_byte: float) -> dict[str, Any]:
        target_v_rc = (float(throttle_byte) - 128.0) * RC_SPEED_PER_UNIT
        target_v_eng = target_v_rc * TIME_SCALE
        # steer_byte < 128 = left -> negative engine steer; > 128 = right -> positive engine steer.
        # 128 +/- 64 maps to +/- MAX_STEER_DEG (24.55 deg); higher effective deltas reach PHYS_MAX_STEER_DEG (27.5 deg).
        desired_deg = (float(steer_byte) - 128.0) / 64.0 * MAX_STEER_DEG
        steer_cmd = float(np.clip(desired_deg / PHYS_MAX_STEER_DEG, -1.0, 1.0))

        self._tick_accum += (self.dt_rc * TIME_SCALE) / ENGINE_DT
        total_ticks = max(1, int(round(self._tick_accum)))
        self._tick_accum -= total_ticks

        # Substep the ESC controller (~4 times per RC frame) for smooth speed tracking
        # without ever oscillating across auto-transmission gear thresholds.
        substep_ticks = 8
        remaining = total_ticks
        had_contact = False
        while remaining > 0:
            chunk = min(substep_ticks, remaining)
            remaining -= chunk
            thr, brk, hb = _esc_pedals(
                target_v_eng,
                float(self.vehicle_state["forward_speed"]),
                int(self.vehicle_state["gear"]),
            )
            _, obs, self.vehicle_state = self.client.request_many(
                [
                    {
                        "op": "set_vehicle_input",
                        "id": self.vehicle_id,
                        "input": {
                            "throttle": thr,
                            "brake": brk,
                            "steer": steer_cmd,
                            "handbrake": hb,
                        },
                    },
                    {"op": "step", "ticks": chunk},
                    {"op": "vehicle", "id": self.vehicle_id},
                ]
            )
            if self._process_events(obs.get("events", [])):
                had_contact = True

        return self.read_rc_state(collided=bool(self._active_contacts) or had_contact)

    def close(self) -> None:
        self.client.close()


def export_playground_map(
    name: str,
    out_dir: str | Path,
    blueprint: dict[str, Any],
    engine_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Write `<name>.blueprint.json` and compile `<name>.scene.json` via `scene-tool.exe`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bp_path = out / f"{name}.blueprint.json"
    scene_path = out / f"{name}.scene.json"
    bp_path.write_text(json.dumps(blueprint, indent=2) + "\n", encoding="utf-8")

    scene_tool = resolve_binary("scene-tool.exe", engine_dir)
    proc = subprocess.run(
        [str(scene_tool), "build-map", str(bp_path), str(scene_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"scene-tool build-map failed for {name}:\n{proc.stderr or proc.stdout}")
    return bp_path, scene_path
