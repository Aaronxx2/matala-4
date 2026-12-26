//! Deterministic raycast vehicle dynamics: suspension, anti-roll bars,
//! Pacejka-inspired combined-slip tires, powertrain/gearbox, ABS/TCS/LSD and aero.
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

use crate::{Quat, Vec3};

use super::{
    invalid, missing,
    queries::QueryMask,
    scene::{bounded_vec, Motion, DT},
    simulation::{Event, Simulation},
    vec3, vector, Result,
};

pub const MAX_VEHICLES: usize = 64;
const WHEEL_SUBSTEPS: usize = 4;
const WHEEL_INERTIA: f32 = 1.25;
const DRIVETRAIN_EFFICIENCY: f32 = 0.88;
const SHIFT_COOLDOWN_TICKS: u16 = 24;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DriveType {
    Fwd,
    #[default]
    Rwd,
    Awd,
}

fn default_one() -> f32 {
    1.0
}
fn default_true() -> bool {
    true
}
fn default_wheel_color() -> [f32; 3] {
    [0.12, 0.13, 0.15]
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WheelSpec {
    pub offset: [f32; 3],
    pub radius: f32,
    pub width: f32,
    pub suspension_rest: f32,
    pub suspension_travel: f32,
    pub spring_stiffness: f32,
    pub damping_compression: f32,
    pub damping_rebound: f32,
    pub max_suspension_force: f32,
    #[serde(default)]
    pub steerable: bool,
    #[serde(default)]
    pub driven: bool,
    #[serde(default)]
    pub handbrake: bool,
    #[serde(default = "default_one")]
    pub brake_bias: f32,
    #[serde(default = "default_one")]
    pub grip_scale: f32,
    #[serde(default)]
    pub anti_roll_pair: Option<usize>,
}

impl WheelSpec {
    pub fn validate(&self, index: usize, wheel_count: usize) -> Result<()> {
        bounded_vec(self.offset, 25.0, "wheel.offset")?;
        for (name, v, min, max) in [
            ("wheel.radius", self.radius, 0.08, 2.0),
            ("wheel.width", self.width, 0.05, 1.2),
            ("wheel.suspension_rest", self.suspension_rest, 0.05, 2.5),
            ("wheel.suspension_travel", self.suspension_travel, 0.02, 2.0),
            (
                "wheel.spring_stiffness",
                self.spring_stiffness,
                500.0,
                500_000.0,
            ),
            (
                "wheel.damping_compression",
                self.damping_compression,
                0.0,
                100_000.0,
            ),
            (
                "wheel.damping_rebound",
                self.damping_rebound,
                0.0,
                100_000.0,
            ),
            (
                "wheel.max_suspension_force",
                self.max_suspension_force,
                500.0,
                500_000.0,
            ),
            ("wheel.brake_bias", self.brake_bias, 0.0, 2.0),
            ("wheel.grip_scale", self.grip_scale, 0.05, 4.0),
        ] {
            if !v.is_finite() || !(min..=max).contains(&v) {
                return Err(invalid(format!("invalid {name}")));
            }
        }
        if self.suspension_travel > self.suspension_rest {
            return Err(invalid("wheel.suspension_travel exceeds suspension_rest"));
        }
        if let Some(pair) = self.anti_roll_pair {
            if pair >= wheel_count || pair == index {
                return Err(invalid("wheel.anti_roll_pair out of range or self"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct VehicleSpec {
    pub id: u32,
    pub chassis_entity: u32,
    #[serde(default)]
    pub drive_type: DriveType,
    pub wheels: Vec<WheelSpec>,
    pub max_steer_angle: f32,
    pub steer_speed: f32,
    pub high_speed_steer_factor: f32,
    pub steer_speed_ref: f32,
    pub ackermann: f32,
    pub countersteer_assist: f32,
    pub tire_grip: f32,
    pub pacejka_b: f32,
    pub pacejka_c: f32,
    pub pacejka_e: f32,
    pub load_sensitivity: f32,
    pub rolling_resistance: f32,
    pub roll_influence: f32,
    pub anti_roll_stiffness: f32,
    pub max_engine_torque: f32,
    pub idle_rpm: f32,
    pub peak_torque_rpm: f32,
    pub redline_rpm: f32,
    pub gear_ratios: Vec<f32>,
    pub reverse_ratio: f32,
    pub final_drive: f32,
    #[serde(default = "default_true")]
    pub auto_transmission: bool,
    pub shift_up_rpm: f32,
    pub shift_down_rpm: f32,
    pub max_brake_torque: f32,
    pub handbrake_torque: f32,
    #[serde(default = "default_true")]
    pub abs_enabled: bool,
    #[serde(default)]
    pub tcs_enabled: bool,
    pub lsd_locking: f32,
    pub drag_coefficient: f32,
    pub downforce_coefficient: f32,
    #[serde(default)]
    pub seat_offset: [f32; 3],
    #[serde(default)]
    pub exit_offset: [f32; 3],
    #[serde(default = "default_wheel_color")]
    pub wheel_color: [f32; 3],
}

struct FourWheelLayout {
    drive: DriveType,
    half_track: f32,
    front_z: f32,
    rear_z: f32,
    mount_y: f32,
    radius: f32,
    width: f32,
    rest: f32,
    travel: f32,
    stiffness_front: f32,
    stiffness_rear: f32,
    damp_comp: f32,
    damp_reb: f32,
    rear_grip: f32,
}

impl VehicleSpec {
    fn four_wheels(p: FourWheelLayout) -> Vec<WheelSpec> {
        let front_driven = matches!(p.drive, DriveType::Fwd | DriveType::Awd);
        let rear_driven = matches!(p.drive, DriveType::Rwd | DriveType::Awd);
        vec![
            // 0: Front-Left (-X, +Z)
            WheelSpec {
                offset: [-p.half_track, p.mount_y, p.front_z],
                radius: p.radius,
                width: p.width,
                suspension_rest: p.rest,
                suspension_travel: p.travel,
                spring_stiffness: p.stiffness_front,
                damping_compression: p.damp_comp,
                damping_rebound: p.damp_reb,
                max_suspension_force: 28_000.0,
                steerable: true,
                driven: front_driven,
                handbrake: false,
                brake_bias: 0.65,
                grip_scale: 1.0,
                anti_roll_pair: Some(1),
            },
            // 1: Front-Right (+X, +Z)
            WheelSpec {
                offset: [p.half_track, p.mount_y, p.front_z],
                radius: p.radius,
                width: p.width,
                suspension_rest: p.rest,
                suspension_travel: p.travel,
                spring_stiffness: p.stiffness_front,
                damping_compression: p.damp_comp,
                damping_rebound: p.damp_reb,
                max_suspension_force: 28_000.0,
                steerable: true,
                driven: front_driven,
                handbrake: false,
                brake_bias: 0.65,
                grip_scale: 1.0,
                anti_roll_pair: Some(0),
            },
            // 2: Rear-Left (-X, -Z)
            WheelSpec {
                offset: [-p.half_track, p.mount_y, p.rear_z],
                radius: p.radius,
                width: p.width,
                suspension_rest: p.rest,
                suspension_travel: p.travel,
                spring_stiffness: p.stiffness_rear,
                damping_compression: p.damp_comp,
                damping_rebound: p.damp_reb,
                max_suspension_force: 28_000.0,
                steerable: false,
                driven: rear_driven,
                handbrake: true,
                brake_bias: 0.35,
                grip_scale: p.rear_grip,
                anti_roll_pair: Some(3),
            },
            // 3: Rear-Right (+X, -Z)
            WheelSpec {
                offset: [p.half_track, p.mount_y, p.rear_z],
                radius: p.radius,
                width: p.width,
                suspension_rest: p.rest,
                suspension_travel: p.travel,
                spring_stiffness: p.stiffness_rear,
                damping_compression: p.damp_comp,
                damping_rebound: p.damp_reb,
                max_suspension_force: 28_000.0,
                steerable: false,
                driven: rear_driven,
                handbrake: true,
                brake_bias: 0.35,
                grip_scale: p.rear_grip,
                anti_roll_pair: Some(2),
            },
        ]
    }

    /// Balanced rear-wheel-drive sports coupe (~1350 kg chassis, 1G tuned).
    pub fn sports_rwd(id: u32, chassis_entity: u32) -> Self {
        Self {
            id,
            chassis_entity,
            drive_type: DriveType::Rwd,
            wheels: Self::four_wheels(FourWheelLayout {
                drive: DriveType::Rwd,
                half_track: 0.86,
                front_z: 1.38,
                rear_z: -1.36,
                mount_y: -0.14,
                radius: 0.34,
                width: 0.25,
                rest: 0.34,
                travel: 0.20,
                stiffness_front: 34_000.0,
                stiffness_rear: 31_000.0,
                damp_comp: 3_200.0,
                damp_reb: 4_600.0,
                rear_grip: 1.03,
            }),
            max_steer_angle: 0.56,
            steer_speed: 3.4,
            high_speed_steer_factor: 0.38,
            steer_speed_ref: 24.0,
            ackermann: 0.75,
            countersteer_assist: 0.25,
            tire_grip: 1.18,
            pacejka_b: 10.0,
            pacejka_c: 1.85,
            pacejka_e: 0.96,
            load_sensitivity: 0.12,
            rolling_resistance: 0.015,
            roll_influence: 0.42,
            anti_roll_stiffness: 12_500.0,
            max_engine_torque: 380.0,
            idle_rpm: 900.0,
            peak_torque_rpm: 4_800.0,
            redline_rpm: 7_400.0,
            gear_ratios: vec![3.45, 2.18, 1.50, 1.12, 0.88, 0.72],
            reverse_ratio: 3.25,
            final_drive: 3.90,
            auto_transmission: true,
            shift_up_rpm: 6_750.0,
            shift_down_rpm: 2_650.0,
            max_brake_torque: 4_200.0,
            handbrake_torque: 2_800.0,
            abs_enabled: true,
            tcs_enabled: false,
            lsd_locking: 0.40,
            drag_coefficient: 0.36,
            downforce_coefficient: 0.28,
            seat_offset: [-0.36, 0.62, -0.05],
            exit_offset: [-1.75, 0.05, 0.0],
            wheel_color: default_wheel_color(),
        }
    }

    /// Grippy all-wheel-drive rally car with longer suspension travel.
    pub fn rally_awd(id: u32, chassis_entity: u32) -> Self {
        Self {
            id,
            chassis_entity,
            drive_type: DriveType::Awd,
            wheels: Self::four_wheels(FourWheelLayout {
                drive: DriveType::Awd,
                half_track: 0.88,
                front_z: 1.34,
                rear_z: -1.34,
                mount_y: -0.10,
                radius: 0.36,
                width: 0.26,
                rest: 0.44,
                travel: 0.30,
                stiffness_front: 25_000.0,
                stiffness_rear: 24_000.0,
                damp_comp: 2_900.0,
                damp_reb: 4_100.0,
                rear_grip: 1.05,
            }),
            max_steer_angle: 0.62,
            steer_speed: 3.8,
            high_speed_steer_factor: 0.42,
            steer_speed_ref: 22.0,
            ackermann: 0.70,
            countersteer_assist: 0.30,
            tire_grip: 1.24,
            pacejka_b: 9.2,
            pacejka_c: 1.80,
            pacejka_e: 0.94,
            load_sensitivity: 0.10,
            rolling_resistance: 0.018,
            roll_influence: 0.38,
            anti_roll_stiffness: 9_500.0,
            max_engine_torque: 430.0,
            idle_rpm: 1_000.0,
            peak_torque_rpm: 4_400.0,
            redline_rpm: 7_200.0,
            gear_ratios: vec![3.60, 2.35, 1.65, 1.22, 0.94, 0.76],
            reverse_ratio: 3.30,
            final_drive: 4.10,
            auto_transmission: true,
            shift_up_rpm: 6_600.0,
            shift_down_rpm: 2_500.0,
            max_brake_torque: 4_400.0,
            handbrake_torque: 3_000.0,
            abs_enabled: true,
            tcs_enabled: true,
            lsd_locking: 0.55,
            drag_coefficient: 0.42,
            downforce_coefficient: 0.22,
            seat_offset: [-0.36, 0.68, -0.05],
            exit_offset: [-1.80, 0.05, 0.0],
            wheel_color: [0.13, 0.13, 0.14],
        }
    }

    /// High-angle RWD drift car with wide steering lock and strong rear torque.
    pub fn drift_car(id: u32, chassis_entity: u32) -> Self {
        Self {
            id,
            chassis_entity,
            drive_type: DriveType::Rwd,
            wheels: Self::four_wheels(FourWheelLayout {
                drive: DriveType::Rwd,
                half_track: 0.88,
                front_z: 1.38,
                rear_z: -1.36,
                mount_y: -0.14,
                radius: 0.34,
                width: 0.26,
                rest: 0.32,
                travel: 0.18,
                stiffness_front: 38_000.0,
                stiffness_rear: 34_000.0,
                damp_comp: 3_500.0,
                damp_reb: 5_000.0,
                rear_grip: 0.90,
            }),
            max_steer_angle: 0.78,
            steer_speed: 4.4,
            high_speed_steer_factor: 0.50,
            steer_speed_ref: 28.0,
            ackermann: 0.35,
            countersteer_assist: 0.40,
            tire_grip: 1.06,
            pacejka_b: 8.5,
            pacejka_c: 1.75,
            pacejka_e: 0.90,
            load_sensitivity: 0.14,
            rolling_resistance: 0.014,
            roll_influence: 0.36,
            anti_roll_stiffness: 15_500.0,
            max_engine_torque: 520.0,
            idle_rpm: 950.0,
            peak_torque_rpm: 4_600.0,
            redline_rpm: 7_800.0,
            gear_ratios: vec![3.35, 2.15, 1.48, 1.10, 0.86, 0.70],
            reverse_ratio: 3.20,
            final_drive: 4.10,
            auto_transmission: true,
            shift_up_rpm: 7_200.0,
            shift_down_rpm: 2_800.0,
            max_brake_torque: 4_200.0,
            handbrake_torque: 3_400.0,
            abs_enabled: true,
            tcs_enabled: false,
            lsd_locking: 0.85,
            drag_coefficient: 0.37,
            downforce_coefficient: 0.24,
            seat_offset: [-0.36, 0.60, -0.05],
            exit_offset: [-1.75, 0.05, 0.0],
            wheel_color: [0.11, 0.11, 0.13],
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.id == 0 {
            return Err(invalid("vehicle id must be nonzero"));
        }
        if self.chassis_entity == 0 {
            return Err(invalid("vehicle chassis_entity must be nonzero"));
        }
        if !(2..=8).contains(&self.wheels.len()) {
            return Err(invalid("vehicle must have 2..=8 wheels"));
        }
        for (i, w) in self.wheels.iter().enumerate() {
            w.validate(i, self.wheels.len())?;
        }
        if !(1..=8).contains(&self.gear_ratios.len()) {
            return Err(invalid("vehicle must have 1..=8 forward gears"));
        }
        for &r in &self.gear_ratios {
            if !r.is_finite() || !(0.2..=15.0).contains(&r) {
                return Err(invalid("invalid gear ratio"));
            }
        }
        for (name, v, min, max) in [
            ("max_steer_angle", self.max_steer_angle, 0.05, 1.2),
            ("steer_speed", self.steer_speed, 0.2, 20.0),
            (
                "high_speed_steer_factor",
                self.high_speed_steer_factor,
                0.05,
                1.0,
            ),
            ("steer_speed_ref", self.steer_speed_ref, 2.0, 200.0),
            ("ackermann", self.ackermann, 0.0, 1.0),
            ("countersteer_assist", self.countersteer_assist, 0.0, 1.0),
            ("tire_grip", self.tire_grip, 0.1, 4.0),
            ("pacejka_b", self.pacejka_b, 1.0, 30.0),
            ("pacejka_c", self.pacejka_c, 0.5, 3.0),
            ("pacejka_e", self.pacejka_e, -2.0, 1.0),
            ("load_sensitivity", self.load_sensitivity, 0.0, 0.45),
            ("rolling_resistance", self.rolling_resistance, 0.0, 0.5),
            ("roll_influence", self.roll_influence, 0.0, 1.0),
            (
                "anti_roll_stiffness",
                self.anti_roll_stiffness,
                0.0,
                200_000.0,
            ),
            ("max_engine_torque", self.max_engine_torque, 10.0, 10_000.0),
            ("idle_rpm", self.idle_rpm, 300.0, 4_000.0),
            ("peak_torque_rpm", self.peak_torque_rpm, 500.0, 18_000.0),
            ("redline_rpm", self.redline_rpm, 1_500.0, 22_000.0),
            ("reverse_ratio", self.reverse_ratio, 0.5, 15.0),
            ("final_drive", self.final_drive, 0.5, 15.0),
            ("shift_up_rpm", self.shift_up_rpm, 1_000.0, 22_000.0),
            ("shift_down_rpm", self.shift_down_rpm, 400.0, 18_000.0),
            ("max_brake_torque", self.max_brake_torque, 50.0, 50_000.0),
            ("handbrake_torque", self.handbrake_torque, 0.0, 50_000.0),
            ("lsd_locking", self.lsd_locking, 0.0, 1.0),
            ("drag_coefficient", self.drag_coefficient, 0.0, 20.0),
            (
                "downforce_coefficient",
                self.downforce_coefficient,
                0.0,
                20.0,
            ),
        ] {
            if !v.is_finite() || !(min..=max).contains(&v) {
                return Err(invalid(format!("invalid vehicle.{name}")));
            }
        }
        if self.idle_rpm >= self.redline_rpm || self.shift_down_rpm >= self.shift_up_rpm {
            return Err(invalid("vehicle RPM thresholds inconsistent"));
        }
        bounded_vec(self.seat_offset, 25.0, "vehicle.seat_offset")?;
        bounded_vec(self.exit_offset, 25.0, "vehicle.exit_offset")?;
        if self
            .wheel_color
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err(invalid("vehicle.wheel_color outside 0..=1"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct VehicleInput {
    pub throttle: f32,
    pub brake: f32,
    pub steer: f32,
    pub handbrake: bool,
    pub shift: i8,
    pub clutch: f32,
}

impl VehicleInput {
    pub fn validate(&self) -> Result<()> {
        for (name, v, min, max) in [
            ("throttle", self.throttle, 0.0, 1.0),
            ("brake", self.brake, 0.0, 1.0),
            ("steer", self.steer, -1.0, 1.0),
            ("clutch", self.clutch, 0.0, 1.0),
        ] {
            if !v.is_finite() || !(min..=max).contains(&v) {
                return Err(invalid(format!("invalid vehicle input {name}")));
            }
        }
        if !(-1..=1).contains(&self.shift) {
            return Err(invalid("vehicle input shift must be -1, 0, or 1"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct WheelState {
    pub grounded: bool,
    pub contact_entity: Option<u32>,
    pub contact_point: [f32; 3],
    pub contact_normal: [f32; 3],
    pub surface_friction: f32,
    pub hub_position: [f32; 3],
    pub suspension_length: f32,
    pub compression: f32,
    pub steer_angle: f32,
    pub spin_angle: f32,
    pub angular_velocity: f32,
    pub load: f32,
    pub slip_ratio: f32,
    pub slip_angle: f32,
    pub longitudinal_force: f32,
    pub lateral_force: f32,
    pub skid_intensity: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct VehicleState {
    pub id: u32,
    pub chassis_entity: u32,
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub linear_velocity: [f32; 3],
    pub angular_velocity: [f32; 3],
    pub speed_mps: f32,
    pub speed_kmh: f32,
    pub forward_speed: f32,
    pub lateral_speed: f32,
    pub rpm: f32,
    pub gear: i8,
    pub steer_angle: f32,
    pub throttle: f32,
    pub brake: f32,
    pub handbrake: bool,
    pub abs_active: bool,
    pub tcs_active: bool,
    pub grounded_wheels: u8,
    pub wheels: Vec<WheelState>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct WheelRuntime {
    pub prev_compression_m: f32,
    pub spin_angle: f32,
    pub angular_velocity: f32,
    pub state: WheelState,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Vehicle {
    pub spec: VehicleSpec,
    pub input: VehicleInput,
    pub steer_angle: f32,
    pub gear: i8,
    pub rpm: f32,
    pub shift_cooldown: u16,
    pub shift_held: i8,
    pub abs_active: bool,
    pub tcs_active: bool,
    pub wheels: Vec<WheelRuntime>,
}

fn pacejka(slip: f32, b: f32, c: f32, e: f32) -> f32 {
    let bx = b * slip;
    (c * (bx - e * (bx - bx.atan())).atan()).sin()
}

fn engine_torque_curve(spec: &VehicleSpec, rpm: f32) -> f32 {
    if rpm >= spec.redline_rpm {
        return 0.0;
    }
    let norm = if rpm <= spec.peak_torque_rpm {
        let span = (spec.peak_torque_rpm - spec.idle_rpm).max(1.0);
        let t = ((rpm - spec.idle_rpm) / span).clamp(0.0, 1.0);
        0.58 + 0.42 * (1.0 - (1.0 - t) * (1.0 - t))
    } else {
        let span = (spec.redline_rpm - spec.peak_torque_rpm).max(1.0);
        let t = ((rpm - spec.peak_torque_rpm) / span).clamp(0.0, 1.0);
        1.0 - 0.24 * t * t
    };
    spec.max_engine_torque * norm
}

fn wheelbase_and_track(wheels: &[WheelSpec]) -> (f32, f32) {
    let (mut min_z, mut max_z) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    for w in wheels {
        min_z = min_z.min(w.offset[2]);
        max_z = max_z.max(w.offset[2]);
        min_x = min_x.min(w.offset[0]);
        max_x = max_x.max(w.offset[0]);
    }
    ((max_z - min_z).max(0.8), (max_x - min_x).max(0.6))
}

fn ackermann_angle(base_steer: f32, offset_x: f32, wheelbase: f32, track: f32, blend: f32) -> f32 {
    let abs_s = base_steer.abs();
    if abs_s < 1e-4 || blend <= 0.0 {
        return base_steer;
    }
    let turn_r = wheelbase / abs_s.tan().max(1e-4);
    // +steer turns right (+X): right wheel (offset_x > 0) is inner.
    let is_inner = base_steer * offset_x > 0.0;
    let denom = if is_inner {
        (turn_r - track * 0.5).max(0.55)
    } else {
        turn_r + track * 0.5
    };
    let ack = (wheelbase / denom).atan().copysign(base_steer);
    base_steer + (ack - base_steer) * blend
}

fn current_gear_ratio(spec: &VehicleSpec, gear: i8) -> f32 {
    if gear < 0 {
        -spec.reverse_ratio * spec.final_drive
    } else if gear == 0 {
        0.0
    } else {
        let idx = (gear as usize)
            .saturating_sub(1)
            .min(spec.gear_ratios.len() - 1);
        spec.gear_ratios[idx] * spec.final_drive
    }
}

impl Simulation {
    pub fn add_vehicle(&mut self, spec: VehicleSpec) -> Result<()> {
        spec.validate()?;
        if self.state.vehicles.len() >= MAX_VEHICLES {
            return Err(invalid("maximum 64 vehicles"));
        }
        if self.state.used_vehicle_ids.contains(&spec.id) {
            return Err(invalid("vehicle id already used in this timeline"));
        }
        let Some(chassis) = self.state.entities.get(&spec.chassis_entity) else {
            return Err(missing("vehicle chassis_entity does not exist"));
        };
        if chassis.spec.motion != Motion::Dynamic || chassis.spec.sensor {
            return Err(invalid(
                "vehicle chassis_entity must be a non-sensor dynamic entity",
            ));
        }
        if self
            .state
            .vehicles
            .values()
            .any(|v| v.spec.chassis_entity == spec.chassis_entity)
        {
            return Err(invalid("chassis_entity already has an attached vehicle"));
        }

        let pose = *self.state.bodies[chassis.body].position();
        let chassis_pos = vec3(pose.translation);
        let chassis_rot = Quat::from_array(pose.rotation.to_array());
        let wheels = spec
            .wheels
            .iter()
            .map(|w| {
                let mount_w = chassis_pos + chassis_rot * Vec3::from_array(w.offset);
                let up_w = chassis_rot * Vec3::Y;
                let hub = mount_w - up_w * w.suspension_rest;
                WheelRuntime {
                    prev_compression_m: 0.0,
                    spin_angle: 0.0,
                    angular_velocity: 0.0,
                    state: WheelState {
                        hub_position: hub.to_array(),
                        suspension_length: w.suspension_rest,
                        contact_normal: [0.0, 1.0, 0.0],
                        surface_friction: 0.7,
                        ..Default::default()
                    },
                }
            })
            .collect();

        let id = spec.id;
        let idle = spec.idle_rpm;
        self.state.used_vehicle_ids.insert(id);
        self.state.vehicles.insert(
            id,
            Vehicle {
                spec,
                input: VehicleInput::default(),
                steer_angle: 0.0,
                gear: 1,
                rpm: idle,
                shift_cooldown: 0,
                shift_held: 0,
                abs_active: false,
                tcs_active: false,
                wheels,
            },
        );
        self.bump_render_key(&id.to_le_bytes());
        Ok(())
    }

    pub fn remove_vehicle(&mut self, id: u32) -> Result<()> {
        if self.state.vehicles.remove(&id).is_none() {
            return Err(missing("unknown vehicle id"));
        }
        self.bump_render_key(&id.to_le_bytes());
        Ok(())
    }

    pub fn set_vehicle_input(&mut self, id: u32, input: VehicleInput) -> Result<()> {
        input.validate()?;
        let v = self
            .state
            .vehicles
            .get_mut(&id)
            .ok_or_else(|| missing("unknown vehicle id"))?;
        v.input = input;
        Ok(())
    }

    pub fn set_vehicle_auto_transmission(&mut self, id: u32, auto: bool) -> Result<()> {
        let v = self
            .state
            .vehicles
            .get_mut(&id)
            .ok_or_else(|| missing("unknown vehicle id"))?;
        v.spec.auto_transmission = auto;
        Ok(())
    }

    pub fn vehicle_ids(&self) -> Vec<u32> {
        self.state.vehicles.keys().copied().collect()
    }

    pub fn vehicle(&self, id: u32) -> Result<VehicleState> {
        let v = self
            .state
            .vehicles
            .get(&id)
            .ok_or_else(|| missing("unknown vehicle id"))?;
        let ent = self
            .state
            .entities
            .get(&v.spec.chassis_entity)
            .ok_or_else(|| missing("vehicle chassis missing"))?;
        let body = &self.state.bodies[ent.body];
        let pos = vec3(body.translation());
        let rot = Quat::from_array(body.rotation().to_array());
        let linvel = vec3(body.linvel());
        let angvel = vec3(body.angvel());
        let fwd = rot * Vec3::Z;
        let right = rot * Vec3::X;
        let speed_mps = linvel.length();
        let grounded_wheels = v.wheels.iter().filter(|w| w.state.grounded).count() as u8;
        Ok(VehicleState {
            id: v.spec.id,
            chassis_entity: v.spec.chassis_entity,
            position: pos.to_array(),
            rotation: rot.to_array(),
            linear_velocity: linvel.to_array(),
            angular_velocity: angvel.to_array(),
            speed_mps,
            speed_kmh: speed_mps * 3.6,
            forward_speed: linvel.dot(fwd),
            lateral_speed: linvel.dot(right),
            rpm: v.rpm,
            gear: v.gear,
            steer_angle: v.steer_angle,
            throttle: v.input.throttle,
            brake: v.input.brake,
            handbrake: v.input.handbrake,
            abs_active: v.abs_active,
            tcs_active: v.tcs_active,
            grounded_wheels,
            wheels: v.wheels.iter().map(|w| w.state.clone()).collect(),
        })
    }

    pub fn vehicles(&self) -> Vec<VehicleState> {
        self.state
            .vehicles
            .keys()
            .filter_map(|&id| self.vehicle(id).ok())
            .collect()
    }

    pub fn vehicle_spec(&self, id: u32) -> Result<&VehicleSpec> {
        self.state
            .vehicles
            .get(&id)
            .map(|v| &v.spec)
            .ok_or_else(|| missing("unknown vehicle id"))
    }

    pub(crate) fn step_vehicles(&mut self) {
        if self.state.vehicles.is_empty() {
            return;
        }
        let ids: Vec<u32> = self.state.vehicles.keys().copied().collect();
        for vid in ids {
            self.step_single_vehicle(vid);
        }
    }

    fn step_single_vehicle(&mut self, vid: u32) {
        let Some(v_ro) = self.state.vehicles.get(&vid) else {
            return;
        };
        let chassis_id = v_ro.spec.chassis_entity;
        let Some(chassis_ent) = self.state.entities.get(&chassis_id) else {
            return;
        };
        let chassis_body_handle = chassis_ent.body;
        let chassis_gravity_scale = chassis_ent.spec.gravity_scale;
        let spec = v_ro.spec.clone();
        let input = v_ro.input;
        let mut steer_angle = v_ro.steer_angle;
        let mut gear = v_ro.gear;
        let mut rpm = v_ro.rpm;
        let mut shift_cooldown = v_ro.shift_cooldown.saturating_sub(1);
        let prev_shift_held = v_ro.shift_held;
        let prev_wheels: Vec<(f32, f32, f32)> = v_ro
            .wheels
            .iter()
            .map(|w| (w.prev_compression_m, w.spin_angle, w.angular_velocity))
            .collect();

        let (chassis_pos, chassis_rot, chassis_linvel, chassis_angvel, chassis_mass, world_com) = {
            let b = &self.state.bodies[chassis_body_handle];
            (
                vec3(b.translation()),
                Quat::from_array(b.rotation().to_array()),
                vec3(b.linvel()),
                vec3(b.angvel()),
                b.mass().max(50.0),
                vec3(b.center_of_mass()),
            )
        };

        let chassis_fwd = chassis_rot * Vec3::Z;
        let chassis_right = chassis_rot * Vec3::X;
        let chassis_up = chassis_rot * Vec3::Y;
        let forward_speed = chassis_linvel.dot(chassis_fwd);
        let lateral_speed = chassis_linvel.dot(chassis_right);
        let horiz_speed = forward_speed.hypot(lateral_speed);

        // 1. Speed-sensitive progressive steering with subtle countersteer assist.
        let speed_ratio = horiz_speed / spec.steer_speed_ref.max(1.0);
        let speed_scale = (spec.high_speed_steer_factor
            + (1.0 - spec.high_speed_steer_factor) / (1.0 + speed_ratio * speed_ratio))
            .clamp(spec.high_speed_steer_factor, 1.0);
        let max_steer_now = spec.max_steer_angle * speed_scale;

        let mut target_steer = input.steer * max_steer_now;
        if spec.countersteer_assist > 0.0 && forward_speed > 4.0 && lateral_speed.abs() > 0.8 {
            // Sliding to the right (+lateral) means tail is swinging left -> countersteer right (+).
            let drift_angle = (lateral_speed / forward_speed).atan();
            let assist = (drift_angle * spec.countersteer_assist * 0.65)
                .clamp(-max_steer_now * 0.6, max_steer_now * 0.6);
            target_steer =
                (target_steer + assist).clamp(-spec.max_steer_angle, spec.max_steer_angle);
        }
        let max_delta = spec.steer_speed * DT;
        steer_angle += (target_steer - steer_angle).clamp(-max_delta, max_delta);

        let (wheelbase, track) = wheelbase_and_track(&spec.wheels);
        let wheel_count = spec.wheels.len();

        // 2. Raycast suspension sampling per wheel.
        struct HitSample {
            grounded: bool,
            entity: Option<u32>,
            point: Vec3,
            normal: Vec3,
            mount_w: Vec3,
            hub_w: Vec3,
            length: f32,
            compression_m: f32,
            compression_norm: f32,
            base_load: f32,
            surface_friction: f32,
            support_vel: Vec3,
            steer: f32,
        }

        let mask = QueryMask {
            layers: u32::MAX,
            sensors: false,
            include_player: true,
            exclude: Some(chassis_id),
            motion: None,
        };
        let mut samples = Vec::with_capacity(wheel_count);
        for (i, w) in spec.wheels.iter().enumerate() {
            let mount_w = chassis_pos + chassis_rot * Vec3::from_array(w.offset);
            let cast_len = w.suspension_rest + w.radius;
            let steer = if w.steerable {
                ackermann_angle(steer_angle, w.offset[0], wheelbase, track, spec.ackermann)
            } else {
                0.0
            };
            let hit_opt = self
                .raycast(mount_w, -chassis_up * cast_len, mask)
                .ok()
                .flatten();

            if let Some(hit) = hit_opt {
                let normal = Vec3::from_array(hit.normal).normalize_or_zero();
                let align = normal.dot(chassis_up).max(0.0);
                let length = (hit.distance - w.radius).clamp(0.0, w.suspension_rest);
                let compression_m = (w.suspension_rest - length).max(0.0);
                let prev_comp = prev_wheels[i].0;
                let comp_vel = (compression_m - prev_comp) / DT;
                let damp = if comp_vel >= 0.0 {
                    w.damping_compression
                } else {
                    w.damping_rebound
                };
                // Progressive bump-stop when exceeding nominal travel.
                let min_len = (w.suspension_rest - w.suspension_travel).max(0.0);
                let bump_overshoot = (min_len - length).max(0.0);
                let bump_force = bump_overshoot * w.spring_stiffness * 3.0;
                let raw_force = w.spring_stiffness * compression_m + damp * comp_vel + bump_force;
                let base_load = (raw_force * align).clamp(0.0, w.max_suspension_force);

                let (surface_friction, support_vel) =
                    if let Some(hit_ent) = self.state.entities.get(&hit.entity) {
                        let hit_body = &self.state.bodies[hit_ent.body];
                        let body_vel =
                            vec3(hit_body.velocity_at_point(vector(Vec3::from_array(hit.point))));
                        let conv = if hit_ent.spec.surface_velocity != [0.0; 3] {
                            Quat::from_array(hit_body.rotation().to_array())
                                * Vec3::from_array(hit_ent.spec.surface_velocity)
                        } else {
                            Vec3::ZERO
                        };
                        (hit_ent.spec.friction, body_vel + conv)
                    } else {
                        (0.7, Vec3::ZERO)
                    };

                let hub_w = mount_w - chassis_up * length;
                samples.push(HitSample {
                    grounded: align > 0.15,
                    entity: Some(hit.entity),
                    point: Vec3::from_array(hit.point),
                    normal,
                    mount_w,
                    hub_w,
                    length,
                    compression_m,
                    compression_norm: (compression_m / w.suspension_travel.max(0.01))
                        .clamp(0.0, 1.5),
                    base_load,
                    surface_friction,
                    support_vel,
                    steer,
                });
            } else {
                let hub_w = mount_w - chassis_up * w.suspension_rest;
                samples.push(HitSample {
                    grounded: false,
                    entity: None,
                    point: hub_w - chassis_up * w.radius,
                    normal: chassis_up,
                    mount_w,
                    hub_w,
                    length: w.suspension_rest,
                    compression_m: 0.0,
                    compression_norm: 0.0,
                    base_load: 0.0,
                    surface_friction: 0.7,
                    support_vel: Vec3::ZERO,
                    steer,
                });
            }
        }

        // 3. Anti-roll bar forces per axle pair.
        let mut arb_loads = vec![0.0_f32; wheel_count];
        for (i, w) in spec.wheels.iter().enumerate() {
            if let Some(pair) = w.anti_roll_pair {
                if i < pair && pair < wheel_count {
                    let diff = samples[i].compression_m - samples[pair].compression_m;
                    let limit = w
                        .max_suspension_force
                        .min(spec.wheels[pair].max_suspension_force)
                        * 0.5;
                    let arb = (diff * spec.anti_roll_stiffness).clamp(-limit, limit);
                    if samples[i].grounded {
                        arb_loads[i] += arb;
                    }
                    if samples[pair].grounded {
                        arb_loads[pair] -= arb;
                    }
                }
            }
        }

        // 4. Transmission, RPM & pedal mapping (intuitive auto reverse when stopped).
        let (eff_throttle, eff_brake) = if spec.auto_transmission {
            if gear < 0 {
                // In reverse: brake pedal drives backward, throttle pedal brakes back toward 1st.
                if forward_speed > -0.35 && input.throttle > 0.05 && input.brake < 0.05 {
                    gear = 1;
                    shift_cooldown = SHIFT_COOLDOWN_TICKS;
                    self.emit(Event::VehicleShifted { vehicle: vid, gear });
                    (input.throttle, 0.0)
                } else {
                    (input.brake, input.throttle)
                }
            } else if forward_speed < 0.45
                && input.brake > 0.1
                && input.throttle < 0.05
                && !input.handbrake
            {
                gear = -1;
                shift_cooldown = SHIFT_COOLDOWN_TICKS;
                self.emit(Event::VehicleShifted { vehicle: vid, gear });
                (input.brake, 0.0)
            } else {
                (input.throttle, input.brake)
            }
        } else {
            if input.shift != 0 && input.shift != prev_shift_held {
                let max_g = spec.gear_ratios.len() as i8;
                let new_gear = (gear + input.shift).clamp(-1, max_g);
                if new_gear != gear {
                    gear = new_gear;
                    shift_cooldown = SHIFT_COOLDOWN_TICKS / 2;
                    self.emit(Event::VehicleShifted { vehicle: vid, gear });
                }
            }
            (input.throttle, input.brake)
        };

        let driven_count = spec.wheels.iter().filter(|w| w.driven).count().max(1);
        let avg_driven_omega: f32 = spec
            .wheels
            .iter()
            .enumerate()
            .filter(|(_, w)| w.driven)
            .map(|(i, _)| prev_wheels[i].2)
            .sum::<f32>()
            / driven_count as f32;

        let total_ratio = current_gear_ratio(&spec, gear);
        let clutch_engage = (1.0 - input.clutch).clamp(0.0, 1.0);
        let wheel_coupled_rpm = if total_ratio.abs() > 0.01 {
            (avg_driven_omega * total_ratio * 60.0 / TAU).max(spec.idle_rpm)
        } else {
            spec.idle_rpm
        };
        let target_rpm = if gear == 0 || clutch_engage < 0.1 {
            spec.idle_rpm + eff_throttle * (spec.redline_rpm - spec.idle_rpm) * 0.92
        } else {
            let free_rev = spec.idle_rpm + eff_throttle * (spec.redline_rpm - spec.idle_rpm) * 0.45;
            wheel_coupled_rpm.max(free_rev * (1.0 - 0.5 * clutch_engage))
        };
        rpm = (rpm + (target_rpm - rpm) * (14.0 * DT).min(1.0))
            .clamp(spec.idle_rpm, spec.redline_rpm);

        // Automatic upshift / downshift with hysteresis.
        if spec.auto_transmission && shift_cooldown == 0 && gear > 0 {
            let max_g = spec.gear_ratios.len() as i8;
            if rpm >= spec.shift_up_rpm && gear < max_g && eff_throttle > 0.15 {
                gear += 1;
                shift_cooldown = SHIFT_COOLDOWN_TICKS;
                self.emit(Event::VehicleShifted { vehicle: vid, gear });
            } else if rpm <= spec.shift_down_rpm && gear > 1 {
                gear -= 1;
                shift_cooldown = SHIFT_COOLDOWN_TICKS;
                self.emit(Event::VehicleShifted { vehicle: vid, gear });
            }
        }

        let total_ratio = current_gear_ratio(&spec, gear);
        let crank_torque = if eff_throttle > 0.01 {
            engine_torque_curve(&spec, rpm) * eff_throttle * clutch_engage
        } else if total_ratio.abs() > 0.01 {
            // Engine braking proportional to RPM above idle.
            let over_idle = ((rpm - spec.idle_rpm) / (spec.redline_rpm - spec.idle_rpm).max(1.0))
                .clamp(0.0, 1.0);
            -spec.max_engine_torque * 0.16 * over_idle * clutch_engage
        } else {
            0.0
        };
        let total_drive_torque = crank_torque * total_ratio * DRIVETRAIN_EFFICIENCY;

        // 5. Tire forces & substepped wheel spin integration.
        let eff_g = (self.state.config.gravity * chassis_gravity_scale.abs()).max(1.0);
        let mass_corner = chassis_mass / wheel_count as f32;
        let ref_load = (mass_corner * eff_g).max(500.0);
        let sub_dt = DT / WHEEL_SUBSTEPS as f32;

        let mut chassis_impulses: Vec<(Vec3, Vec3)> = Vec::with_capacity(wheel_count * 2 + 2);
        let mut ground_reactions: Vec<(u32, Vec3, Vec3)> = Vec::new();
        let mut new_wheels = Vec::with_capacity(wheel_count);
        let mut abs_active = false;
        let mut tcs_active = false;

        // Compute LSD speed bias across driven wheels.
        let driven_avg_abs_omega = spec
            .wheels
            .iter()
            .enumerate()
            .filter(|(_, w)| w.driven)
            .map(|(i, _)| prev_wheels[i].2.abs())
            .sum::<f32>()
            / driven_count as f32;

        for (i, w) in spec.wheels.iter().enumerate() {
            let s = &samples[i];
            let (_, mut spin_angle, mut omega) = prev_wheels[i];
            let total_load = (s.base_load + arb_loads[i]).clamp(0.0, w.max_suspension_force * 1.35);

            // Suspension vertical impulse (always applied at mount along surface normal).
            if s.grounded && total_load > 0.0 {
                let susp_imp = s.normal * (total_load * DT);
                chassis_impulses.push((susp_imp, s.mount_w));
                if let Some(hit_id) = s.entity {
                    ground_reactions.push((hit_id, -susp_imp, s.point));
                }
            }

            // Compute wheel forward/right vectors projected onto ground plane.
            let steer_rot = chassis_rot * Quat::from_rotation_y(s.steer);
            let raw_fwd = steer_rot * Vec3::Z;
            let wheel_fwd = (raw_fwd - s.normal * raw_fwd.dot(s.normal))
                .try_normalize()
                .unwrap_or(raw_fwd);
            let wheel_right = s
                .normal
                .cross(wheel_fwd)
                .try_normalize()
                .unwrap_or(steer_rot * Vec3::X);

            // Patch velocity relative to supporting surface.
            let v_body_at_patch = chassis_linvel + chassis_angvel.cross(s.point - world_com);
            let v_patch = v_body_at_patch - s.support_vel;
            let v_long = v_patch.dot(wheel_fwd);
            let v_lat = v_patch.dot(wheel_right);

            // Drive torque share with simple limited-slip differential bias.
            let mut wheel_drive_torque = if w.driven {
                let base = total_drive_torque / driven_count as f32;
                let spin_diff = (driven_avg_abs_omega - omega.abs()).clamp(-20.0, 20.0);
                let lsd_bias = (1.0 + spec.lsd_locking * (spin_diff / 10.0)).clamp(0.25, 1.75);
                base * lsd_bias
            } else {
                0.0
            };

            let mut wheel_brake_torque = spec.max_brake_torque * w.brake_bias * eff_brake;
            let hb_engaged = input.handbrake && w.handbrake;
            if hb_engaged {
                wheel_brake_torque = wheel_brake_torque.max(spec.handbrake_torque);
                wheel_drive_torque *= 0.1;
            }

            let mut sum_f_long = 0.0_f32;
            let mut sum_f_lat = 0.0_f32;
            let mut last_slip_ratio = 0.0_f32;
            let mut last_slip_angle = 0.0_f32;

            if s.grounded && total_load > 1.0 {
                let surface_scale = (s.surface_friction / 0.7).clamp(0.04, 2.5);
                let fz_norm = total_load / ref_load;
                let load_factor = (1.0 - spec.load_sensitivity * (fz_norm - 1.0)).clamp(0.55, 1.25);
                let mut mu_peak = spec.tire_grip * w.grip_scale * surface_scale * load_factor;
                if hb_engaged {
                    // Handbrake lockup breaks static rubber adhesion slightly for crisp drift initiation.
                    mu_peak *= 0.78;
                }
                let f_max = mu_peak * total_load;
                let low_speed_blend = (v_long.abs() / 1.5).clamp(0.0, 1.0);

                for _ in 0..WHEEL_SUBSTEPS {
                    let v_wheel = omega * w.radius;
                    let denom = v_long.abs().max(v_wheel.abs()).max(1.0);
                    let slip_ratio = ((v_wheel - v_long) / denom).clamp(-2.0, 2.0);
                    let slip_angle = (-v_lat / v_long.abs().max(1.5)).atan();
                    last_slip_ratio = slip_ratio;
                    last_slip_angle = slip_angle;

                    // ABS & TCS interventions.
                    let mut sub_brake = wheel_brake_torque;
                    if spec.abs_enabled
                        && eff_brake > 0.1
                        && !hb_engaged
                        && v_long.abs() > 3.0
                        && ((v_long > 0.0 && slip_ratio < -0.15)
                            || (v_long < 0.0 && slip_ratio > 0.15))
                    {
                        sub_brake *= 0.12;
                        abs_active = true;
                    }
                    let mut sub_drive = wheel_drive_torque;
                    if spec.tcs_enabled && eff_throttle > 0.1 && w.driven && slip_ratio.abs() > 0.18
                    {
                        sub_drive *= 0.2;
                        tcs_active = true;
                    }

                    let norm_long = pacejka(
                        slip_ratio,
                        spec.pacejka_b * 1.15,
                        spec.pacejka_c,
                        spec.pacejka_e,
                    );
                    let norm_lat =
                        pacejka(slip_angle, spec.pacejka_b, spec.pacejka_c, spec.pacejka_e);

                    let f_lat_pacejka = norm_lat * f_max;
                    let f_lat_viscous = (-v_lat * mass_corner * 18.0).clamp(-f_max, f_max);
                    let mut f_lat =
                        f_lat_viscous + (f_lat_pacejka - f_lat_viscous) * low_speed_blend;

                    let mut f_long = norm_long * f_max;
                    // Static hill-hold & clean dead-stop damping when braking at near-zero speed.
                    if (sub_brake > 1.0 || hb_engaged)
                        && v_long.abs() < 0.65
                        && sub_drive.abs() < 20.0
                    {
                        let hold = (-v_long * mass_corner * 28.0).clamp(-f_max, f_max);
                        f_long = hold;
                    } else if v_long.abs() > 0.05 {
                        // Rolling resistance opposes velocity.
                        f_long -= v_long.signum() * spec.rolling_resistance * total_load;
                    }

                    // Combined-slip friction circle.
                    let f_mag = f_long.hypot(f_lat);
                    if f_mag > f_max && f_mag > 1e-6 {
                        let scale = f_max / f_mag;
                        f_long *= scale;
                        f_lat *= scale;
                    }

                    sum_f_long += f_long;
                    sum_f_lat += f_lat;

                    // Integrate wheel angular velocity from drive, tire reaction and brake torque.
                    let net_torque = sub_drive - f_long * w.radius;
                    let omega_next = omega + (net_torque / WHEEL_INERTIA) * sub_dt;
                    let brake_delta = (sub_brake / WHEEL_INERTIA) * sub_dt;
                    omega = if omega_next.abs() <= brake_delta {
                        0.0
                    } else {
                        omega_next - omega_next.signum() * brake_delta
                    };
                    omega = omega.clamp(-350.0, 350.0);
                    spin_angle = (spin_angle + omega * sub_dt).rem_euclid(TAU);
                }
            } else {
                // Airborne wheel: spins freely under engine/brake torque with slight bearing drag.
                for _ in 0..WHEEL_SUBSTEPS {
                    let net_torque = wheel_drive_torque - omega * 0.4;
                    let omega_next = omega + (net_torque / WHEEL_INERTIA) * sub_dt;
                    let brake_delta = (wheel_brake_torque / WHEEL_INERTIA) * sub_dt;
                    omega = if omega_next.abs() <= brake_delta {
                        0.0
                    } else {
                        omega_next - omega_next.signum() * brake_delta
                    };
                    omega = omega.clamp(-350.0, 350.0);
                    spin_angle = (spin_angle + omega * sub_dt).rem_euclid(TAU);
                }
            }

            let f_long_avg = sum_f_long / WHEEL_SUBSTEPS as f32;
            let f_lat_avg = sum_f_lat / WHEEL_SUBSTEPS as f32;

            if s.grounded && total_load > 1.0 {
                let tire_force = wheel_fwd * f_long_avg + wheel_right * f_lat_avg;
                // Blend application point height between contact patch and chassis CoM plane.
                let com_proj = s.point + chassis_up * (world_com - s.point).dot(chassis_up);
                let apply_pt = com_proj.lerp(s.point, spec.roll_influence);
                let tire_imp = tire_force * DT;
                chassis_impulses.push((tire_imp, apply_pt));
                if let Some(hit_id) = s.entity {
                    ground_reactions.push((hit_id, -tire_imp, s.point));
                }
            }

            let skid = if s.grounded && (horiz_speed > 1.5 || omega.abs() * w.radius > 2.5) {
                let lat_skid = ((last_slip_angle.abs() - 0.14) / 0.35).clamp(0.0, 1.0);
                let long_skid = ((last_slip_ratio.abs() - 0.18) / 0.45).clamp(0.0, 1.0);
                lat_skid.max(long_skid)
            } else {
                0.0
            };

            new_wheels.push(WheelRuntime {
                prev_compression_m: s.compression_m,
                spin_angle,
                angular_velocity: omega,
                state: WheelState {
                    grounded: s.grounded,
                    contact_entity: s.entity,
                    contact_point: s.point.to_array(),
                    contact_normal: s.normal.to_array(),
                    surface_friction: s.surface_friction,
                    hub_position: s.hub_w.to_array(),
                    suspension_length: s.length,
                    compression: s.compression_norm,
                    steer_angle: s.steer,
                    spin_angle,
                    angular_velocity: omega,
                    load: total_load,
                    slip_ratio: last_slip_ratio,
                    slip_angle: last_slip_angle,
                    longitudinal_force: f_long_avg,
                    lateral_force: f_lat_avg,
                    skid_intensity: skid,
                },
            });
        }

        // 6. Aerodynamic drag & downforce at center of mass.
        let speed = chassis_linvel.length();
        if speed > 0.05 {
            let drag = -chassis_linvel * (speed * spec.drag_coefficient);
            chassis_impulses.push((drag * DT, world_com));
        }
        if forward_speed > 2.0 && spec.downforce_coefficient > 0.0 {
            let downforce =
                -chassis_up * (forward_speed * forward_speed * spec.downforce_coefficient);
            chassis_impulses.push((downforce * DT, world_com));
        }

        // Apply accumulated impulses to chassis & dynamic supporting bodies.
        if let Some(body) = self.state.bodies.get_mut(chassis_body_handle) {
            for (imp, pt) in chassis_impulses {
                if imp.is_finite() && pt.is_finite() && imp.length_squared() > 1e-12 {
                    body.apply_impulse_at_point(vector(imp), vector(pt), true);
                }
            }
        }
        for (hit_id, imp, pt) in ground_reactions {
            if let Some(hit_ent) = self.state.entities.get(&hit_id) {
                if hit_ent.spec.motion == Motion::Dynamic {
                    if let Some(hit_body) = self.state.bodies.get_mut(hit_ent.body) {
                        if imp.is_finite() && pt.is_finite() {
                            hit_body.apply_impulse_at_point(vector(imp), vector(pt), true);
                        }
                    }
                }
            }
        }

        // Commit updated vehicle runtime state.
        if let Some(v_mut) = self.state.vehicles.get_mut(&vid) {
            v_mut.steer_angle = steer_angle;
            v_mut.gear = gear;
            v_mut.rpm = rpm;
            v_mut.shift_cooldown = shift_cooldown;
            v_mut.shift_held = input.shift;
            v_mut.abs_active = abs_active;
            v_mut.tcs_active = tcs_active;
            v_mut.wheels = new_wheels;
        }
    }
}
