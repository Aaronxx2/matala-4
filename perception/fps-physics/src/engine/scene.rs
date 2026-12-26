use super::{invalid, Result};
use crate::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const DT: f32 = 1.0 / 120.0;
pub const MAX_ENTITIES: usize = 8192;
pub const MAX_TRIANGLES: usize = 250_000;
pub const PLAYER_LAYER: u32 = 1 << 31;
fn identity() -> [f32; 4] {
    [0., 0., 0., 1.]
}
fn all() -> u32 {
    u32::MAX
}
fn layer() -> u32 {
    1
}
fn friction() -> f32 {
    0.7
}
fn density() -> f32 {
    200.
}
fn color() -> [f32; 3] {
    [0.45, 0.6, 0.75]
}
fn default_true() -> bool {
    true
}
fn default_one() -> f32 {
    1.0
}
fn default_climb_speed() -> f32 {
    4.5
}

/// All configurable locomotion choices live here; scene loading validates them once.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub radius: f32,
    pub standing_height: f32,
    pub crouching_height: f32,
    pub skin: f32,
    pub speed: f32,
    pub crouch_speed: f32,
    pub ground_acceleration: f32,
    pub air_acceleration: f32,
    pub gravity: f32,
    pub jump_speed: f32,
    pub terminal_speed: f32,
    pub step_height: f32,
    pub step_min_width: f32,
    pub ground_snap: f32,
    pub max_slope_degrees: f32,
    pub mass: f32,
    pub coyote_ticks: u8,
    pub jump_buffer_ticks: u8,
    pub collision_mask: u32,
    pub sensor_range: f32,
    pub sprint_speed: f32,
    pub ground_braking: f32,
    pub air_drag: f32,
    pub crouch_transition_speed: f32,
    pub slide_speed_threshold: f32,
    pub slide_boost: f32,
    pub slide_friction: f32,
    pub dash_speed: f32,
    pub dash_ticks: u16,
    pub dash_cooldown_ticks: u16,
    pub extra_jumps: u8,
    pub wall_jump_enabled: bool,
    pub wall_jump_up_speed: f32,
    pub wall_jump_away_speed: f32,
    pub wall_slide_max_fall: f32,
    pub wall_run_enabled: bool,
    pub wall_run_gravity_scale: f32,
    pub wall_run_min_speed: f32,
    pub ledge_mantle_enabled: bool,
    pub ledge_mantle_min_height: f32,
    pub ledge_mantle_max_height: f32,
    pub grab_range: f32,
    pub grab_distance: f32,
    pub grab_stiffness: f32,
    pub grab_max_mass: f32,
    pub throw_speed: f32,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            radius: 0.3,
            standing_height: 1.8,
            crouching_height: 1.1,
            skin: 0.005,
            speed: 6.,
            crouch_speed: 2.5,
            ground_acceleration: 55.,
            air_acceleration: 12.,
            gravity: 20.,
            jump_speed: 7.,
            terminal_speed: 60.,
            step_height: 0.35,
            step_min_width: 0.2,
            ground_snap: 0.2,
            max_slope_degrees: 45.,
            mass: 80.,
            coyote_ticks: 6,
            jump_buffer_ticks: 8,
            collision_mask: u32::MAX,
            sensor_range: 30.,
            sprint_speed: 9.,
            ground_braking: 65.,
            air_drag: 0.,
            crouch_transition_speed: 8.,
            slide_speed_threshold: 6.5,
            slide_boost: 3.5,
            slide_friction: 1.8,
            dash_speed: 18.,
            dash_ticks: 18,
            dash_cooldown_ticks: 72,
            extra_jumps: 0,
            wall_jump_enabled: false,
            wall_jump_up_speed: 7.5,
            wall_jump_away_speed: 6.5,
            wall_slide_max_fall: 2.5,
            wall_run_enabled: false,
            wall_run_gravity_scale: 0.25,
            wall_run_min_speed: 5.0,
            ledge_mantle_enabled: false,
            ledge_mantle_min_height: 0.36,
            ledge_mantle_max_height: 1.35,
            grab_range: 3.5,
            grab_distance: 2.0,
            grab_stiffness: 18.0,
            grab_max_mass: 200.0,
            throw_speed: 14.0,
        }
    }
}
impl Config {
    pub fn validate(&self) -> Result<()> {
        for (name, value, min, max) in [
            ("radius", self.radius, 0.05, 2.),
            ("standing_height", self.standing_height, 0.2, 5.),
            ("crouching_height", self.crouching_height, 0.1, 5.),
            ("skin", self.skin, 0.0001, 0.05),
            ("speed", self.speed, 0., 50.),
            ("crouch_speed", self.crouch_speed, 0., 50.),
            ("ground_acceleration", self.ground_acceleration, 0., 500.),
            ("air_acceleration", self.air_acceleration, 0., 500.),
            ("gravity", self.gravity, 0.1, 100.),
            ("jump_speed", self.jump_speed, 0., 50.),
            ("terminal_speed", self.terminal_speed, 1., 200.),
            ("step_height", self.step_height, 0., 1.),
            ("step_min_width", self.step_min_width, 0.01, 2.),
            ("ground_snap", self.ground_snap, 0., 1.),
            ("max_slope_degrees", self.max_slope_degrees, 1., 80.),
            ("mass", self.mass, 1., 500.),
            ("sensor_range", self.sensor_range, 0.1, 1000.),
            ("sprint_speed", self.sprint_speed, 0., 50.),
            ("ground_braking", self.ground_braking, 0., 500.),
            ("air_drag", self.air_drag, 0., 30.),
            (
                "crouch_transition_speed",
                self.crouch_transition_speed,
                0.1,
                100.,
            ),
            (
                "slide_speed_threshold",
                self.slide_speed_threshold,
                0.5,
                50.,
            ),
            ("slide_boost", self.slide_boost, 0., 30.),
            ("slide_friction", self.slide_friction, 0., 30.),
            ("dash_speed", self.dash_speed, 1., 100.),
            ("wall_jump_up_speed", self.wall_jump_up_speed, 0., 50.),
            ("wall_jump_away_speed", self.wall_jump_away_speed, 0., 50.),
            ("wall_slide_max_fall", self.wall_slide_max_fall, 0.1, 50.),
            (
                "wall_run_gravity_scale",
                self.wall_run_gravity_scale,
                0.,
                2.,
            ),
            ("wall_run_min_speed", self.wall_run_min_speed, 0.1, 50.),
            (
                "ledge_mantle_min_height",
                self.ledge_mantle_min_height,
                0.05,
                3.,
            ),
            (
                "ledge_mantle_max_height",
                self.ledge_mantle_max_height,
                0.1,
                4.,
            ),
            ("grab_range", self.grab_range, 0.5, 20.),
            ("grab_distance", self.grab_distance, 0.3, 15.),
            ("grab_stiffness", self.grab_stiffness, 1., 100.),
            ("grab_max_mass", self.grab_max_mass, 1., 50_000.),
            ("throw_speed", self.throw_speed, 0., 100.),
        ] {
            if !value.is_finite() || !(min..=max).contains(&value) {
                return Err(invalid(format!("config.{name} outside {min}..={max}")));
            }
        }
        if self.crouching_height < self.radius * 2.
            || self.standing_height < self.crouching_height
            || self.skin >= self.radius * 0.25
        {
            return Err(invalid("capsule dimensions must satisfy 2*radius <= crouching_height <= standing_height; skin < radius/4"));
        }
        if self.coyote_ticks > 60 || self.jump_buffer_ticks > 60 {
            return Err(invalid("jump timers must be <= 60 ticks"));
        }
        if !(1..=600).contains(&self.dash_ticks) || self.dash_cooldown_ticks > 6000 {
            return Err(invalid("invalid dash timer configuration"));
        }
        if self.extra_jumps > 16 {
            return Err(invalid("extra_jumps must be <= 16"));
        }
        if self.ledge_mantle_min_height >= self.ledge_mantle_max_height {
            return Err(invalid(
                "ledge_mantle_min_height must be < ledge_mantle_max_height",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ShapeSpec {
    Compound {
        parts: Vec<Vec<[f32; 3]>>,
    },
    Box {
        half: [f32; 3],
    },
    Sphere {
        radius: f32,
    },
    Capsule {
        radius: f32,
        height: f32,
    },
    Cylinder {
        half_height: f32,
        radius: f32,
    },
    Cone {
        half_height: f32,
        radius: f32,
    },
    Mesh {
        vertices: Vec<[f32; 3]>,
        triangles: Vec<[u32; 3]>,
    },
    Convex {
        vertices: Vec<[f32; 3]>,
    },
}
impl ShapeSpec {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Compound { parts } => {
                if parts.is_empty() || parts.len() > 64 {
                    return Err(invalid("compound requires 1..=64 convex parts"));
                }
                for vertices in parts {
                    Self::Convex {
                        vertices: vertices.clone(),
                    }
                    .validate()?;
                }
            }
            Self::Box { half } => {
                if half
                    .iter()
                    .any(|v| !v.is_finite() || !(0.001..=1000.).contains(v))
                {
                    return Err(invalid("box half extents outside 0.001..=1000"));
                }
            }
            Self::Sphere { radius } => valid_radius(*radius)?,
            Self::Capsule { radius, height } => {
                valid_radius(*radius)?;
                if !height.is_finite() || *height < radius * 2. || *height > 1000. {
                    return Err(invalid("invalid capsule height"));
                }
            }
            Self::Cylinder {
                half_height,
                radius,
            }
            | Self::Cone {
                half_height,
                radius,
            } => {
                valid_radius(*radius)?;
                if !half_height.is_finite() || !(0.001..=1000.).contains(half_height) {
                    return Err(invalid("shape half_height outside 0.001..=1000"));
                }
            }
            Self::Mesh {
                vertices,
                triangles,
            } => {
                if vertices.len() < 3
                    || vertices.len() > MAX_TRIANGLES * 3
                    || triangles.is_empty()
                    || triangles.len() > MAX_TRIANGLES
                {
                    return Err(invalid("mesh size limits exceeded"));
                }
                for &v in vertices {
                    bounded_vec(v, 1000., "mesh vertex")?;
                }
                for t in triangles {
                    if t.iter().any(|&i| i as usize >= vertices.len()) {
                        return Err(invalid("triangle index out of range"));
                    }
                    let a = Vec3::from_array(vertices[t[0] as usize]);
                    let b = Vec3::from_array(vertices[t[1] as usize]);
                    let c = Vec3::from_array(vertices[t[2] as usize]);
                    if (b - a).cross(c - a).length_squared() < 1e-12 {
                        return Err(invalid("degenerate triangle"));
                    }
                }
            }
            Self::Convex { vertices } => {
                if !(4..=256).contains(&vertices.len()) {
                    return Err(invalid("convex hull requires 4..=256 vertices"));
                }
                for &v in vertices {
                    bounded_vec(v, 1000., "convex vertex")?;
                }
                let a = Vec3::from_array(vertices[0]);
                let b = vertices
                    .iter()
                    .map(|&v| Vec3::from_array(v))
                    .max_by(|x, y| {
                        (*x - a)
                            .length_squared()
                            .total_cmp(&(*y - a).length_squared())
                    })
                    .expect("nonempty vertices");
                let normal = vertices
                    .iter()
                    .map(|&v| (b - a).cross(Vec3::from_array(v) - a))
                    .max_by(|x, y| x.length_squared().total_cmp(&y.length_squared()))
                    .expect("nonempty vertices");
                let thickness = vertices
                    .iter()
                    .map(|&v| normal.dot(Vec3::from_array(v) - a).abs())
                    .fold(0f32, f32::max);
                if normal.length_squared() < 1e-12 || thickness / normal.length() < 0.00001 {
                    return Err(invalid("convex hull requires noncoplanar volume"));
                }
            }
        }
        Ok(())
    }
}
fn valid_radius(radius: f32) -> Result<()> {
    if !radius.is_finite() || !(0.001..=1000.).contains(&radius) {
        Err(invalid("shape radius outside 0.001..=1000"))
    } else {
        Ok(())
    }
}
pub(crate) fn bounded_vec(value: [f32; 3], bound: f32, name: &str) -> Result<()> {
    if value.iter().any(|x| !x.is_finite() || x.abs() > bound) {
        return Err(invalid(format!(
            "{name} must be finite and within +/-{bound}"
        )));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Motion {
    #[default]
    Static,
    Dynamic,
    Kinematic,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LinearPath {
    pub end: [f32; 3],
    pub period_ticks: u32,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ZoneEffect {
    Fluid {
        density: f32,
        linear_drag: f32,
        #[serde(default)]
        angular_drag: f32,
        #[serde(default)]
        flow: [f32; 3],
    },
    Gravity {
        gravity: [f32; 3],
    },
    Wind {
        force: [f32; 3],
        #[serde(default)]
        drag: f32,
    },
    BouncePad {
        velocity: [f32; 3],
        #[serde(default = "default_true")]
        preserve_horizontal: bool,
    },
    Climbable {
        #[serde(default = "default_climb_speed")]
        speed: f32,
    },
}

impl ZoneEffect {
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Fluid {
                density,
                linear_drag,
                angular_drag,
                flow,
            } => {
                if !density.is_finite() || !(0.0..=50_000.0).contains(&density) {
                    return Err(invalid("fluid zone density outside 0..=50000"));
                }
                if !linear_drag.is_finite() || !(0.0..=100.0).contains(&linear_drag) {
                    return Err(invalid("fluid zone linear_drag outside 0..=100"));
                }
                if !angular_drag.is_finite() || !(0.0..=100.0).contains(&angular_drag) {
                    return Err(invalid("fluid zone angular_drag outside 0..=100"));
                }
                bounded_vec(flow, 100.0, "zone.flow")?;
            }
            Self::Gravity { gravity } => bounded_vec(gravity, 200.0, "zone.gravity")?,
            Self::Wind { force, drag } => {
                bounded_vec(force, 100_000.0, "zone.force")?;
                if !drag.is_finite() || !(0.0..=100.0).contains(&drag) {
                    return Err(invalid("wind zone drag outside 0..=100"));
                }
            }
            Self::BouncePad { velocity, .. } => bounded_vec(velocity, 200.0, "zone.velocity")?,
            Self::Climbable { speed } => {
                if !speed.is_finite() || !(0.1..=50.0).contains(&speed) {
                    return Err(invalid("climbable zone speed outside 0.1..=50"));
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TextureKind {
    #[default]
    Grid,
    Solid,
    Asphalt,
    Checker,
    Brick,
    Wood,
    Concrete,
    Metal,
    Grass,
    Gravel,
    Ice,
    Water,
    Hazard,
    Curb,
}

impl TextureKind {
    pub fn shader_id(self) -> f32 {
        match self {
            Self::Grid => 0.0,
            Self::Solid => 1.0,
            Self::Asphalt => 2.0,
            Self::Checker => 3.0,
            Self::Brick => 4.0,
            Self::Wood => 5.0,
            Self::Concrete => 6.0,
            Self::Metal => 7.0,
            Self::Grass => 8.0,
            Self::Gravel => 9.0,
            Self::Ice => 10.0,
            Self::Water => 11.0,
            Self::Hazard => 12.0,
            Self::Curb => 13.0,
        }
    }

    pub const ALL_NAMES: &'static [&'static str] = &[
        "grid", "solid", "asphalt", "checker", "brick", "wood", "concrete", "metal", "grass",
        "gravel", "ice", "water", "hazard", "curb",
    ];
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct EntitySpec {
    pub id: u32,
    pub shape: ShapeSpec,
    #[serde(default)]
    pub position: [f32; 3],
    #[serde(default = "identity")]
    pub rotation: [f32; 4],
    #[serde(default)]
    pub motion: Motion,
    #[serde(default)]
    pub path: Option<LinearPath>,
    #[serde(default)]
    pub path_ease: bool,
    #[serde(default)]
    pub linear_velocity: [f32; 3],
    #[serde(default)]
    pub angular_velocity: [f32; 3],
    #[serde(default = "friction")]
    pub friction: f32,
    #[serde(default)]
    pub restitution: f32,
    #[serde(default = "density")]
    pub density: f32,
    #[serde(default)]
    pub linear_damping: f32,
    #[serde(default)]
    pub angular_damping: f32,
    #[serde(default = "default_one")]
    pub gravity_scale: f32,
    #[serde(default)]
    pub lock_rotations: bool,
    #[serde(default)]
    pub lock_translations: bool,
    #[serde(default = "default_true")]
    pub ccd: bool,
    #[serde(default)]
    pub surface_velocity: [f32; 3],
    #[serde(default)]
    pub zone: Option<ZoneEffect>,
    #[serde(default)]
    pub break_impulse: Option<f32>,
    #[serde(default = "layer")]
    pub layers: u32,
    #[serde(default = "all")]
    pub collides_with: u32,
    #[serde(default)]
    pub sensor: bool,
    #[serde(default = "color")]
    pub color: [f32; 3],
    #[serde(default)]
    pub texture: TextureKind,
    #[serde(default = "default_one")]
    pub texture_scale: f32,
}
impl EntitySpec {
    pub fn cuboid(id: u32, position: [f32; 3], half: [f32; 3]) -> Self {
        Self {
            id,
            position,
            shape: ShapeSpec::Box { half },
            rotation: identity(),
            motion: Motion::Static,
            path: None,
            path_ease: false,
            linear_velocity: [0.; 3],
            angular_velocity: [0.; 3],
            friction: friction(),
            restitution: 0.,
            density: density(),
            linear_damping: 0.,
            angular_damping: 0.,
            gravity_scale: 1.,
            lock_rotations: false,
            lock_translations: false,
            ccd: true,
            surface_velocity: [0.; 3],
            zone: None,
            break_impulse: None,
            layers: 1,
            collides_with: all(),
            sensor: false,
            color: color(),
            texture: TextureKind::Grid,
            texture_scale: 1.,
        }
    }
    pub fn mesh(id: u32, vertices: Vec<[f32; 3]>, triangles: Vec<[u32; 3]>) -> Self {
        Self {
            shape: ShapeSpec::Mesh {
                vertices,
                triangles,
            },
            ..Self::cuboid(id, [0.; 3], [1.; 3])
        }
    }
    pub fn validate(&self) -> Result<()> {
        if self.id == 0 {
            return Err(invalid("entity 0 is reserved for the player"));
        }
        self.shape.validate()?;
        if matches!(self.shape, ShapeSpec::Mesh { .. }) && self.motion == Motion::Dynamic {
            return Err(invalid(
                "dynamic meshes require convex decomposition; use a convex hull",
            ));
        }
        bounded_vec(self.position, 10_000., "position")?;
        bounded_vec(self.linear_velocity, 200., "linear_velocity")?;
        bounded_vec(self.angular_velocity, 20., "angular_velocity")?;
        let q = glam::Quat::from_array(self.rotation);
        if !q.is_finite() || (q.length_squared() - 1.).abs() > 0.001 {
            return Err(invalid("rotation must be a normalized xyzw quaternion"));
        }
        for (name, v, min, max) in [
            ("friction", self.friction, 0., 5.),
            ("restitution", self.restitution, 0., 1.),
            ("density", self.density, 0.01, 100_000.),
            ("linear_damping", self.linear_damping, 0., 100.),
            ("angular_damping", self.angular_damping, 0., 100.),
            ("gravity_scale", self.gravity_scale, -20., 20.),
            ("texture_scale", self.texture_scale, 0.05, 100.),
        ] {
            if !v.is_finite() || !(min..=max).contains(&v) {
                return Err(invalid(format!("invalid {name}")));
            }
        }
        bounded_vec(self.surface_velocity, 50., "surface_velocity")?;
        if let Some(zone) = &self.zone {
            zone.validate()?;
            if !self.sensor {
                return Err(invalid("zone entities must have sensor = true"));
            }
        }
        if let Some(break_impulse) = self.break_impulse {
            if !break_impulse.is_finite() || break_impulse <= 0. {
                return Err(invalid("break_impulse must be finite and positive"));
            }
        }
        if self
            .color
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err(invalid("color channels must be in 0..=1"));
        }
        if self.motion == Motion::Static
            && (self.linear_velocity != [0.; 3] || self.angular_velocity != [0.; 3])
        {
            return Err(invalid("static bodies cannot have velocity"));
        }
        if let Some(path) = self.path {
            bounded_vec(path.end, 10_000., "path.end")?;
            if self.motion != Motion::Kinematic
                || self.linear_velocity != [0.; 3]
                || !(2..=1_000_000).contains(&path.period_ticks)
                || !path.period_ticks.is_multiple_of(2)
            {
                return Err(invalid("path requires kinematic motion, zero manual linear velocity, and an even period_ticks in 2..=1000000"));
            }
            let dist = (Vec3::from_array(path.end) - Vec3::from_array(self.position)).length();
            let half_period_secs = path.period_ticks as f32 * 0.5 * DT;
            let peak_factor = if self.path_ease {
                std::f32::consts::FRAC_PI_2
            } else {
                1.0
            };
            if (dist / half_period_secs) * peak_factor > 50. {
                return Err(invalid("path speed exceeds 50 m/s"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Scene {
    pub config: Config,
    pub spawn: [f32; 3],
    pub entities: Vec<EntitySpec>,
    pub actors: Vec<super::actors::ActorSpec>,
    pub joints: Vec<super::joints::JointSpec>,
    pub vehicles: Vec<super::vehicles::VehicleSpec>,
}
impl Scene {
    pub fn flat() -> Self {
        Self {
            spawn: [0., 0.02, 0.],
            entities: vec![EntitySpec::cuboid(1, [0., -1., 0.], [100., 1., 100.])],
            ..Default::default()
        }
    }
    pub fn validate(&self) -> Result<()> {
        self.config.validate()?;
        bounded_vec(self.spawn, 10_000., "spawn")?;
        if self.entities.len() > MAX_ENTITIES {
            return Err(invalid("maximum 8192 entities"));
        }
        let mut entity_ids = BTreeSet::new();
        let mut total = 0;
        for e in &self.entities {
            e.validate()?;
            if !entity_ids.insert(e.id) {
                return Err(invalid("duplicate entity id"));
            }
            if let ShapeSpec::Mesh { triangles, .. } = &e.shape {
                total += triangles.len();
            }
        }
        let mut joint_ids = BTreeSet::new();
        if self.joints.len() > super::joints::MAX_JOINTS {
            return Err(invalid("maximum 512 joints"));
        }
        for j in &self.joints {
            j.validate()?;
            if !joint_ids.insert(j.id) {
                return Err(invalid("duplicate joint id"));
            }
            if !entity_ids.contains(&j.entity1) || !entity_ids.contains(&j.entity2) {
                return Err(invalid("joint references unknown entity id"));
            }
        }
        let mut vehicle_ids = BTreeSet::new();
        let mut chassis_used = BTreeSet::new();
        if self.vehicles.len() > super::vehicles::MAX_VEHICLES {
            return Err(invalid("maximum 64 vehicles"));
        }
        for v in &self.vehicles {
            v.validate()?;
            if !vehicle_ids.insert(v.id) {
                return Err(invalid("duplicate vehicle id"));
            }
            let Some(chassis) = self.entities.iter().find(|e| e.id == v.chassis_entity) else {
                return Err(invalid("vehicle references unknown chassis_entity"));
            };
            if chassis.motion != Motion::Dynamic || chassis.sensor {
                return Err(invalid(
                    "vehicle chassis_entity must be a non-sensor dynamic entity",
                ));
            }
            if !chassis_used.insert(v.chassis_entity) {
                return Err(invalid("duplicate vehicle on same chassis_entity"));
            }
        }
        let mut ids = entity_ids;
        if self.actors.len() >= super::actors::MAX_ACTORS {
            return Err(invalid("maximum 64 actors including primary"));
        }
        for actor in &self.actors {
            actor.validate()?;
            if !ids.insert(actor.id) {
                return Err(invalid("actor/body IDs must be unique"));
            }
        }
        if total > MAX_TRIANGLES {
            return Err(invalid("maximum 250000 scene triangles"));
        }
        Ok(())
    }
}
