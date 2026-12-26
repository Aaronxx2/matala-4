//! High-level declarative map builder for both AI agents and the graphical editor.
//! Compiles human/AI-friendly `MapBlueprint` JSON (ground-anchored dimensions,
//! degrees, named colors/materials/textures, roads, ramps, cars, buildings) into
//! a fully validated deterministic `Scene`.
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{Quat, Vec3};

use super::{
    actors::ActorSpec,
    demo::car_chassis_shape,
    invalid,
    scene::{
        bounded_vec, Config, EntitySpec, LinearPath, Motion, Scene, ShapeSpec, TextureKind,
        ZoneEffect, MAX_ENTITIES,
    },
    vehicles::{VehicleSpec, MAX_VEHICLES},
    Result,
};

const MAX_BLUEPRINT_ELEMENTS: usize = 512;

fn default_true() -> bool {
    true
}
fn default_one() -> f32 {
    1.0
}
fn default_ground_size() -> [f32; 2] {
    [220.0, 220.0]
}
fn default_wall_height() -> f32 {
    2.8
}
fn default_road_width() -> f32 {
    12.0
}
fn default_road_thickness() -> f32 {
    0.24
}
fn default_barrier_height() -> f32 {
    1.25
}
fn default_wall_thickness() -> f32 {
    0.4
}
fn default_step_height() -> f32 {
    0.25
}
fn default_step_depth() -> f32 {
    0.6
}
fn default_block_size() -> [f32; 3] {
    [1.4, 0.85, 0.6]
}
fn default_slalom_zigzag() -> f32 {
    2.0
}
fn default_bump_width() -> f32 {
    5.5
}
fn default_bump_height() -> f32 {
    0.14
}
fn default_map_name() -> String {
    "custom-map".into()
}
fn default_spawn() -> [f32; 3] {
    [0.0, 0.02, -8.0]
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum ColorValue {
    Rgb([f32; 3]),
    Named(String),
}

impl ColorValue {
    pub fn resolve(&self) -> Result<[f32; 3]> {
        match self {
            Self::Rgb(c) => {
                if c.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v)) {
                    return Err(invalid("color RGB values must be in 0..=1"));
                }
                Ok(*c)
            }
            Self::Named(raw) => parse_color_name(raw),
        }
    }
}

fn parse_color_name(raw: &str) -> Result<[f32; 3]> {
    let s = raw.trim().to_ascii_lowercase();
    if let Some(hex) = s.strip_prefix('#') {
        if hex.len() == 6 {
            let r = u8::from_str_radix(&hex[0..2], 16).map_err(|_| invalid("invalid hex color"))?;
            let g = u8::from_str_radix(&hex[2..4], 16).map_err(|_| invalid("invalid hex color"))?;
            let b = u8::from_str_radix(&hex[4..6], 16).map_err(|_| invalid("invalid hex color"))?;
            return Ok([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]);
        }
        if hex.len() == 3 {
            let dig = |idx: usize| -> Result<f32> {
                let v = u8::from_str_radix(&hex[idx..idx + 1], 16)
                    .map_err(|_| invalid("invalid hex color"))?;
                Ok((v * 17) as f32 / 255.0)
            };
            return Ok([dig(0)?, dig(1)?, dig(2)?]);
        }
        return Err(invalid("hex color must be #rgb or #rrggbb"));
    }
    let rgb = match s.as_str() {
        "red" => [0.88, 0.20, 0.18],
        "crimson" => [0.72, 0.12, 0.18],
        "orange" => [0.95, 0.48, 0.12],
        "amber" => [0.92, 0.68, 0.16],
        "yellow" => [0.95, 0.86, 0.20],
        "lime" => [0.48, 0.86, 0.22],
        "green" => [0.20, 0.68, 0.30],
        "emerald" => [0.14, 0.66, 0.52],
        "teal" => [0.16, 0.58, 0.66],
        "cyan" => [0.22, 0.82, 0.94],
        "sky" => [0.42, 0.72, 0.96],
        "blue" => [0.18, 0.44, 0.90],
        "indigo" => [0.34, 0.32, 0.84],
        "purple" => [0.56, 0.34, 0.82],
        "pink" => [0.90, 0.36, 0.62],
        "white" => [0.92, 0.93, 0.95],
        "silver" => [0.72, 0.75, 0.78],
        "gray" | "grey" => [0.45, 0.48, 0.52],
        "slate" => [0.22, 0.27, 0.34],
        "black" => [0.10, 0.11, 0.13],
        "asphalt" => [0.16, 0.17, 0.19],
        "concrete" => [0.50, 0.52, 0.55],
        "brick" => [0.74, 0.28, 0.22],
        "wood" => [0.68, 0.48, 0.28],
        "dirt" | "gravel" => [0.48, 0.36, 0.24],
        "sand" => [0.82, 0.74, 0.52],
        "grass" => [0.24, 0.48, 0.22],
        "ice" => [0.64, 0.86, 0.96],
        "water" => [0.14, 0.56, 0.88],
        "gold" => [0.92, 0.76, 0.22],
        "metal" => [0.48, 0.54, 0.60],
        _ => return Err(invalid(format!("unknown color name '{raw}'"))),
    };
    Ok(rgb)
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MaterialPreset {
    #[default]
    Concrete,
    Asphalt,
    Brick,
    Wood,
    Metal,
    Grass,
    Gravel,
    Ice,
    Rubber,
    Glass,
    Bouncy,
    Paint,
}

struct ResolvedMaterial {
    friction: f32,
    restitution: f32,
    density: f32,
    texture: TextureKind,
    color: [f32; 3],
}

impl MaterialPreset {
    fn resolve(self) -> ResolvedMaterial {
        match self {
            Self::Asphalt => ResolvedMaterial {
                friction: 0.78,
                restitution: 0.02,
                density: 2200.0,
                texture: TextureKind::Asphalt,
                color: [0.16, 0.17, 0.19],
            },
            Self::Concrete => ResolvedMaterial {
                friction: 0.72,
                restitution: 0.05,
                density: 2400.0,
                texture: TextureKind::Concrete,
                color: [0.50, 0.52, 0.55],
            },
            Self::Brick => ResolvedMaterial {
                friction: 0.75,
                restitution: 0.04,
                density: 120.0,
                texture: TextureKind::Brick,
                color: [0.76, 0.30, 0.22],
            },
            Self::Wood => ResolvedMaterial {
                friction: 0.62,
                restitution: 0.10,
                density: 180.0,
                texture: TextureKind::Wood,
                color: [0.72, 0.52, 0.30],
            },
            Self::Metal => ResolvedMaterial {
                friction: 0.55,
                restitution: 0.12,
                density: 500.0,
                texture: TextureKind::Metal,
                color: [0.52, 0.58, 0.64],
            },
            Self::Grass => ResolvedMaterial {
                friction: 0.52,
                restitution: 0.02,
                density: 1200.0,
                texture: TextureKind::Grass,
                color: [0.24, 0.48, 0.22],
            },
            Self::Gravel => ResolvedMaterial {
                friction: 0.42,
                restitution: 0.02,
                density: 1600.0,
                texture: TextureKind::Gravel,
                color: [0.48, 0.36, 0.24],
            },
            Self::Ice => ResolvedMaterial {
                friction: 0.05,
                restitution: 0.04,
                density: 900.0,
                texture: TextureKind::Ice,
                color: [0.64, 0.86, 0.96],
            },
            Self::Rubber => ResolvedMaterial {
                friction: 1.15,
                restitution: 0.45,
                density: 250.0,
                texture: TextureKind::Solid,
                color: [0.16, 0.17, 0.20],
            },
            Self::Glass => ResolvedMaterial {
                friction: 0.35,
                restitution: 0.10,
                density: 140.0,
                texture: TextureKind::Ice,
                color: [0.72, 0.88, 0.94],
            },
            Self::Bouncy => ResolvedMaterial {
                friction: 0.85,
                restitution: 0.92,
                density: 200.0,
                texture: TextureKind::Hazard,
                color: [0.94, 0.74, 0.16],
            },
            Self::Paint => ResolvedMaterial {
                friction: 0.70,
                restitution: 0.08,
                density: 200.0,
                texture: TextureKind::Solid,
                color: [0.85, 0.24, 0.22],
            },
        }
    }

    pub const ALL_NAMES: &'static [&'static str] = &[
        "asphalt", "concrete", "brick", "wood", "metal", "grass", "gravel", "ice", "rubber",
        "glass", "bouncy", "paint",
    ];
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MapMode {
    #[default]
    Driving,
    Fps,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CarPreset {
    #[default]
    SportsRwd,
    RallyAwd,
    DriftCar,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct MapGround {
    #[serde(default = "default_ground_size")]
    pub size: [f32; 2],
    pub material: Option<MaterialPreset>,
    pub color: Option<ColorValue>,
    pub texture: Option<TextureKind>,
    #[serde(default = "default_one")]
    pub texture_scale: f32,
    pub friction: Option<f32>,
    #[serde(default = "default_true")]
    pub walls: bool,
    #[serde(default = "default_wall_height")]
    pub wall_height: f32,
    pub wall_color: Option<ColorValue>,
    pub wall_texture: Option<TextureKind>,
}

impl Default for MapGround {
    fn default() -> Self {
        Self {
            size: default_ground_size(),
            material: Some(MaterialPreset::Asphalt),
            color: None,
            texture: None,
            texture_scale: 0.6,
            friction: None,
            walls: true,
            wall_height: default_wall_height(),
            wall_color: None,
            wall_texture: Some(TextureKind::Concrete),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum MapElement {
    Box {
        #[serde(default)]
        label: Option<String>,
        position: [f32; 3],
        size: [f32; 3],
        #[serde(default)]
        yaw_deg: f32,
        #[serde(default)]
        pitch_deg: f32,
        #[serde(default)]
        roll_deg: f32,
        #[serde(default)]
        motion: Motion,
        #[serde(default)]
        material: Option<MaterialPreset>,
        #[serde(default)]
        color: Option<ColorValue>,
        #[serde(default)]
        texture: Option<TextureKind>,
        #[serde(default = "default_one")]
        texture_scale: f32,
        #[serde(default)]
        friction: Option<f32>,
        #[serde(default)]
        restitution: Option<f32>,
        #[serde(default)]
        density: Option<f32>,
        #[serde(default)]
        break_impulse: Option<f32>,
        #[serde(default)]
        surface_velocity: [f32; 3],
        #[serde(default)]
        path_end: Option<[f32; 3]>,
        #[serde(default)]
        path_period_ticks: Option<u32>,
        #[serde(default)]
        path_ease: bool,
    },
    Ramp {
        #[serde(default)]
        label: Option<String>,
        position: [f32; 3],
        width: f32,
        height: f32,
        length: f32,
        #[serde(default)]
        yaw_deg: f32,
        #[serde(default)]
        material: Option<MaterialPreset>,
        #[serde(default)]
        color: Option<ColorValue>,
        #[serde(default)]
        texture: Option<TextureKind>,
        #[serde(default = "default_one")]
        texture_scale: f32,
        #[serde(default)]
        friction: Option<f32>,
    },
    Cylinder {
        #[serde(default)]
        label: Option<String>,
        position: [f32; 3],
        radius: f32,
        height: f32,
        #[serde(default)]
        yaw_deg: f32,
        #[serde(default)]
        motion: Motion,
        #[serde(default)]
        material: Option<MaterialPreset>,
        #[serde(default)]
        color: Option<ColorValue>,
        #[serde(default)]
        texture: Option<TextureKind>,
        #[serde(default = "default_one")]
        texture_scale: f32,
        #[serde(default)]
        break_impulse: Option<f32>,
    },
    Cone {
        #[serde(default)]
        label: Option<String>,
        position: [f32; 3],
        radius: f32,
        height: f32,
        #[serde(default)]
        motion: Motion,
        #[serde(default)]
        material: Option<MaterialPreset>,
        #[serde(default)]
        color: Option<ColorValue>,
        #[serde(default)]
        texture: Option<TextureKind>,
        #[serde(default = "default_one")]
        texture_scale: f32,
    },
    Sphere {
        #[serde(default)]
        label: Option<String>,
        position: [f32; 3],
        radius: f32,
        #[serde(default)]
        motion: Motion,
        #[serde(default)]
        material: Option<MaterialPreset>,
        #[serde(default)]
        color: Option<ColorValue>,
        #[serde(default)]
        texture: Option<TextureKind>,
        #[serde(default = "default_one")]
        texture_scale: f32,
        #[serde(default)]
        break_impulse: Option<f32>,
    },
    Road {
        #[serde(default)]
        label: Option<String>,
        points: Vec<[f32; 3]>,
        #[serde(default)]
        closed: bool,
        #[serde(default = "default_road_width")]
        width: f32,
        #[serde(default = "default_road_thickness")]
        thickness: f32,
        #[serde(default = "default_true")]
        curbs: bool,
        #[serde(default)]
        barriers: bool,
        #[serde(default = "default_barrier_height")]
        barrier_height: f32,
        #[serde(default)]
        material: Option<MaterialPreset>,
        #[serde(default)]
        color: Option<ColorValue>,
        #[serde(default)]
        texture: Option<TextureKind>,
        #[serde(default = "default_one")]
        texture_scale: f32,
        #[serde(default)]
        friction: Option<f32>,
    },
    Stairs {
        #[serde(default)]
        label: Option<String>,
        position: [f32; 3],
        #[serde(default)]
        yaw_deg: f32,
        width: f32,
        steps: u32,
        #[serde(default = "default_step_height")]
        step_height: f32,
        #[serde(default = "default_step_depth")]
        step_depth: f32,
        #[serde(default)]
        material: Option<MaterialPreset>,
        #[serde(default)]
        color: Option<ColorValue>,
        #[serde(default)]
        texture: Option<TextureKind>,
        #[serde(default = "default_one")]
        texture_scale: f32,
    },
    Building {
        #[serde(default)]
        label: Option<String>,
        position: [f32; 3],
        size: [f32; 3],
        #[serde(default)]
        yaw_deg: f32,
        #[serde(default = "default_wall_thickness")]
        wall_thickness: f32,
        #[serde(default = "default_true")]
        roof: bool,
        #[serde(default)]
        door_width: f32,
        #[serde(default)]
        material: Option<MaterialPreset>,
        #[serde(default)]
        color: Option<ColorValue>,
        #[serde(default)]
        texture: Option<TextureKind>,
        #[serde(default = "default_one")]
        texture_scale: f32,
    },
    WallStack {
        #[serde(default)]
        label: Option<String>,
        position: [f32; 3],
        #[serde(default)]
        yaw_deg: f32,
        rows: u32,
        cols: u32,
        #[serde(default = "default_block_size")]
        block_size: [f32; 3],
        #[serde(default = "default_true")]
        dynamic: bool,
        #[serde(default)]
        break_impulse: Option<f32>,
        #[serde(default)]
        material: Option<MaterialPreset>,
        #[serde(default)]
        color: Option<ColorValue>,
        #[serde(default)]
        texture: Option<TextureKind>,
        #[serde(default = "default_one")]
        texture_scale: f32,
    },
    Zone {
        #[serde(default)]
        label: Option<String>,
        position: [f32; 3],
        size: [f32; 3],
        #[serde(default)]
        yaw_deg: f32,
        effect: ZoneEffect,
        #[serde(default)]
        color: Option<ColorValue>,
        #[serde(default)]
        texture: Option<TextureKind>,
        #[serde(default = "default_one")]
        texture_scale: f32,
    },
    Car {
        #[serde(default)]
        label: Option<String>,
        #[serde(default)]
        preset: CarPreset,
        position: [f32; 3],
        #[serde(default)]
        yaw_deg: f32,
        #[serde(default)]
        color: Option<ColorValue>,
        #[serde(default)]
        spoiler: bool,
        #[serde(default = "default_true")]
        auto_transmission: bool,
    },
    Slalom {
        #[serde(default)]
        label: Option<String>,
        start: [f32; 3],
        end: [f32; 3],
        count: u32,
        #[serde(default = "default_slalom_zigzag")]
        zigzag: f32,
        #[serde(default)]
        color: Option<ColorValue>,
    },
    BumpStrip {
        #[serde(default)]
        label: Option<String>,
        start: [f32; 3],
        end: [f32; 3],
        count: u32,
        #[serde(default = "default_bump_width")]
        width: f32,
        #[serde(default = "default_bump_height")]
        height: f32,
        #[serde(default)]
        staggered: bool,
        #[serde(default)]
        color: Option<ColorValue>,
        #[serde(default)]
        texture: Option<TextureKind>,
    },
    Actor {
        #[serde(default)]
        label: Option<String>,
        position: [f32; 3],
        #[serde(default)]
        yaw_deg: f32,
        #[serde(default)]
        color: Option<ColorValue>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct MapBlueprint {
    #[serde(default = "default_map_name")]
    pub name: String,
    #[serde(default)]
    pub mode: MapMode,
    #[serde(default)]
    pub gravity: Option<f32>,
    #[serde(default = "default_spawn")]
    pub spawn: [f32; 3],
    #[serde(default)]
    pub ground: MapGround,
    #[serde(default)]
    pub elements: Vec<MapElement>,
}

impl Default for MapBlueprint {
    fn default() -> Self {
        Self {
            name: default_map_name(),
            mode: MapMode::Driving,
            gravity: None,
            spawn: default_spawn(),
            ground: MapGround::default(),
            elements: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct MapCompileSummary {
    pub name: String,
    pub entities: usize,
    pub vehicles: usize,
    pub actors: usize,
    pub triangles: usize,
}

struct IdGen {
    next_entity: u32,
    next_vehicle: u32,
    next_actor: u32,
}
impl IdGen {
    fn new() -> Self {
        Self {
            next_entity: 1,
            next_vehicle: 1,
            next_actor: 50_000,
        }
    }
    fn entity(&mut self) -> u32 {
        let id = self.next_entity;
        self.next_entity += 1;
        id
    }
    fn vehicle(&mut self) -> u32 {
        let id = self.next_vehicle;
        self.next_vehicle += 1;
        id
    }
    fn actor(&mut self) -> u32 {
        let id = self.next_actor;
        self.next_actor += 1;
        id
    }
}

fn check_positive(name: &str, v: f32, min: f32, max: f32) -> Result<()> {
    if !v.is_finite() || !(min..=max).contains(&v) {
        return Err(invalid(format!("{name} outside {min}..={max}")));
    }
    Ok(())
}

fn euler_quat(yaw_deg: f32, pitch_deg: f32, roll_deg: f32) -> Result<[f32; 4]> {
    for (n, v) in [
        ("yaw_deg", yaw_deg),
        ("pitch_deg", pitch_deg),
        ("roll_deg", roll_deg),
    ] {
        if !v.is_finite() || v.abs() > 3600.0 {
            return Err(invalid(format!("invalid {n}")));
        }
    }
    let q = Quat::from_rotation_y(yaw_deg.to_radians())
        * Quat::from_rotation_x(pitch_deg.to_radians())
        * Quat::from_rotation_z(roll_deg.to_radians());
    Ok(q.normalize().to_array())
}

fn resolve_style(
    material: Option<MaterialPreset>,
    color: Option<&ColorValue>,
    texture: Option<TextureKind>,
    friction: Option<f32>,
    restitution: Option<f32>,
    density: Option<f32>,
    default_mat: MaterialPreset,
) -> Result<(f32, f32, f32, TextureKind, [f32; 3])> {
    let base = material.unwrap_or(default_mat).resolve();
    let final_color = match color {
        Some(c) => c.resolve()?,
        None => base.color,
    };
    let final_tex = texture.unwrap_or(base.texture);
    Ok((
        friction.unwrap_or(base.friction),
        restitution.unwrap_or(base.restitution),
        density.unwrap_or(base.density),
        final_tex,
        final_color,
    ))
}

impl MapBlueprint {
    pub fn compile(&self) -> Result<(Scene, MapCompileSummary)> {
        if self.elements.len() > MAX_BLUEPRINT_ELEMENTS {
            return Err(invalid(format!(
                "blueprint exceeds {MAX_BLUEPRINT_ELEMENTS} elements"
            )));
        }
        bounded_vec(self.spawn, 10_000.0, "spawn")?;
        check_positive("ground.size[0]", self.ground.size[0], 4.0, 2000.0)?;
        check_positive("ground.size[1]", self.ground.size[1], 4.0, 2000.0)?;
        check_positive("ground.wall_height", self.ground.wall_height, 0.2, 50.0)?;

        let mut config = Config::default();
        match self.mode {
            MapMode::Driving => {
                config.gravity = self.gravity.unwrap_or(9.81);
                config.extra_jumps = 1;
            }
            MapMode::Fps => {
                config.gravity = self.gravity.unwrap_or(20.0);
                config.extra_jumps = 1;
                config.wall_jump_enabled = true;
                config.wall_run_enabled = true;
                config.ledge_mantle_enabled = true;
            }
        }
        config.validate()?;

        let mut ids = IdGen::new();
        let mut scene = Scene {
            config,
            spawn: self.spawn,
            entities: Vec::new(),
            actors: Vec::new(),
            joints: Vec::new(),
            vehicles: Vec::new(),
        };

        // Ground slab (top at y = 0)
        let default_ground_mat = match self.mode {
            MapMode::Driving => MaterialPreset::Asphalt,
            MapMode::Fps => MaterialPreset::Concrete,
        };
        let (g_fric, g_rest, g_dens, g_tex, g_col) = resolve_style(
            self.ground.material,
            self.ground.color.as_ref(),
            self.ground.texture,
            self.ground.friction,
            None,
            None,
            default_ground_mat,
        )?;
        let gx = self.ground.size[0] * 0.5;
        let gz = self.ground.size[1] * 0.5;
        let mut floor = EntitySpec::cuboid(ids.entity(), [0.0, -1.0, 0.0], [gx, 1.0, gz]);
        floor.friction = g_fric;
        floor.restitution = g_rest;
        floor.density = g_dens;
        floor.color = g_col;
        floor.texture = g_tex;
        floor.texture_scale = self.ground.texture_scale;
        scene.entities.push(floor);

        if self.ground.walls {
            let wh = self.ground.wall_height * 0.5;
            let wall_col = match &self.ground.wall_color {
                Some(c) => c.resolve()?,
                None => [0.46, 0.48, 0.52],
            };
            let wall_tex = self.ground.wall_texture.unwrap_or(TextureKind::Concrete);
            for (pos, half) in [
                ([-gx, wh, 0.0], [0.5, wh, gz]),
                ([gx, wh, 0.0], [0.5, wh, gz]),
                ([0.0, wh, gz], [gx, wh, 0.5]),
                ([0.0, wh, -gz], [gx, wh, 0.5]),
            ] {
                let mut w = EntitySpec::cuboid(ids.entity(), pos, half);
                w.color = wall_col;
                w.texture = wall_tex;
                scene.entities.push(w);
            }
        }

        let scene_gravity = scene.config.gravity;
        for element in &self.elements {
            compile_element(element, scene_gravity, &mut ids, &mut scene)?;
            if scene.entities.len() > MAX_ENTITIES {
                return Err(invalid("compiled map exceeds 8192 entities"));
            }
            if scene.vehicles.len() > MAX_VEHICLES {
                return Err(invalid("compiled map exceeds 64 vehicles"));
            }
        }

        scene.validate()?;
        let triangles = scene
            .entities
            .iter()
            .map(|e| match &e.shape {
                ShapeSpec::Mesh { triangles, .. } => triangles.len(),
                _ => 0,
            })
            .sum();
        let summary = MapCompileSummary {
            name: self.name.clone(),
            entities: scene.entities.len(),
            vehicles: scene.vehicles.len(),
            actors: scene.actors.len() + 1,
            triangles,
        };
        Ok((scene, summary))
    }

    /// Ready-to-drive closed drift & speed circuit built entirely with `MapBlueprint`.
    pub fn starter_circuit() -> Self {
        Self {
            name: "circuit-drift".into(),
            mode: MapMode::Driving,
            gravity: Some(9.81),
            spawn: [-8.0, 0.02, -46.0],
            ground: MapGround {
                size: [280.0, 280.0],
                material: Some(MaterialPreset::Grass),
                color: Some(ColorValue::Named("grass".into())),
                texture: Some(TextureKind::Grass),
                texture_scale: 0.45,
                friction: Some(0.55),
                walls: true,
                wall_height: 2.6,
                wall_color: Some(ColorValue::Named("concrete".into())),
                wall_texture: Some(TextureKind::Concrete),
            },
            elements: vec![
                // Closed asphalt racing circuit with curbs and outer barriers
                MapElement::Road {
                    label: Some("Circuit principal".into()),
                    points: vec![
                        [0.0, 0.08, -60.0],
                        [0.0, 0.08, 40.0],
                        [24.0, 0.08, 72.0],
                        [68.0, 0.08, 72.0],
                        [92.0, 0.08, 42.0],
                        [92.0, 0.08, -12.0],
                        [66.0, 0.08, -36.0],
                        [46.0, 0.08, -64.0],
                        [18.0, 0.08, -76.0],
                    ],
                    closed: true,
                    width: 15.0,
                    thickness: 0.16,
                    curbs: true,
                    barriers: true,
                    barrier_height: 1.1,
                    material: Some(MaterialPreset::Asphalt),
                    color: None,
                    texture: Some(TextureKind::Asphalt),
                    texture_scale: 0.7,
                    friction: Some(0.80),
                },
                // Three cars on the start straight
                MapElement::Car {
                    label: Some("Coupe RWD".into()),
                    preset: CarPreset::SportsRwd,
                    position: [0.0, 0.10, -45.0],
                    yaw_deg: 0.0,
                    color: Some(ColorValue::Named("red".into())),
                    spoiler: false,
                    auto_transmission: true,
                },
                MapElement::Car {
                    label: Some("Rallye AWD".into()),
                    preset: CarPreset::RallyAwd,
                    position: [4.2, 0.10, -51.0],
                    yaw_deg: 0.0,
                    color: Some(ColorValue::Named("blue".into())),
                    spoiler: false,
                    auto_transmission: true,
                },
                MapElement::Car {
                    label: Some("Drift Spec".into()),
                    preset: CarPreset::DriftCar,
                    position: [-4.2, 0.10, -51.0],
                    yaw_deg: 0.0,
                    color: Some(ColorValue::Named("orange".into())),
                    spoiler: true,
                    auto_transmission: true,
                },
                // Infield ice drift skidpad
                MapElement::Box {
                    label: Some("Skidpad glace".into()),
                    position: [46.0, 0.0, 18.0],
                    size: [34.0, 0.12, 34.0],
                    yaw_deg: 0.0,
                    pitch_deg: 0.0,
                    roll_deg: 0.0,
                    motion: Motion::Static,
                    material: Some(MaterialPreset::Ice),
                    color: None,
                    texture: Some(TextureKind::Ice),
                    texture_scale: 0.5,
                    friction: Some(0.07),
                    restitution: None,
                    density: None,
                    break_impulse: None,
                    surface_velocity: [0.0; 3],
                    path_end: None,
                    path_period_ticks: None,
                    path_ease: false,
                },
                MapElement::Cylinder {
                    label: Some("Pylone skidpad".into()),
                    position: [46.0, 0.12, 18.0],
                    radius: 1.5,
                    height: 2.2,
                    yaw_deg: 0.0,
                    motion: Motion::Static,
                    material: Some(MaterialPreset::Paint),
                    color: Some(ColorValue::Named("amber".into())),
                    texture: Some(TextureKind::Hazard),
                    texture_scale: 1.0,
                    break_impulse: None,
                },
                // Grandstand / Pit building beside start straight
                MapElement::Building {
                    label: Some("Stand Pit".into()),
                    position: [-20.0, 0.0, -34.0],
                    size: [10.0, 5.2, 22.0],
                    yaw_deg: 90.0,
                    wall_thickness: 0.45,
                    roof: true,
                    door_width: 6.0,
                    material: Some(MaterialPreset::Concrete),
                    color: Some(ColorValue::Named("white".into())),
                    texture: Some(TextureKind::Concrete),
                    texture_scale: 0.6,
                },
                // Stunt jump ramp inside infield
                MapElement::Ramp {
                    label: Some("Rampe saut".into()),
                    position: [36.0, 0.0, -14.0],
                    width: 8.0,
                    height: 2.6,
                    length: 14.0,
                    yaw_deg: 0.0,
                    material: Some(MaterialPreset::Wood),
                    color: Some(ColorValue::Named("amber".into())),
                    texture: Some(TextureKind::Checker),
                    texture_scale: 0.5,
                    friction: Some(0.8),
                },
                // Slalom cones on inner apron
                MapElement::Slalom {
                    label: Some("Slalom cones".into()),
                    start: [-36.0, 0.0, -10.0],
                    end: [-36.0, 0.0, 52.0],
                    count: 7,
                    zigzag: 2.4,
                    color: Some(ColorValue::Named("orange".into())),
                },
                // Suspension bump strip
                MapElement::BumpStrip {
                    label: Some("Test suspensions".into()),
                    start: [-52.0, 0.0, -10.0],
                    end: [-52.0, 0.0, 42.0],
                    count: 9,
                    width: 6.5,
                    height: 0.14,
                    staggered: true,
                    color: Some(ColorValue::Named("yellow".into())),
                    texture: Some(TextureKind::Hazard),
                },
                // Breakable brick wall
                MapElement::WallStack {
                    label: Some("Mur destructible".into()),
                    position: [-24.0, 0.0, 54.0],
                    yaw_deg: 0.0,
                    rows: 3,
                    cols: 5,
                    block_size: [1.5, 0.9, 0.6],
                    dynamic: true,
                    break_impulse: Some(150.0),
                    material: Some(MaterialPreset::Brick),
                    color: None,
                    texture: Some(TextureKind::Brick),
                    texture_scale: 1.0,
                },
            ],
        }
    }

    /// Mixed stunt park & FPS playground built with `MapBlueprint`.
    pub fn starter_stunt_park() -> Self {
        Self {
            name: "stunt-park".into(),
            mode: MapMode::Driving,
            gravity: Some(9.81),
            spawn: [-6.0, 0.02, -16.0],
            ground: MapGround {
                size: [220.0, 220.0],
                material: Some(MaterialPreset::Asphalt),
                color: Some(ColorValue::Named("asphalt".into())),
                texture: Some(TextureKind::Asphalt),
                texture_scale: 0.6,
                friction: Some(0.78),
                walls: true,
                wall_height: 3.0,
                wall_color: Some(ColorValue::Named("slate".into())),
                wall_texture: Some(TextureKind::Concrete),
            },
            elements: vec![
                MapElement::Car {
                    label: Some("Rallye AWD".into()),
                    preset: CarPreset::RallyAwd,
                    position: [0.0, 0.0, -14.0],
                    yaw_deg: 0.0,
                    color: Some(ColorValue::Named("cyan".into())),
                    spoiler: true,
                    auto_transmission: true,
                },
                MapElement::Car {
                    label: Some("Coupe RWD".into()),
                    preset: CarPreset::SportsRwd,
                    position: [5.5, 0.0, -14.0],
                    yaw_deg: 0.0,
                    color: Some(ColorValue::Named("crimson".into())),
                    spoiler: false,
                    auto_transmission: true,
                },
                MapElement::Ramp {
                    label: Some("Mega rampe".into()),
                    position: [0.0, 0.0, 20.0],
                    width: 10.0,
                    height: 4.0,
                    length: 18.0,
                    yaw_deg: 0.0,
                    material: Some(MaterialPreset::Metal),
                    color: Some(ColorValue::Named("teal".into())),
                    texture: Some(TextureKind::Checker),
                    texture_scale: 0.5,
                    friction: Some(0.85),
                },
                MapElement::Box {
                    label: Some("Plateforme atterrissage".into()),
                    position: [0.0, 0.0, 52.0],
                    size: [14.0, 3.2, 22.0],
                    yaw_deg: 0.0,
                    pitch_deg: 0.0,
                    roll_deg: 0.0,
                    motion: Motion::Static,
                    material: Some(MaterialPreset::Concrete),
                    color: Some(ColorValue::Named("concrete".into())),
                    texture: Some(TextureKind::Concrete),
                    texture_scale: 0.6,
                    friction: None,
                    restitution: None,
                    density: None,
                    break_impulse: None,
                    surface_velocity: [0.0; 3],
                    path_end: None,
                    path_period_ticks: None,
                    path_ease: false,
                },
                MapElement::Ramp {
                    label: Some("Descente".into()),
                    position: [0.0, 0.0, 71.0],
                    width: 12.0,
                    height: 3.2,
                    length: 16.0,
                    yaw_deg: 180.0,
                    material: Some(MaterialPreset::Asphalt),
                    color: Some(ColorValue::Named("asphalt".into())),
                    texture: Some(TextureKind::Asphalt),
                    texture_scale: 0.6,
                    friction: None,
                },
                MapElement::WallStack {
                    label: Some("Cible briques".into()),
                    position: [0.0, 3.2, 54.0],
                    yaw_deg: 0.0,
                    rows: 3,
                    cols: 5,
                    block_size: [1.5, 0.9, 0.6],
                    dynamic: true,
                    break_impulse: Some(140.0),
                    material: Some(MaterialPreset::Brick),
                    color: Some(ColorValue::Named("brick".into())),
                    texture: Some(TextureKind::Brick),
                    texture_scale: 1.0,
                },
                MapElement::Zone {
                    label: Some("Bassin eau".into()),
                    position: [-26.0, 0.0, 12.0],
                    size: [14.0, 1.2, 24.0],
                    yaw_deg: 0.0,
                    effect: ZoneEffect::Fluid {
                        density: 1000.0,
                        linear_drag: 2.5,
                        angular_drag: 1.8,
                        flow: [0.0, 0.0, 0.0],
                    },
                    color: Some(ColorValue::Named("water".into())),
                    texture: Some(TextureKind::Water),
                    texture_scale: 0.6,
                },
                MapElement::Zone {
                    label: Some("Zone basse gravite".into()),
                    position: [26.0, 0.0, 12.0],
                    size: [14.0, 8.0, 14.0],
                    yaw_deg: 0.0,
                    effect: ZoneEffect::Gravity {
                        gravity: [0.0, -2.5, 0.0],
                    },
                    color: Some(ColorValue::Named("purple".into())),
                    texture: Some(TextureKind::Grid),
                    texture_scale: 0.5,
                },
                MapElement::Stairs {
                    label: Some("Escalier tour".into()),
                    position: [-14.0, 0.0, 42.0],
                    yaw_deg: 0.0,
                    width: 4.0,
                    steps: 12,
                    step_height: 0.27,
                    step_depth: 0.65,
                    material: Some(MaterialPreset::Metal),
                    color: Some(ColorValue::Named("sky".into())),
                    texture: Some(TextureKind::Metal),
                    texture_scale: 1.0,
                },
            ],
        }
    }
}

fn compile_element(
    element: &MapElement,
    scene_gravity: f32,
    ids: &mut IdGen,
    scene: &mut Scene,
) -> Result<()> {
    match element {
        MapElement::Box {
            position,
            size,
            yaw_deg,
            pitch_deg,
            roll_deg,
            motion,
            material,
            color,
            texture,
            texture_scale,
            friction,
            restitution,
            density,
            break_impulse,
            surface_velocity,
            path_end,
            path_period_ticks,
            path_ease,
            ..
        } => {
            bounded_vec(*position, 10_000.0, "box.position")?;
            for (n, v) in [("w", size[0]), ("h", size[1]), ("d", size[2])] {
                check_positive(n, v, 0.02, 2000.0)?;
            }
            let (fric, rest, dens, tex, col) = resolve_style(
                *material,
                color.as_ref(),
                *texture,
                *friction,
                *restitution,
                *density,
                MaterialPreset::Concrete,
            )?;
            let half = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5];
            let rot = euler_quat(*yaw_deg, *pitch_deg, *roll_deg)?;
            let q = Quat::from_array(rot);
            let center = Vec3::from_array(*position) + q * Vec3::new(0.0, half[1], 0.0);
            let mut e = EntitySpec::cuboid(ids.entity(), center.to_array(), half);
            e.rotation = rot;
            e.motion = *motion;
            e.friction = fric;
            e.restitution = rest;
            e.density = dens;
            e.color = col;
            e.texture = tex;
            e.texture_scale = *texture_scale;
            e.break_impulse = *break_impulse;
            e.surface_velocity = *surface_velocity;
            if let Some(end_base) = path_end {
                let end_center = Vec3::from_array(*end_base) + q * Vec3::new(0.0, half[1], 0.0);
                e.motion = Motion::Kinematic;
                e.path = Some(LinearPath {
                    end: end_center.to_array(),
                    period_ticks: path_period_ticks.unwrap_or(480),
                });
                e.path_ease = *path_ease;
            }
            scene.entities.push(e);
        }
        MapElement::Ramp {
            position,
            width,
            height,
            length,
            yaw_deg,
            material,
            color,
            texture,
            texture_scale,
            friction,
            ..
        } => {
            bounded_vec(*position, 10_000.0, "ramp.position")?;
            check_positive("ramp.width", *width, 0.2, 500.0)?;
            check_positive("ramp.height", *height, 0.05, 200.0)?;
            check_positive("ramp.length", *length, 0.2, 500.0)?;
            let (fric, rest, dens, tex, col) = resolve_style(
                *material,
                color.as_ref(),
                *texture,
                *friction,
                None,
                None,
                MaterialPreset::Concrete,
            )?;
            let hw = width * 0.5;
            let hl = length * 0.5;
            let local = [
                Vec3::new(-hw, 0.0, -hl),
                Vec3::new(hw, 0.0, -hl),
                Vec3::new(-hw, 0.0, hl),
                Vec3::new(hw, 0.0, hl),
                Vec3::new(-hw, *height, hl),
                Vec3::new(hw, *height, hl),
            ];
            let base = Vec3::from_array(*position);
            let q = Quat::from_rotation_y(yaw_deg.to_radians());
            let vertices: Vec<[f32; 3]> =
                local.iter().map(|&p| (base + q * p).to_array()).collect();
            let triangles = vec![
                [0, 4, 1],
                [1, 4, 5],
                [0, 2, 4],
                [1, 5, 3],
                [2, 3, 5],
                [2, 5, 4],
                [0, 1, 2],
                [1, 3, 2],
            ];
            let mut e = EntitySpec::mesh(ids.entity(), vertices, triangles);
            e.friction = fric;
            e.restitution = rest;
            e.density = dens;
            e.color = col;
            e.texture = tex;
            e.texture_scale = *texture_scale;
            scene.entities.push(e);
        }
        MapElement::Cylinder {
            position,
            radius,
            height,
            yaw_deg,
            motion,
            material,
            color,
            texture,
            texture_scale,
            break_impulse,
            ..
        } => {
            bounded_vec(*position, 10_000.0, "cylinder.position")?;
            check_positive("cylinder.radius", *radius, 0.05, 200.0)?;
            check_positive("cylinder.height", *height, 0.05, 200.0)?;
            let (fric, rest, dens, tex, col) = resolve_style(
                *material,
                color.as_ref(),
                *texture,
                None,
                None,
                None,
                MaterialPreset::Metal,
            )?;
            let hh = height * 0.5;
            let mut e = EntitySpec::cuboid(
                ids.entity(),
                [position[0], position[1] + hh, position[2]],
                [*radius, hh, *radius],
            );
            e.shape = ShapeSpec::Cylinder {
                half_height: hh,
                radius: *radius,
            };
            e.rotation = euler_quat(*yaw_deg, 0.0, 0.0)?;
            e.motion = *motion;
            e.friction = fric;
            e.restitution = rest;
            e.density = dens;
            e.color = col;
            e.texture = tex;
            e.texture_scale = *texture_scale;
            e.break_impulse = *break_impulse;
            scene.entities.push(e);
        }
        MapElement::Cone {
            position,
            radius,
            height,
            motion,
            material,
            color,
            texture,
            texture_scale,
            ..
        } => {
            bounded_vec(*position, 10_000.0, "cone.position")?;
            check_positive("cone.radius", *radius, 0.05, 100.0)?;
            check_positive("cone.height", *height, 0.05, 100.0)?;
            let (fric, rest, dens, tex, col) = resolve_style(
                *material,
                color.as_ref(),
                *texture,
                None,
                None,
                None,
                MaterialPreset::Paint,
            )?;
            let hh = height * 0.5;
            let mut e = EntitySpec::cuboid(
                ids.entity(),
                [position[0], position[1] + hh, position[2]],
                [*radius, hh, *radius],
            );
            e.shape = ShapeSpec::Cone {
                half_height: hh,
                radius: *radius,
            };
            e.motion = *motion;
            e.friction = fric;
            e.restitution = rest;
            e.density = dens;
            e.color = col;
            e.texture = tex;
            e.texture_scale = *texture_scale;
            scene.entities.push(e);
        }
        MapElement::Sphere {
            position,
            radius,
            motion,
            material,
            color,
            texture,
            texture_scale,
            break_impulse,
            ..
        } => {
            bounded_vec(*position, 10_000.0, "sphere.position")?;
            check_positive("sphere.radius", *radius, 0.05, 100.0)?;
            let (fric, rest, dens, tex, col) = resolve_style(
                *material,
                color.as_ref(),
                *texture,
                None,
                None,
                None,
                MaterialPreset::Rubber,
            )?;
            let mut e = EntitySpec::cuboid(
                ids.entity(),
                [position[0], position[1] + *radius, position[2]],
                [*radius; 3],
            );
            e.shape = ShapeSpec::Sphere { radius: *radius };
            e.motion = *motion;
            e.friction = fric;
            e.restitution = rest;
            e.density = dens;
            e.color = col;
            e.texture = tex;
            e.texture_scale = *texture_scale;
            e.break_impulse = *break_impulse;
            scene.entities.push(e);
        }
        MapElement::Road {
            points,
            closed,
            width,
            thickness,
            curbs,
            barriers,
            barrier_height,
            material,
            color,
            texture,
            texture_scale,
            friction,
            ..
        } => {
            if !(2..=128).contains(&points.len()) {
                return Err(invalid("road requires 2..=128 waypoints"));
            }
            if *closed && points.len() < 3 {
                return Err(invalid("closed road requires at least 3 waypoints"));
            }
            check_positive("road.width", *width, 2.0, 100.0)?;
            check_positive("road.thickness", *thickness, 0.04, 10.0)?;
            check_positive("road.barrier_height", *barrier_height, 0.2, 20.0)?;
            for &p in points {
                bounded_vec(p, 10_000.0, "road.point")?;
            }
            let (fric, rest, dens, tex, col) = resolve_style(
                *material,
                color.as_ref(),
                *texture,
                *friction,
                None,
                None,
                MaterialPreset::Asphalt,
            )?;
            let seg_count = if *closed {
                points.len()
            } else {
                points.len() - 1
            };
            let ht = thickness * 0.5;
            for i in 0..seg_count {
                let a = Vec3::from_array(points[i]);
                let b = Vec3::from_array(points[(i + 1) % points.len()]);
                let d = b - a;
                let len = d.length();
                if len < 0.2 {
                    return Err(invalid("road segment too short (< 0.2 m)"));
                }
                let mid = (a + b) * 0.5;
                let horiz = d.x.hypot(d.z).max(1e-4);
                let yaw = d.x.atan2(d.z);
                // Positive pitch around +X dips +Z downward, so upward slope (+d.y) uses -atan2.
                let pitch = -(d.y.atan2(horiz));
                let q = (Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch)).normalize();
                let seg_len = len + width * 0.26;
                let slab_center = mid - q * Vec3::new(0.0, ht, 0.0);
                let mut slab = EntitySpec::cuboid(
                    ids.entity(),
                    slab_center.to_array(),
                    [width * 0.5, ht, seg_len * 0.5],
                );
                slab.rotation = q.to_array();
                slab.friction = fric;
                slab.restitution = rest;
                slab.density = dens;
                slab.color = col;
                slab.texture = tex;
                slab.texture_scale = *texture_scale;
                scene.entities.push(slab);

                if *curbs {
                    let curb_w = 0.85;
                    let curb_h = 0.05;
                    for side in [-1.0_f32, 1.0_f32] {
                        let offset =
                            q * Vec3::new(side * (width * 0.5 + curb_w * 0.45), curb_h * 0.5, 0.0);
                        let mut curb = EntitySpec::cuboid(
                            ids.entity(),
                            (mid + offset).to_array(),
                            [curb_w * 0.5, curb_h * 0.5, len * 0.5],
                        );
                        curb.rotation = q.to_array();
                        curb.friction = 0.85;
                        curb.color = [0.88, 0.16, 0.16];
                        curb.texture = TextureKind::Curb;
                        scene.entities.push(curb);
                    }
                }
                if *barriers {
                    let bw = 0.45;
                    let bh = barrier_height * 0.5;
                    let extra_lat = if *curbs { 1.15 } else { 0.35 };
                    for side in [-1.0_f32, 1.0_f32] {
                        let offset = q * Vec3::new(side * (width * 0.5 + extra_lat), bh, 0.0);
                        let mut wall = EntitySpec::cuboid(
                            ids.entity(),
                            (mid + offset).to_array(),
                            [bw * 0.5, bh, len * 0.5],
                        );
                        wall.rotation = q.to_array();
                        wall.friction = 0.5;
                        wall.color = [0.56, 0.58, 0.62];
                        wall.texture = TextureKind::Concrete;
                        scene.entities.push(wall);
                    }
                }
            }
        }
        MapElement::Stairs {
            position,
            yaw_deg,
            width,
            steps,
            step_height,
            step_depth,
            material,
            color,
            texture,
            texture_scale,
            ..
        } => {
            bounded_vec(*position, 10_000.0, "stairs.position")?;
            if !(1..=64).contains(steps) {
                return Err(invalid("stairs.steps must be in 1..=64"));
            }
            check_positive("stairs.width", *width, 0.3, 100.0)?;
            check_positive("stairs.step_height", *step_height, 0.05, 1.5)?;
            check_positive("stairs.step_depth", *step_depth, 0.15, 5.0)?;
            let (fric, rest, dens, tex, col) = resolve_style(
                *material,
                color.as_ref(),
                *texture,
                None,
                None,
                None,
                MaterialPreset::Concrete,
            )?;
            let base = Vec3::from_array(*position);
            let q = Quat::from_rotation_y(yaw_deg.to_radians());
            let rot = q.to_array();
            for i in 0..*steps {
                let h = (i + 1) as f32 * step_height;
                let local = Vec3::new(0.0, h * 0.5, (i as f32 + 0.5) * step_depth);
                let mut e = EntitySpec::cuboid(
                    ids.entity(),
                    (base + q * local).to_array(),
                    [width * 0.5, h * 0.5, step_depth * 0.5],
                );
                e.rotation = rot;
                e.friction = fric;
                e.restitution = rest;
                e.density = dens;
                e.color = col;
                e.texture = tex;
                e.texture_scale = *texture_scale;
                scene.entities.push(e);
            }
        }
        MapElement::Building {
            position,
            size,
            yaw_deg,
            wall_thickness,
            roof,
            door_width,
            material,
            color,
            texture,
            texture_scale,
            ..
        } => {
            bounded_vec(*position, 10_000.0, "building.position")?;
            for (n, v) in [("w", size[0]), ("h", size[1]), ("d", size[2])] {
                check_positive(n, v, 1.5, 200.0)?;
            }
            check_positive("building.wall_thickness", *wall_thickness, 0.1, 4.0)?;
            let (fric, rest, dens, tex, col) = resolve_style(
                *material,
                color.as_ref(),
                *texture,
                None,
                None,
                None,
                MaterialPreset::Concrete,
            )?;
            let base = Vec3::from_array(*position);
            let q = Quat::from_rotation_y(yaw_deg.to_radians());
            let rot = q.to_array();
            let hw = size[0] * 0.5;
            let hh = size[1] * 0.5;
            let hd = size[2] * 0.5;
            let wt = *wall_thickness;
            let mut push_part = |local: Vec3, half: [f32; 3]| {
                let mut e = EntitySpec::cuboid(ids.entity(), (base + q * local).to_array(), half);
                e.rotation = rot;
                e.friction = fric;
                e.restitution = rest;
                e.density = dens;
                e.color = col;
                e.texture = tex;
                e.texture_scale = *texture_scale;
                scene.entities.push(e);
            };
            // Left, Right, Back walls
            push_part(Vec3::new(-hw + wt * 0.5, hh, 0.0), [wt * 0.5, hh, hd]);
            push_part(Vec3::new(hw - wt * 0.5, hh, 0.0), [wt * 0.5, hh, hd]);
            push_part(Vec3::new(0.0, hh, hd - wt * 0.5), [hw, hh, wt * 0.5]);
            // Front wall (split for doorway if door_width > 0)
            let clamped_door = door_width.clamp(0.0, (size[0] - wt * 2.5).max(0.0));
            if clamped_door > 0.2 {
                let side_w = (size[0] - clamped_door) * 0.5;
                push_part(
                    Vec3::new(-hw + side_w * 0.5, hh, -hd + wt * 0.5),
                    [side_w * 0.5, hh, wt * 0.5],
                );
                push_part(
                    Vec3::new(hw - side_w * 0.5, hh, -hd + wt * 0.5),
                    [side_w * 0.5, hh, wt * 0.5],
                );
            } else {
                push_part(Vec3::new(0.0, hh, -hd + wt * 0.5), [hw, hh, wt * 0.5]);
            }
            if *roof {
                push_part(Vec3::new(0.0, size[1] + wt * 0.5, 0.0), [hw, wt * 0.5, hd]);
            }
        }
        MapElement::WallStack {
            position,
            yaw_deg,
            rows,
            cols,
            block_size,
            dynamic,
            break_impulse,
            material,
            color,
            texture,
            texture_scale,
            ..
        } => {
            bounded_vec(*position, 10_000.0, "wall_stack.position")?;
            if !(1..=12).contains(rows) || !(1..=20).contains(cols) {
                return Err(invalid("wall_stack rows in 1..=12, cols in 1..=20"));
            }
            for (n, v) in [
                ("w", block_size[0]),
                ("h", block_size[1]),
                ("d", block_size[2]),
            ] {
                check_positive(n, v, 0.1, 20.0)?;
            }
            let (fric, rest, dens, tex, col) = resolve_style(
                *material,
                color.as_ref(),
                *texture,
                None,
                None,
                None,
                MaterialPreset::Brick,
            )?;
            let base = Vec3::from_array(*position);
            let q = Quat::from_rotation_y(yaw_deg.to_radians());
            let rot = q.to_array();
            let gap = 0.04;
            let total_w = *cols as f32 * (block_size[0] + gap) - gap;
            for r in 0..*rows {
                for c in 0..*cols {
                    let lx = -total_w * 0.5 + (c as f32 + 0.5) * (block_size[0] + gap);
                    let ly = (r as f32 + 0.5) * (block_size[1] + 0.02);
                    let mut e = EntitySpec::cuboid(
                        ids.entity(),
                        (base + q * Vec3::new(lx, ly, 0.0)).to_array(),
                        [
                            block_size[0] * 0.5,
                            block_size[1] * 0.5,
                            block_size[2] * 0.5,
                        ],
                    );
                    e.rotation = rot;
                    e.motion = if *dynamic {
                        Motion::Dynamic
                    } else {
                        Motion::Static
                    };
                    e.friction = fric;
                    e.restitution = rest;
                    e.density = dens;
                    e.break_impulse = *break_impulse;
                    e.color = col;
                    e.texture = tex;
                    e.texture_scale = *texture_scale;
                    scene.entities.push(e);
                }
            }
        }
        MapElement::Zone {
            position,
            size,
            yaw_deg,
            effect,
            color,
            texture,
            texture_scale,
            ..
        } => {
            bounded_vec(*position, 10_000.0, "zone.position")?;
            for (n, v) in [("w", size[0]), ("h", size[1]), ("d", size[2])] {
                check_positive(n, v, 0.1, 500.0)?;
            }
            effect.validate()?;
            let default_col = match effect {
                ZoneEffect::Fluid { .. } => [0.14, 0.56, 0.88],
                ZoneEffect::Gravity { .. } => [0.64, 0.32, 0.94],
                ZoneEffect::Wind { .. } => [0.24, 0.86, 0.68],
                ZoneEffect::BouncePad { .. } => [0.42, 0.90, 0.24],
                ZoneEffect::Climbable { .. } => [0.92, 0.62, 0.18],
            };
            let final_col = match color {
                Some(c) => c.resolve()?,
                None => default_col,
            };
            let half = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5];
            let mut e = EntitySpec::cuboid(
                ids.entity(),
                [position[0], position[1] + half[1], position[2]],
                half,
            );
            e.rotation = euler_quat(*yaw_deg, 0.0, 0.0)?;
            e.sensor = true;
            e.zone = Some(*effect);
            e.color = final_col;
            e.texture = texture.unwrap_or(TextureKind::Water);
            e.texture_scale = *texture_scale;
            scene.entities.push(e);
        }
        MapElement::Car {
            preset,
            position,
            yaw_deg,
            color,
            spoiler,
            auto_transmission,
            ..
        } => {
            bounded_vec(*position, 10_000.0, "car.position")?;
            let (default_col, density, ride_y) = match preset {
                CarPreset::SportsRwd => ([0.88, 0.18, 0.16], 275.0, 0.72),
                CarPreset::RallyAwd => ([0.16, 0.42, 0.90], 290.0, 0.80),
                CarPreset::DriftCar => ([0.95, 0.48, 0.10], 265.0, 0.72),
            };
            let final_col = match color {
                Some(c) => c.resolve()?,
                None => default_col,
            };
            let chassis_id = ids.entity();
            let mut car = EntitySpec::cuboid(
                chassis_id,
                [position[0], position[1] + ride_y, position[2]],
                [0.9, 0.35, 2.15],
            );
            car.shape = car_chassis_shape(*spoiler || matches!(preset, CarPreset::DriftCar));
            car.rotation = euler_quat(*yaw_deg, 0.0, 0.0)?;
            car.motion = Motion::Dynamic;
            car.density = density;
            car.friction = 0.35;
            car.restitution = 0.05;
            car.linear_damping = 0.02;
            car.angular_damping = 0.15;
            // Keep realistic 1G car suspension even inside a high-gravity FPS scene.
            car.gravity_scale = (9.81 / scene_gravity.max(0.5)).clamp(0.1, 10.0);
            car.color = final_col;
            car.texture = TextureKind::Solid;
            scene.entities.push(car);

            let vid = ids.vehicle();
            let mut vspec = match preset {
                CarPreset::SportsRwd => VehicleSpec::sports_rwd(vid, chassis_id),
                CarPreset::RallyAwd => VehicleSpec::rally_awd(vid, chassis_id),
                CarPreset::DriftCar => VehicleSpec::drift_car(vid, chassis_id),
            };
            vspec.auto_transmission = *auto_transmission;
            scene.vehicles.push(vspec);
        }
        MapElement::Slalom {
            start,
            end,
            count,
            zigzag,
            color,
            ..
        } => {
            bounded_vec(*start, 10_000.0, "slalom.start")?;
            bounded_vec(*end, 10_000.0, "slalom.end")?;
            if !(2..=40).contains(count) {
                return Err(invalid("slalom.count must be in 2..=40"));
            }
            let a = Vec3::from_array(*start);
            let b = Vec3::from_array(*end);
            let dir = (b - a).with_y(0.0).normalize_or_zero();
            let right = Vec3::Y.cross(dir).normalize_or_zero();
            let col = match color {
                Some(c) => c.resolve()?,
                None => [0.98, 0.42, 0.08],
            };
            for i in 0..*count {
                let t = i as f32 / (*count - 1) as f32;
                let side = if i % 2 == 0 { -1.0 } else { 1.0 };
                let p = a.lerp(b, t) + right * (*zigzag * side);
                let mut cone =
                    EntitySpec::cuboid(ids.entity(), [p.x, p.y + 0.38, p.z], [0.24, 0.38, 0.24]);
                cone.shape = ShapeSpec::Cone {
                    half_height: 0.38,
                    radius: 0.24,
                };
                cone.motion = Motion::Dynamic;
                cone.density = 35.0;
                cone.friction = 0.6;
                cone.color = col;
                cone.texture = TextureKind::Solid;
                scene.entities.push(cone);
            }
        }
        MapElement::BumpStrip {
            start,
            end,
            count,
            width,
            height,
            staggered,
            color,
            texture,
            ..
        } => {
            bounded_vec(*start, 10_000.0, "bump_strip.start")?;
            bounded_vec(*end, 10_000.0, "bump_strip.end")?;
            if !(1..=40).contains(count) {
                return Err(invalid("bump_strip.count must be in 1..=40"));
            }
            check_positive("bump_strip.width", *width, 0.5, 40.0)?;
            check_positive("bump_strip.height", *height, 0.03, 1.0)?;
            let a = Vec3::from_array(*start);
            let b = Vec3::from_array(*end);
            let d = b - a;
            let yaw = d.x.atan2(d.z);
            let q = Quat::from_rotation_y(yaw);
            let col = match color {
                Some(c) => c.resolve()?,
                None => [0.94, 0.78, 0.16],
            };
            let tex = texture.unwrap_or(TextureKind::Hazard);
            for i in 0..*count {
                let t = if *count == 1 {
                    0.5
                } else {
                    i as f32 / (*count - 1) as f32
                };
                let (lat, bw) = if *staggered {
                    match i % 3 {
                        0 => (-width * 0.25, width * 0.45),
                        1 => (width * 0.25, width * 0.45),
                        _ => (0.0, *width),
                    }
                } else {
                    (0.0, *width)
                };
                let p = a.lerp(b, t) + q * Vec3::new(lat, height * 0.5, 0.0);
                let mut bump =
                    EntitySpec::cuboid(ids.entity(), p.to_array(), [bw * 0.5, height * 0.5, 0.45]);
                bump.rotation = q.to_array();
                bump.friction = 0.75;
                bump.color = col;
                bump.texture = tex;
                scene.entities.push(bump);
            }
        }
        MapElement::Actor {
            position,
            yaw_deg,
            color,
            ..
        } => {
            bounded_vec(*position, 10_000.0, "actor.position")?;
            let mut actor = ActorSpec::new(ids.actor(), *position);
            actor.yaw = yaw_deg.to_radians().rem_euclid(std::f32::consts::TAU);
            if let Some(c) = color {
                actor.color = c.resolve()?;
            }
            scene.actors.push(actor);
        }
    }
    Ok(())
}

/// Self-describing machine-readable guide so any AI agent can build valid maps immediately.
pub fn map_builder_guide() -> Value {
    json!({
        "format": "MapBlueprint v1",
        "coordinates": {
            "up": "+Y",
            "forward_at_yaw_0": "+Z",
            "right": "+X",
            "units": "metres, degrees",
            "anchoring": "Every element position [x,y,z] is anchored at its BOTTOM-CENTER resting on y."
        },
        "modes": ["driving (gravity=9.81)", "fps (gravity=20.0, wall-run/jump/mantle enabled)"],
        "textures": TextureKind::ALL_NAMES,
        "materials": MaterialPreset::ALL_NAMES,
        "car_presets": ["sports_rwd", "rally_awd", "drift_car"],
        "colors": "Named ('red','blue','orange','asphalt','grass','ice','brick','wood',...) OR hex '#ff4422' OR [r,g,b] in 0..=1",
        "elements": [
            {"type": "box", "fields": "position:[x,y,z], size:[w,h,d], yaw_deg?, pitch_deg?, roll_deg?, motion?, material?, color?, texture?, texture_scale?, friction?, break_impulse?, surface_velocity?, path_end?, path_period_ticks?, path_ease?"},
            {"type": "ramp", "fields": "position:[x,y,z], width, height, length, yaw_deg?, material?, color?, texture?"},
            {"type": "road", "fields": "points:[[x,y,z],...], closed?, width?, thickness?, curbs?, barriers?, barrier_height?, material?, color?, texture?"},
            {"type": "car", "fields": "preset:'sports_rwd'|'rally_awd'|'drift_car', position:[x,y,z], yaw_deg?, color?, spoiler?, auto_transmission?"},
            {"type": "building", "fields": "position:[x,y,z], size:[w,h,d], yaw_deg?, wall_thickness?, roof?, door_width?, material?, color?, texture?"},
            {"type": "stairs", "fields": "position:[x,y,z], yaw_deg?, width, steps, step_height?, step_depth?, material?, color?, texture?"},
            {"type": "wall_stack", "fields": "position:[x,y,z], yaw_deg?, rows, cols, block_size?, dynamic?, break_impulse?, material?, color?, texture?"},
            {"type": "cylinder", "fields": "position:[x,y,z], radius, height, motion?, material?, color?, texture?, break_impulse?"},
            {"type": "cone", "fields": "position:[x,y,z], radius, height, motion?, material?, color?, texture?"},
            {"type": "sphere", "fields": "position:[x,y,z], radius, motion?, material?, color?, texture?, break_impulse?"},
            {"type": "zone", "fields": "position:[x,y,z], size:[w,h,d], yaw_deg?, effect:{kind:'fluid'|'gravity'|'wind'|'bounce_pad'|'climbable',...}, color?, texture?"},
            {"type": "slalom", "fields": "start:[x,y,z], end:[x,y,z], count, zigzag?, color?"},
            {"type": "bump_strip", "fields": "start:[x,y,z], end:[x,y,z], count, width?, height?, staggered?, color?, texture?"},
            {"type": "actor", "fields": "position:[x,y,z], yaw_deg?, color?"}
        ],
        "agent_ops": {
            "build_map": "{\"op\":\"build_map\",\"blueprint\":{...}}",
            "cli": "scene-tool build-map blueprint.json scene.json"
        },
        "example": {
            "name": "mini-track",
            "mode": "driving",
            "spawn": [-6.0, 0.02, -10.0],
            "ground": {"size": [180.0, 180.0], "material": "grass", "walls": true},
            "elements": [
                {"type": "road", "points": [[0,0.08,-30],[0,0.08,30],[45,0.08,30],[45,0.08,-30]], "closed": true, "width": 12.0, "curbs": true, "barriers": true},
                {"type": "car", "preset": "drift_car", "position": [0, 0.1, -15], "yaw_deg": 0, "color": "orange"},
                {"type": "ramp", "position": [22, 0, 0], "width": 8, "height": 2.2, "length": 12, "texture": "checker", "color": "amber"}
            ]
        }
    })
}
