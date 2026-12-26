//! Capsule-based FPS runtime. Metres, seconds, +Y up, 120 Hz.
#![forbid(unsafe_code)]
pub use glam::{Quat, Vec3};
mod input;
pub use input::Action;
pub mod engine;
pub use engine::{
    demo_scene, driving_scene, map_builder, ActorAction, ActorSpec, ActorStatus, Config, DriveType,
    EntitySpec, ExplosionReport, JointKind, JointMotor, JointSpec, JointState, LinearPath,
    MapBlueprint, MapCompileSummary, MapElement, MapGround, MapMode, MaterialPreset, Motion,
    ProjectileSpec, ProjectileState, QueryMask, Scene, ShapeSpec, Simulation, Snapshot,
    TextureKind, VehicleInput, VehicleSpec, VehicleState, WheelSpec, WheelState, ZoneEffect, DT,
};
#[cfg(feature = "viewer")]
pub mod graphics;
pub mod protocol;
