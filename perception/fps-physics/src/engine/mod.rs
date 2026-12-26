//! Version 2 capsule, mesh and rigid body simulation.
mod actors;
pub mod agent;
pub mod assets;
mod demo;
mod destruction;
pub mod diagnostics;
mod joints;
pub mod map_builder;
pub mod mobile;
mod movement;
pub mod network;
mod projectiles;
mod queries;
pub mod replay;
mod scene;
mod simulation;
mod snapshot;
mod vehicles;
mod volumes;
#[cfg(feature = "viewer")]
pub(crate) use actors::VisualSpec;
pub use actors::{ActorAction, ActorSpec, MAX_ACTORS};
pub use demo::{demo_scene, driving_scene};
pub use destruction::ExplosionReport;
pub use joints::{JointKind, JointMotor, JointSpec, JointState, MAX_JOINTS};
pub use map_builder::{
    map_builder_guide, CarPreset, ColorValue, MapBlueprint, MapCompileSummary, MapElement,
    MapGround, MapMode, MaterialPreset,
};
pub use projectiles::{ProjectileSpec, ProjectileState, MAX_PROJECTILES};
pub use queries::{QueryHit, QueryMask};
pub use scene::{
    Config, EntitySpec, LinearPath, Motion, Scene, ShapeSpec, TextureKind, ZoneEffect, DT,
    MAX_ENTITIES, MAX_TRIANGLES,
};
use serde::{Deserialize, Serialize};
pub use simulation::{
    ActorStatus, BodyState, Event, EventRecord, Observation, PlayerState, Simulation, Stats,
};
pub use snapshot::Snapshot;
pub use vehicles::{
    DriveType, VehicleInput, VehicleSpec, VehicleState, WheelSpec, WheelState, MAX_VEHICLES,
};
pub type Result<T> = std::result::Result<T, EngineError>;
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct EngineError {
    pub code: String,
    pub message: String,
}
impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}
impl std::error::Error for EngineError {}
pub(crate) fn invalid(message: impl Into<String>) -> EngineError {
    EngineError {
        code: "invalid_argument".into(),
        message: message.into(),
    }
}
pub(crate) fn missing(message: impl Into<String>) -> EngineError {
    EngineError {
        code: "not_found".into(),
        message: message.into(),
    }
}
pub(crate) use rapier3d::prelude as rp;
pub(crate) fn vector(v: crate::Vec3) -> rp::Vector {
    rp::Vector::new(v.x, v.y, v.z)
}
pub(crate) fn vec3(v: rp::Vector) -> crate::Vec3 {
    crate::Vec3::new(v.x, v.y, v.z)
}
