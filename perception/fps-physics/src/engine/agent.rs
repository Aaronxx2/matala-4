//! Versioned, bounded control protocol for external agents.
use super::{
    invalid, missing, ActorAction, ActorSpec, EntitySpec, QueryMask, Result, Scene, ShapeSpec,
    Simulation, Snapshot,
};
use crate::{Action, Vec3};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
pub const MAX_LINE: usize = 1_048_576;
const MAX_EVENTS: usize = 16_384;
fn one() -> u32 {
    1
}
fn identity() -> [f32; 4] {
    [0., 0., 0., 1.]
}
fn debug_budget() -> usize {
    2000
}
fn default_true() -> bool {
    true
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RayRequest {
    origin: [f32; 3],
    delta: [f32; 3],
    #[serde(default)]
    filter: QueryMask,
}
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Capabilities,
    Observe {
        #[serde(default)]
        id: u32,
    },
    Actors,
    SpawnActor {
        actor: ActorSpec,
    },
    RemoveActor {
        id: u32,
    },
    StepActors {
        actions: Vec<ActorAction>,
        #[serde(default = "one")]
        ticks: u32,
    },
    Debug {
        #[serde(default = "debug_budget")]
        max_lines: usize,
    },
    Diagnostics {
        enabled: bool,
    },
    Stats,
    StateHash,
    Step {
        #[serde(default = "one")]
        ticks: u32,
        #[serde(default)]
        action: Action,
    },
    Sequence {
        actions: Vec<Action>,
    },
    Load {
        scene: Scene,
    },
    Reset {
        #[serde(default)]
        spawn: Option<[f32; 3]>,
    },
    Raycast {
        origin: [f32; 3],
        delta: [f32; 3],
        #[serde(default)]
        filter: QueryMask,
    },
    RaycastBatch {
        queries: Vec<RayRequest>,
    },
    Shapecast {
        shape: ShapeSpec,
        origin: [f32; 3],
        delta: [f32; 3],
        #[serde(default = "identity")]
        rotation: [f32; 4],
        #[serde(default)]
        filter: QueryMask,
    },
    Overlap {
        shape: ShapeSpec,
        origin: [f32; 3],
        #[serde(default = "identity")]
        rotation: [f32; 4],
        #[serde(default)]
        filter: QueryMask,
    },
    Body {
        id: u32,
    },
    Spawn {
        entity: EntitySpec,
    },
    Remove {
        id: u32,
    },
    Impulse {
        id: u32,
        impulse: [f32; 3],
    },
    SetVelocity {
        id: u32,
        linear: [f32; 3],
        #[serde(default)]
        angular: [f32; 3],
    },
    ApplyForce {
        id: u32,
        force: [f32; 3],
    },
    ApplyTorque {
        id: u32,
        torque: [f32; 3],
    },
    ClearForces {
        id: u32,
    },
    ImpulseAtPoint {
        id: u32,
        impulse: [f32; 3],
        point: [f32; 3],
    },
    AddJoint {
        joint: super::JointSpec,
    },
    RemoveJoint {
        id: u32,
    },
    SetJointMotor {
        id: u32,
        motor: Option<super::JointMotor>,
    },
    Joint {
        id: u32,
    },
    Joints,
    Explode {
        center: [f32; 3],
        radius: f32,
        impulse: f32,
        #[serde(default = "default_true")]
        occlusion: bool,
    },
    SpawnProjectile {
        projectile: super::ProjectileSpec,
    },
    RemoveProjectile {
        id: u32,
    },
    Projectiles,
    ThrowHeld {
        #[serde(default)]
        actor_id: u32,
    },
    ActorStatus {
        #[serde(default)]
        id: u32,
    },
    AddVehicle {
        vehicle: super::VehicleSpec,
    },
    RemoveVehicle {
        id: u32,
    },
    SetVehicleInput {
        id: u32,
        input: super::VehicleInput,
    },
    Vehicle {
        id: u32,
    },
    Vehicles,
    BuildMap {
        blueprint: super::MapBlueprint,
    },
    MapSchema,
    Snapshot {
        slot: String,
    },
    Restore {
        slot: String,
    },
    DeleteSnapshot {
        slot: String,
    },
}
/// Single-writer external session. Checkpoints are bounded and opaque to clients.
pub struct Session {
    simulation: Simulation,
    initial: Scene,
    slots: BTreeMap<String, (Snapshot, Scene)>,
}
impl Default for Session {
    fn default() -> Self {
        Self::new(Scene::flat()).expect("built-in flat scene is valid")
    }
}
impl Session {
    pub fn new(scene: Scene) -> Result<Self> {
        Ok(Self {
            simulation: Simulation::new(scene.clone())?,
            initial: scene,
            slots: BTreeMap::new(),
        })
    }
    pub fn handle(&mut self, line: &str) -> Value {
        let result = if line.len() > MAX_LINE {
            Err(invalid("request exceeds 1048576 bytes"))
        } else {
            serde_json::from_str::<Request>(line)
                .map_err(|e| invalid(e.to_string()))
                .and_then(|r| self.execute(r))
        };
        match result {
            Ok(result) => json!({"version":3,"ok":true,"result":result}),
            Err(error) => json!({"version":3,"ok":false,"error":error}),
        }
    }
    fn execute(&mut self, r: Request) -> Result<Value> {
        match r {
            Request::Capabilities => Ok(
                json!({"protocol":3,"engine":"fps-physics-0.3.0","physics_backend":"rapier3d-0.36.1","tick_hz":120,"max_actors":64,"replay":true,"network_prediction":true,
                "shapes":["box","sphere","capsule","cylinder","cone","convex","mesh","compound"],"joints":true,"volumes":true,"projectiles":true,"destruction":true,"vehicles":true,"map_builder":true,
                "dynamic_mesh":false,"snapshot_slots":8,"max_line_bytes":MAX_LINE,
                "max_ticks":4096,"max_query_batch":256,"coordinates":{"up":"+Y","forward_at_yaw_zero":"+Z","right":"+X","units":"metres, seconds, radians"}}),
            ),
            Request::Observe { id } => Ok(json!(self.simulation.observe_actor(id)?)),
            Request::Actors => Ok(json!(self.simulation.observe().actors)),
            Request::SpawnActor { actor } => {
                let id = actor.id;
                self.simulation.add_actor(actor)?;
                Ok(json!(self.simulation.actor(id)?))
            }
            Request::RemoveActor { id } => {
                self.simulation.remove_actor(id)?;
                Ok(json!({"removed":id}))
            }
            Request::StepActors { actions, ticks } => {
                self.validate_ticks(ticks as usize)?;
                let mut events = Vec::new();
                let mut truncated = false;
                for _ in 0..ticks {
                    self.simulation.step_actors(&actions)?;
                    truncated |= self.simulation.events().len() > MAX_EVENTS - events.len();
                    events.extend(
                        self.simulation
                            .events()
                            .iter()
                            .take(MAX_EVENTS - events.len())
                            .cloned(),
                    );
                }
                let mut observation = self.simulation.observe();
                observation.events = events;
                observation.events_truncated = truncated;
                Ok(json!(observation))
            }
            Request::Debug { max_lines } => Ok(json!(self.simulation.debug_frame(max_lines))),
            Request::Diagnostics { enabled } => {
                self.simulation.set_diagnostics(enabled);
                Ok(json!({"enabled":enabled}))
            }
            Request::Stats => Ok(json!(self.simulation.stats())),
            Request::StateHash => Ok(json!({"hash":self.simulation.state_hash()?})),
            Request::Step { ticks, action } => {
                action.validate().map_err(invalid)?;
                self.validate_ticks(ticks as usize)?;
                let actions = std::iter::repeat_n(action, ticks as usize);
                self.run_actions(actions)
            }
            Request::Sequence { actions } => {
                self.validate_ticks(actions.len())?;
                for a in &actions {
                    a.validate().map_err(invalid)?;
                }
                self.run_actions(actions.into_iter())
            }
            Request::Load { scene } => {
                let simulation = Simulation::new(scene.clone())?;
                self.simulation = simulation;
                self.initial = scene;
                Ok(json!(self.simulation.observe()))
            }
            Request::Reset { spawn } => {
                let mut scene = self.initial.clone();
                if let Some(spawn) = spawn {
                    scene.spawn = spawn;
                }
                let simulation = Simulation::new(scene)?;
                self.simulation = simulation;
                Ok(json!(self.simulation.observe()))
            }
            Request::Raycast {
                origin,
                delta,
                filter,
            } => Ok(json!(self.simulation.raycast(
                Vec3::from_array(origin),
                Vec3::from_array(delta),
                filter
            )?)),
            Request::RaycastBatch { queries } => {
                if queries.len() > 256 {
                    return Err(invalid("maximum 256 raycasts per batch"));
                }
                let results = queries
                    .into_iter()
                    .map(|q| {
                        self.simulation.raycast(
                            Vec3::from_array(q.origin),
                            Vec3::from_array(q.delta),
                            q.filter,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(json!(results))
            }
            Request::Shapecast {
                shape,
                origin,
                rotation,
                delta,
                filter,
            } => Ok(json!(self.simulation.shapecast(
                &shape,
                Vec3::from_array(origin),
                rotation,
                Vec3::from_array(delta),
                filter
            )?)),
            Request::Overlap {
                shape,
                origin,
                rotation,
                filter,
            } => Ok(json!(self.simulation.overlaps(
                &shape,
                Vec3::from_array(origin),
                rotation,
                filter
            )?)),
            Request::Body { id } => Ok(json!(self.simulation.body(id)?)),
            Request::Spawn { entity } => {
                let id = entity.id;
                self.simulation.add_entity(entity)?;
                Ok(json!(self.simulation.body(id)?))
            }
            Request::Remove { id } => {
                self.simulation.remove_entity(id)?;
                Ok(json!({"removed":id}))
            }
            Request::Impulse { id, impulse } => {
                self.simulation.impulse(id, Vec3::from_array(impulse))?;
                Ok(json!(self.simulation.body(id)?))
            }
            Request::SetVelocity {
                id,
                linear,
                angular,
            } => {
                self.simulation.set_velocity(
                    id,
                    Vec3::from_array(linear),
                    Vec3::from_array(angular),
                )?;
                Ok(json!(self.simulation.body(id)?))
            }
            Request::ApplyForce { id, force } => {
                self.simulation.apply_force(id, Vec3::from_array(force))?;
                Ok(json!(self.simulation.body(id)?))
            }
            Request::ApplyTorque { id, torque } => {
                self.simulation.apply_torque(id, Vec3::from_array(torque))?;
                Ok(json!(self.simulation.body(id)?))
            }
            Request::ClearForces { id } => {
                self.simulation.clear_forces(id)?;
                Ok(json!(self.simulation.body(id)?))
            }
            Request::ImpulseAtPoint { id, impulse, point } => {
                self.simulation.apply_impulse_at_point(
                    id,
                    Vec3::from_array(impulse),
                    Vec3::from_array(point),
                )?;
                Ok(json!(self.simulation.body(id)?))
            }
            Request::AddJoint { joint } => {
                let id = joint.id;
                self.simulation.add_joint(joint)?;
                Ok(json!(self
                    .simulation
                    .joint(id)
                    .ok_or_else(|| missing("joint not found"))?))
            }
            Request::RemoveJoint { id } => {
                self.simulation.remove_joint(id)?;
                Ok(json!({"removed": id}))
            }
            Request::SetJointMotor { id, motor } => {
                self.simulation.set_joint_motor(id, motor)?;
                Ok(json!(self
                    .simulation
                    .joint(id)
                    .ok_or_else(|| missing("joint not found"))?))
            }
            Request::Joint { id } => Ok(json!(self
                .simulation
                .joint(id)
                .ok_or_else(|| missing(format!("unknown joint {id}")))?)),
            Request::Joints => Ok(json!(self.simulation.joints())),
            Request::Explode {
                center,
                radius,
                impulse,
                occlusion,
            } => Ok(json!(self
                .simulation
                .explode(center, radius, impulse, occlusion)?)),
            Request::SpawnProjectile { projectile } => {
                let id = projectile.id;
                self.simulation.spawn_projectile(projectile)?;
                Ok(json!({"spawned": id}))
            }
            Request::RemoveProjectile { id } => {
                self.simulation.remove_projectile(id)?;
                Ok(json!({"removed": id}))
            }
            Request::Projectiles => Ok(json!(self.simulation.projectiles())),
            Request::ThrowHeld { actor_id } => {
                self.simulation.throw_held(actor_id)?;
                Ok(json!({"thrown": true, "actor_id": actor_id}))
            }
            Request::ActorStatus { id } => Ok(json!(self.simulation.actor_status(id)?)),
            Request::AddVehicle { vehicle } => {
                let id = vehicle.id;
                self.simulation.add_vehicle(vehicle)?;
                Ok(json!(self.simulation.vehicle(id)?))
            }
            Request::RemoveVehicle { id } => {
                self.simulation.remove_vehicle(id)?;
                Ok(json!({"removed": id}))
            }
            Request::SetVehicleInput { id, input } => {
                self.simulation.set_vehicle_input(id, input)?;
                Ok(json!(self.simulation.vehicle(id)?))
            }
            Request::Vehicle { id } => Ok(json!(self.simulation.vehicle(id)?)),
            Request::Vehicles => Ok(json!(self.simulation.vehicles())),
            Request::BuildMap { blueprint } => {
                let (scene, summary) = blueprint.compile()?;
                let simulation = Simulation::new(scene.clone())?;
                self.simulation = simulation;
                self.initial = scene;
                Ok(json!({
                    "summary": summary,
                    "observation": self.simulation.observe(),
                    "vehicles": self.simulation.vehicles(),
                }))
            }
            Request::MapSchema => Ok(super::map_builder_guide()),
            Request::Snapshot { slot } => {
                valid_slot(&slot)?;
                if self.slots.len() >= 8 && !self.slots.contains_key(&slot) {
                    return Err(invalid(
                        "maximum 8 snapshot slots; delete or replace an existing slot",
                    ));
                }
                let hash = self.simulation.state_hash()?;
                let tick = self.simulation.tick();
                self.slots.insert(
                    slot.clone(),
                    (self.simulation.snapshot(), self.initial.clone()),
                );
                Ok(json!({"slot":slot,"tick":tick,"hash":hash}))
            }
            Request::Restore { slot } => {
                let (snapshot, initial) = self
                    .slots
                    .get(&slot)
                    .ok_or_else(|| missing("snapshot slot does not exist"))?;
                self.simulation.restore(snapshot);
                self.initial = initial.clone();
                Ok(json!(self.simulation.observe()))
            }
            Request::DeleteSnapshot { slot } => {
                if self.slots.remove(&slot).is_none() {
                    return Err(missing("snapshot slot does not exist"));
                }
                Ok(json!({"deleted":slot}))
            }
        }
    }
    fn validate_ticks(&self, ticks: usize) -> Result<()> {
        if !(1..=4096).contains(&ticks)
            || self.simulation.tick().checked_add(ticks as u64).is_none()
        {
            return Err(invalid(
                "tick count must be in 1..=4096 without counter overflow",
            ));
        }
        Ok(())
    }
    fn run_actions(&mut self, actions: impl Iterator<Item = Action>) -> Result<Value> {
        let mut events = Vec::new();
        let mut truncated = false;
        for action in actions {
            self.simulation.step(action)?;
            let room = MAX_EVENTS - events.len();
            events.extend(self.simulation.events().iter().take(room).cloned());
            truncated |= self.simulation.events().len() > room;
        }
        let mut observation = self.simulation.observe();
        observation.events = events;
        observation.events_truncated = truncated;
        Ok(json!(observation))
    }
}
fn valid_slot(slot: &str) -> Result<()> {
    if slot.is_empty()
        || slot.len() > 64
        || !slot
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c))
    {
        return Err(invalid(
            "slot must contain 1..=64 ASCII letters, digits, underscores or hyphens",
        ));
    }
    Ok(())
}
