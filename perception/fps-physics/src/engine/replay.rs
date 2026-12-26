//! Validated command tapes, reversible inspection and cached random access.
use super::{invalid, ActorAction, ActorSpec, EntitySpec, Result, Scene, Simulation, Snapshot};
use crate::Vec3;
use serde::{Deserialize, Serialize};
pub const MAX_COMMANDS: usize = 36_000;
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReplayCommand {
    Tick {
        actions: Vec<ActorAction>,
    },
    Impulse {
        id: u32,
        impulse: [f32; 3],
    },
    Velocity {
        id: u32,
        linear: [f32; 3],
        angular: [f32; 3],
    },
    Spawn {
        entity: EntitySpec,
    },
    Remove {
        id: u32,
    },
    SpawnActor {
        actor: ActorSpec,
    },
    RemoveActor {
        id: u32,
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
    Force {
        id: u32,
        force: [f32; 3],
    },
    Torque {
        id: u32,
        torque: [f32; 3],
    },
    ImpulseAtPoint {
        id: u32,
        impulse: [f32; 3],
        point: [f32; 3],
    },
    Explode {
        center: [f32; 3],
        radius: f32,
        impulse: f32,
        #[serde(default)]
        occlusion: bool,
    },
    SpawnProjectile {
        projectile: super::ProjectileSpec,
    },
    RemoveProjectile {
        id: u32,
    },
    ThrowHeld {
        actor_id: u32,
    },
    AddVehicle {
        vehicle: super::VehicleSpec,
    },
    RemoveVehicle {
        id: u32,
    },
    VehicleInput {
        id: u32,
        input: super::VehicleInput,
    },
}
impl ReplayCommand {
    pub fn apply(&self, sim: &mut Simulation) -> Result<()> {
        match self {
            Self::Tick { actions } => sim.step_actors(actions),
            Self::Impulse { id, impulse } => sim.impulse(*id, Vec3::from_array(*impulse)),
            Self::Velocity {
                id,
                linear,
                angular,
            } => sim.set_velocity(*id, Vec3::from_array(*linear), Vec3::from_array(*angular)),
            Self::Spawn { entity } => sim.add_entity(entity.clone()),
            Self::Remove { id } => sim.remove_entity(*id),
            Self::SpawnActor { actor } => sim.add_actor(actor.clone()),
            Self::RemoveActor { id } => sim.remove_actor(*id),
            Self::AddJoint { joint } => sim.add_joint(joint.clone()),
            Self::RemoveJoint { id } => sim.remove_joint(*id),
            Self::SetJointMotor { id, motor } => sim.set_joint_motor(*id, motor.clone()),
            Self::Force { id, force } => sim.apply_force(*id, Vec3::from_array(*force)),
            Self::Torque { id, torque } => sim.apply_torque(*id, Vec3::from_array(*torque)),
            Self::ImpulseAtPoint { id, impulse, point } => sim.apply_impulse_at_point(
                *id,
                Vec3::from_array(*impulse),
                Vec3::from_array(*point),
            ),
            Self::Explode {
                center,
                radius,
                impulse,
                occlusion,
            } => sim
                .explode(*center, *radius, *impulse, *occlusion)
                .map(|_| ()),
            Self::SpawnProjectile { projectile } => sim.spawn_projectile(projectile.clone()),
            Self::RemoveProjectile { id } => sim.remove_projectile(*id),
            Self::ThrowHeld { actor_id } => sim.throw_held(*actor_id),
            Self::AddVehicle { vehicle } => sim.add_vehicle(vehicle.clone()),
            Self::RemoveVehicle { id } => sim.remove_vehicle(*id),
            Self::VehicleInput { id, input } => sim.set_vehicle_input(*id, *input),
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayTape {
    pub version: u32,
    pub scene: Scene,
    pub commands: Vec<ReplayCommand>,
}
impl ReplayTape {
    pub fn new(scene: Scene) -> Self {
        Self {
            version: 3,
            scene,
            commands: Vec::new(),
        }
    }
    pub fn push(&mut self, command: ReplayCommand) -> Result<()> {
        if self.commands.len() >= MAX_COMMANDS {
            return Err(invalid("replay reached 36000 commands"));
        }
        self.commands.push(command);
        Ok(())
    }
    pub fn truncate(&mut self, cursor: usize) -> Result<()> {
        if cursor > self.commands.len() {
            return Err(invalid("invalid replay cursor"));
        }
        self.commands.truncate(cursor);
        Ok(())
    }
}
pub struct ReplayPlayer {
    simulation: Simulation,
    tape: ReplayTape,
    checkpoints: Vec<(usize, Snapshot)>,
    cursor: usize,
}
impl ReplayPlayer {
    pub fn new(tape: ReplayTape) -> Result<Self> {
        if tape.version != 3 || tape.commands.len() > MAX_COMMANDS {
            return Err(invalid("replay version/size mismatch"));
        }
        let mut simulation = Simulation::new(tape.scene.clone())?;
        simulation.set_diagnostics(true);
        let initial = simulation.snapshot();
        let mut checkpoints = vec![(0, initial.clone())];
        let stride = (tape.commands.len() / 15 + 1).max(120);
        for (i, command) in tape.commands.iter().enumerate() {
            command.apply(&mut simulation)?;
            if (i + 1) % stride == 0 {
                checkpoints.push((i + 1, simulation.snapshot()));
            }
        }
        simulation.restore(&initial);
        Ok(Self {
            simulation,
            tape,
            checkpoints,
            cursor: 0,
        })
    }
    /// Cursor counts commands. Non-tick commands can be inspected independently.
    pub fn seek(&mut self, cursor: usize) -> Result<()> {
        if cursor > self.tape.commands.len() {
            return Err(invalid("replay cursor out of range"));
        }
        let (start, snapshot) = self
            .checkpoints
            .iter()
            .rev()
            .find(|(i, _)| *i <= cursor)
            .expect("initial checkpoint");
        self.simulation.restore(snapshot);
        for command in &self.tape.commands[*start..cursor] {
            command.apply(&mut self.simulation)?;
        }
        self.cursor = cursor;
        Ok(())
    }
    pub fn simulation(&self) -> &Simulation {
        &self.simulation
    }
    pub fn cursor(&self) -> usize {
        self.cursor
    }
    pub fn len(&self) -> usize {
        self.tape.commands.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tape.commands.is_empty()
    }
}
