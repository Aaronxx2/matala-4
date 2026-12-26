use super::{
    invalid, missing, rp, vector, Config, EntitySpec, Motion, Result, Scene, ShapeSpec, DT,
};
use crate::{Action, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PlayerState {
    pub feet: [f32; 3],
    pub velocity: [f32; 3],
    pub desired_velocity: [f32; 3],
    pub grounded: bool,
    pub ground_normal: [f32; 3],
    pub support: Option<u32>,
    pub support_velocity: [f32; 3],
    pub height: f32,
    pub crouched: bool,
    pub yaw: f32,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct BodyState {
    pub id: u32,
    pub motion: Motion,
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub linear_velocity: [f32; 3],
    pub angular_velocity: [f32; 3],
    pub sleeping: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ActorStatus {
    pub id: u32,
    pub player: PlayerState,
    pub pitch: f32,
    pub sliding: bool,
    pub dashing: bool,
    pub dash_cooldown_ticks: u16,
    pub swimming: bool,
    pub climbing: bool,
    pub wall_running: bool,
    pub wall_normal: Option<[f32; 3]>,
    pub extra_jumps_left: u8,
    pub held_entity: Option<u32>,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    Jumped,
    Landed {
        support: Option<u32>,
    },
    SensorEntered {
        entity: u32,
    },
    SensorExited {
        entity: u32,
    },
    ContactStarted {
        a: u32,
        b: u32,
    },
    ContactEnded {
        a: u32,
        b: u32,
    },
    JointBroken {
        id: u32,
        impulse: f32,
    },
    Broken {
        id: u32,
        impulse: f32,
        shards: Vec<u32>,
    },
    Explosion {
        center: [f32; 3],
        radius: f32,
        impulse: f32,
    },
    ProjectileHit {
        id: u32,
        entity: Option<u32>,
        position: [f32; 3],
        normal: [f32; 3],
        bounce: u8,
    },
    SlideStarted,
    WallJumped {
        wall: Option<u32>,
        normal: [f32; 3],
    },
    Mantled {
        ledge: Option<u32>,
    },
    Dashed,
    Bounced {
        entity: Option<u32>,
        zone: u32,
    },
    Grabbed {
        entity: u32,
    },
    Released {
        entity: u32,
        thrown: bool,
    },
    VehicleShifted {
        vehicle: u32,
        gear: i8,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct EventRecord {
    pub tick: u64,
    pub actor: Option<u32>,
    pub event: Event,
}
#[derive(Debug, Serialize)]
pub struct Observation {
    pub actors: Vec<super::actors::ActorView>,
    pub tick: u64,
    pub player: PlayerState,
    pub ranges: [f32; 8],
    pub bodies: Vec<BodyState>,
    pub events: Vec<EventRecord>,
    pub events_truncated: bool,
}
#[derive(Debug, Serialize)]
pub struct Stats {
    pub actors: usize,
    pub tick: u64,
    pub entities: usize,
    pub dynamic_bodies: usize,
    pub sleeping_bodies: usize,
    pub active_contacts: usize,
    pub triangles: usize,
    pub joints: usize,
    pub projectiles: usize,
    pub vehicles: usize,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Player {
    pub feet: Vec3,
    pub velocity: Vec3,
    pub actual_velocity: Vec3,
    pub height: f32,
    pub grounded: bool,
    pub normal: Vec3,
    pub support: Option<u32>,
    pub support_velocity: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub jump_held: bool,
    pub buffer: u8,
    pub coyote: u8,
    pub dash_held: bool,
    pub dash_remaining: u16,
    pub dash_cooldown: u16,
    pub dash_dir: Vec3,
    pub extra_jumps_left: u8,
    pub slide_ticks: u16,
    pub swimming: bool,
    pub climbing: bool,
    pub wall_normal: Option<Vec3>,
    pub wall_entity: Option<u32>,
    pub wall_running: bool,
    pub grab_held: bool,
    pub held_entity: Option<u32>,
}
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Entity {
    pub spec: EntitySpec,
    pub born_at: u64,
    pub body: rp::RigidBodyHandle,
    pub collider: rp::ColliderHandle,
}
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct State {
    pub render_key: [u8; 32],
    pub config: Config,
    pub spawn: [f32; 3],
    pub tick: u64,
    pub controller: super::actors::Controller,
    pub actors: BTreeMap<u32, super::actors::Controller>,
    pub entities: BTreeMap<u32, Entity>,
    pub used_ids: BTreeSet<u32>,
    pub driven: Vec<u32>,
    pub joints: BTreeMap<u32, super::joints::Joint>,
    pub used_joint_ids: BTreeSet<u32>,
    pub zones: BTreeMap<u32, super::scene::ZoneEffect>,
    pub conveyors: BTreeMap<u32, [f32; 3]>,
    pub breakables: BTreeMap<u32, f32>,
    pub projectiles: BTreeMap<u32, super::projectiles::Projectile>,
    pub vehicles: BTreeMap<u32, super::vehicles::Vehicle>,
    pub used_vehicle_ids: BTreeSet<u32>,
    pub pending_breaks: BTreeMap<u32, f32>,
    pub next_auto_id: u32,
    pub bodies: rp::RigidBodySet,
    pub colliders: rp::ColliderSet,
    pub broad: rp::BroadPhaseBvh,
    pub narrow: rp::NarrowPhase,
    pub islands: rp::IslandManager,
    pub impulse_joints: rp::ImpulseJointSet,
    pub multibody_joints: rp::MultibodyJointSet,
    pub soft_bodies: rp::SoftBodySet,
    pub ccd: rp::CCDSolver,
    pub contacts: Vec<(u32, u32)>,
    pub events: Vec<EventRecord>,
}
/// One owner advances one complete world. Independent worlds may run on separate threads.
pub struct Simulation {
    pub(crate) scratch_contacts: Vec<(u32, u32)>,
    pub(crate) debug_enabled: bool,
    pub(crate) debug_sweeps: Vec<super::diagnostics::DebugSweep>,
    pub(crate) state: State,
    pub(crate) pipeline: rp::PhysicsPipeline,
    pub(crate) standing: rp::SharedShape,
    pub(crate) crouching: rp::SharedShape,
    pub(crate) collisions: Vec<rapier3d::control::CharacterCollision>,
}
impl Simulation {
    pub fn new(scene: Scene) -> Result<Self> {
        scene.validate()?;
        let render_key =
            *blake3::hash(&rmp_serde::to_vec(&scene).map_err(|e| invalid(e.to_string()))?)
                .as_bytes();
        let standing = capsule(scene.config.radius, scene.config.standing_height);
        let crouching = capsule(scene.config.radius, scene.config.crouching_height);
        let feet = Vec3::from_array(scene.spawn);
        let player = Player {
            feet,
            velocity: Vec3::ZERO,
            actual_velocity: Vec3::ZERO,
            height: scene.config.standing_height,
            grounded: false,
            normal: Vec3::Y,
            support: None,
            support_velocity: Vec3::ZERO,
            yaw: 0.,
            pitch: 0.,
            jump_held: false,
            buffer: 0,
            coyote: 0,
            dash_held: false,
            dash_remaining: 0,
            dash_cooldown: 0,
            dash_dir: Vec3::Z,
            extra_jumps_left: scene.config.extra_jumps,
            slide_ticks: 0,
            swimming: false,
            climbing: false,
            wall_normal: None,
            wall_entity: None,
            wall_running: false,
            grab_held: false,
            held_entity: None,
        };
        let mut bodies = rp::RigidBodySet::new();
        let mut colliders = rp::ColliderSet::new();
        let player_body = bodies.insert(
            rp::RigidBodyBuilder::kinematic_position_based()
                .translation(vector(feet + Vec3::Y * (player.height * 0.5)))
                .locked_axes(rp::LockedAxes::ROTATION_LOCKED),
        );
        let player_collider = colliders.insert_with_parent(
            rp::ColliderBuilder::new(standing.clone())
                .friction(0.)
                .collision_groups(groups(
                    super::scene::PLAYER_LAYER,
                    scene.config.collision_mask,
                )),
            player_body,
            &mut bodies,
        );
        let state = State {
            render_key,
            config: scene.config,
            spawn: scene.spawn,
            tick: 0,
            controller: super::actors::Controller {
                id: 0,
                player,
                body: player_body,
                collider: player_collider,
                sensors: BTreeSet::new(),
                pending_carry: Vec3::ZERO,
                pending_support: None,
                before: feet,
                color: [0.2, 0.8, 0.9],
            },
            actors: BTreeMap::new(),
            entities: BTreeMap::new(),
            used_ids: BTreeSet::new(),
            driven: Vec::new(),
            joints: BTreeMap::new(),
            used_joint_ids: BTreeSet::new(),
            zones: BTreeMap::new(),
            conveyors: BTreeMap::new(),
            breakables: BTreeMap::new(),
            projectiles: BTreeMap::new(),
            vehicles: BTreeMap::new(),
            used_vehicle_ids: BTreeSet::new(),
            pending_breaks: BTreeMap::new(),
            next_auto_id: 1_000_000,
            bodies,
            colliders,
            broad: rp::BroadPhaseBvh::new(),
            narrow: rp::NarrowPhase::new(),
            islands: rp::IslandManager::new(),
            impulse_joints: rp::ImpulseJointSet::new(),
            multibody_joints: rp::MultibodyJointSet::new(),
            soft_bodies: rp::SoftBodySet::new(),
            ccd: rp::CCDSolver::new(),
            contacts: Vec::new(),
            events: Vec::new(),
        };
        let mut sim = Self {
            scratch_contacts: Vec::new(),
            debug_enabled: false,
            debug_sweeps: Vec::new(),
            state,
            pipeline: rp::PhysicsPipeline::new(),
            standing,
            crouching,
            collisions: Vec::with_capacity(24),
        };
        for entity in scene.entities {
            sim.insert_validated(entity)?;
        }
        for joint in scene.joints {
            sim.add_joint(joint)?;
        }
        for vehicle in scene.vehicles {
            sim.add_vehicle(vehicle)?;
        }
        sim.refresh_all_queries();
        sim.resolve_spawn()?;
        for actor in scene.actors {
            sim.add_actor(actor)?;
        }
        Ok(sim)
    }
    pub fn config(&self) -> &Config {
        &self.state.config
    }
    pub fn tick(&self) -> u64 {
        self.state.tick
    }
    pub fn player(&self) -> PlayerState {
        let p = &self.state.controller.player;
        PlayerState {
            feet: p.feet.to_array(),
            velocity: p.actual_velocity.to_array(),
            desired_velocity: (p.velocity
                + if p.grounded {
                    p.support_velocity
                } else {
                    Vec3::ZERO
                })
            .to_array(),
            grounded: p.grounded,
            ground_normal: p.normal.to_array(),
            support: p.support,
            support_velocity: if p.grounded {
                p.support_velocity.to_array()
            } else {
                [0.; 3]
            },
            height: p.height,
            crouched: p.height < self.state.config.standing_height,
            yaw: p.yaw,
        }
    }
    pub fn eye(&self) -> Vec3 {
        self.state.controller.player.feet + Vec3::Y * (self.state.controller.player.height - 0.15)
    }
    pub fn body(&self, id: u32) -> Result<BodyState> {
        if let Some(c) = self.context(id) {
            let b = &self.state.bodies[c.body];
            return Ok(BodyState {
                id,
                motion: Motion::Kinematic,
                position: b.translation().to_array(),
                rotation: b.rotation().to_array(),
                linear_velocity: b.linvel().to_array(),
                angular_velocity: b.angvel().to_array(),
                sleeping: false,
            });
        }
        let e = self
            .state
            .entities
            .get(&id)
            .ok_or_else(|| missing("unknown entity id"))?;
        let b = &self.state.bodies[e.body];
        Ok(BodyState {
            id,
            motion: e.spec.motion,
            position: b.translation().to_array(),
            rotation: b.rotation().to_array(),
            linear_velocity: b.linvel().to_array(),
            angular_velocity: b.angvel().to_array(),
            sleeping: b.is_sleeping(),
        })
    }
    pub fn events(&self) -> &[EventRecord] {
        &self.state.events
    }
    pub(crate) fn emit(&mut self, event: Event) {
        self.state.events.push(EventRecord {
            tick: self.state.tick,
            actor: if matches!(
                event,
                Event::ContactStarted { .. }
                    | Event::ContactEnded { .. }
                    | Event::JointBroken { .. }
                    | Event::Broken { .. }
                    | Event::Explosion { .. }
                    | Event::ProjectileHit { .. }
                    | Event::VehicleShifted { .. }
                    | Event::Bounced {
                        entity: Some(_),
                        ..
                    }
            ) {
                None
            } else {
                Some(self.state.controller.id)
            },
            event,
        });
    }
    pub fn step(&mut self, action: Action) -> Result<()> {
        self.advance(action, 1)
    }
    /// Validate before mutating. No deep world copy per tick or batch.
    pub fn advance(&mut self, action: Action, ticks: u32) -> Result<()> {
        action.validate().map_err(invalid)?;
        if !(1..=4096).contains(&ticks) || self.state.tick.checked_add(ticks as u64).is_none() {
            return Err(invalid("ticks outside 1..=4096 or counter exhausted"));
        }
        for _ in 0..ticks {
            self.step_actors(&[super::ActorAction { id: 0, action }])?;
        }
        Ok(())
    }
    pub fn add_entity(&mut self, spec: EntitySpec) -> Result<()> {
        spec.validate()?;
        if self.state.entities.len() >= super::MAX_ENTITIES
            || self.state.used_ids.len() >= 100_000
            || self.state.used_ids.contains(&spec.id)
        {
            return Err(invalid(
                "entity id already used in this timeline or capacity reached",
            ));
        }
        let current = self.stats().triangles;
        if matches!(&spec.shape,ShapeSpec::Mesh{triangles,..} if triangles.len()+current>super::MAX_TRIANGLES)
        {
            return Err(invalid("scene triangle limit reached"));
        }
        let key = rmp_serde::to_vec(&spec).map_err(|e| invalid(e.to_string()))?;
        self.insert_validated(spec)?;
        self.bump_render_key(&key);
        Ok(())
    }
    fn insert_validated(&mut self, spec: EntitySpec) -> Result<()> {
        let shape = build_shape(&spec.shape)?;
        let mut builder = match spec.motion {
            Motion::Static => rp::RigidBodyBuilder::fixed(),
            Motion::Dynamic => rp::RigidBodyBuilder::dynamic(),
            Motion::Kinematic => rp::RigidBodyBuilder::kinematic_velocity_based(),
        };
        if spec.motion == Motion::Dynamic {
            let mut locked = rp::LockedAxes::empty();
            if spec.lock_rotations {
                locked |= rp::LockedAxes::ROTATION_LOCKED;
            }
            if spec.lock_translations {
                locked |= rp::LockedAxes::TRANSLATION_LOCKED;
            }
            builder = builder
                .ccd_enabled(spec.ccd)
                .linear_damping(spec.linear_damping)
                .angular_damping(spec.angular_damping)
                .gravity_scale(spec.gravity_scale);
            if !locked.is_empty() {
                builder = builder.locked_axes(locked);
            }
        }
        let pose = rp::Pose::from_parts(
            rp::Vector::from_array(spec.position),
            rp::Rotation::from_array(spec.rotation),
        );
        let body = self.state.bodies.insert(
            builder
                .pose(pose)
                .linvel(rp::Vector::from_array(spec.linear_velocity))
                .angvel(rp::Vector::from_array(spec.angular_velocity)),
        );
        let collider = self.state.colliders.insert_with_parent(
            rp::ColliderBuilder::new(shape)
                .friction(spec.friction)
                .restitution(spec.restitution)
                .density(spec.density)
                .sensor(spec.sensor)
                .user_data(spec.id as u128)
                .collision_groups(groups(spec.layers, spec.collides_with)),
            body,
            &mut self.state.bodies,
        );
        let params = Self::parameters();
        self.state.broad.set_aabb(
            &params,
            collider,
            self.state.colliders[collider].compute_aabb(),
        );
        self.state.used_ids.insert(spec.id);
        if spec.path.is_some() {
            self.state.driven.push(spec.id);
            self.state.driven.sort_unstable();
        }
        if let Some(zone) = spec.zone {
            self.state.zones.insert(spec.id, zone);
        }
        if spec.surface_velocity != [0.0; 3] {
            self.state.conveyors.insert(spec.id, spec.surface_velocity);
        }
        if let Some(limit) = spec.break_impulse {
            self.state.breakables.insert(spec.id, limit);
        }
        self.state.entities.insert(
            spec.id,
            Entity {
                spec,
                born_at: self.state.tick,
                body,
                collider,
            },
        );
        Ok(())
    }
    pub fn remove_entity(&mut self, id: u32) -> Result<()> {
        let entity = self
            .state
            .entities
            .remove(&id)
            .ok_or_else(|| missing("unknown entity id"))?;
        self.state.driven.retain(|&driven| driven != id);
        self.state.zones.remove(&id);
        self.state.conveyors.remove(&id);
        self.state.breakables.remove(&id);
        self.state.pending_breaks.remove(&id);
        let attached_joints: Vec<u32> = self
            .state
            .joints
            .iter()
            .filter(|(_, j)| j.spec.entity1 == id || j.spec.entity2 == id)
            .map(|(&jid, _)| jid)
            .collect();
        for jid in attached_joints {
            if let Some(j) = self.state.joints.remove(&jid) {
                self.state.impulse_joints.remove(j.handle, true);
            }
        }
        let attached_vehicles: Vec<u32> = self
            .state
            .vehicles
            .iter()
            .filter(|(_, v)| v.spec.chassis_entity == id)
            .map(|(&vid, _)| vid)
            .collect();
        for vid in attached_vehicles {
            self.state.vehicles.remove(&vid);
        }
        self.bump_render_key(&id.to_le_bytes());
        self.state.bodies.remove(
            entity.body,
            &mut self.state.islands,
            &mut self.state.colliders,
            &mut self.state.impulse_joints,
            &mut self.state.multibody_joints,
            &mut self.state.soft_bodies,
            true,
        );
        // Rebuild only on topology edits, never during the tick.
        self.state.broad = rp::BroadPhaseBvh::new();
        self.refresh_all_queries();
        if self.state.controller.player.support == Some(id) {
            self.state.controller.player.support = None;
            self.state.controller.player.grounded = false;
        }
        if self.state.controller.player.held_entity == Some(id) {
            self.state.controller.player.held_entity = None;
        }
        for actor in self.state.actors.values_mut() {
            if actor.player.support == Some(id) {
                actor.player.support = None;
                actor.player.grounded = false;
            }
            if actor.player.held_entity == Some(id) {
                actor.player.held_entity = None;
            }
        }
        Ok(())
    }
    pub fn set_velocity(&mut self, id: u32, linear: Vec3, angular: Vec3) -> Result<()> {
        super::scene::bounded_vec(linear.to_array(), 200., "linear velocity")?;
        super::scene::bounded_vec(angular.to_array(), 20., "angular velocity")?;
        let e = self
            .state
            .entities
            .get(&id)
            .ok_or_else(|| missing("unknown entity id"))?;
        if e.spec.motion == Motion::Static {
            return Err(invalid("cannot move a static body"));
        }
        if e.spec.path.is_some() {
            return Err(invalid(
                "a path-driven body owns its velocity; change the scene path instead",
            ));
        }
        let b = &mut self.state.bodies[e.body];
        b.set_linvel(vector(linear), true);
        b.set_angvel(vector(angular), true);
        Ok(())
    }
    pub fn impulse(&mut self, id: u32, impulse: Vec3) -> Result<()> {
        super::scene::bounded_vec(impulse.to_array(), 100_000., "impulse")?;
        let e = self
            .state
            .entities
            .get(&id)
            .ok_or_else(|| missing("unknown entity id"))?;
        if e.spec.motion != Motion::Dynamic {
            return Err(invalid("impulses require a dynamic body"));
        }
        self.state.bodies[e.body].apply_impulse(vector(impulse), true);
        Ok(())
    }
    pub fn apply_force(&mut self, id: u32, force: Vec3) -> Result<()> {
        super::scene::bounded_vec(force.to_array(), 1_000_000., "force")?;
        let e = self
            .state
            .entities
            .get(&id)
            .ok_or_else(|| missing("unknown entity id"))?;
        if e.spec.motion != Motion::Dynamic {
            return Err(invalid("forces require a dynamic body"));
        }
        self.state.bodies[e.body].add_force(vector(force), true);
        Ok(())
    }
    pub fn apply_torque(&mut self, id: u32, torque: Vec3) -> Result<()> {
        super::scene::bounded_vec(torque.to_array(), 1_000_000., "torque")?;
        let e = self
            .state
            .entities
            .get(&id)
            .ok_or_else(|| missing("unknown entity id"))?;
        if e.spec.motion != Motion::Dynamic {
            return Err(invalid("torques require a dynamic body"));
        }
        self.state.bodies[e.body].add_torque(vector(torque), true);
        Ok(())
    }
    pub fn clear_forces(&mut self, id: u32) -> Result<()> {
        let e = self
            .state
            .entities
            .get(&id)
            .ok_or_else(|| missing("unknown entity id"))?;
        if e.spec.motion != Motion::Dynamic {
            return Err(invalid("forces require a dynamic body"));
        }
        let body = &mut self.state.bodies[e.body];
        body.reset_forces(true);
        body.reset_torques(true);
        Ok(())
    }
    pub fn apply_impulse_at_point(&mut self, id: u32, impulse: Vec3, point: Vec3) -> Result<()> {
        super::scene::bounded_vec(impulse.to_array(), 100_000., "impulse")?;
        super::scene::bounded_vec(point.to_array(), 100_000., "point")?;
        let e = self
            .state
            .entities
            .get(&id)
            .ok_or_else(|| missing("unknown entity id"))?;
        if e.spec.motion != Motion::Dynamic {
            return Err(invalid("impulses require a dynamic body"));
        }
        self.state.bodies[e.body].apply_impulse_at_point(vector(impulse), vector(point), true);
        Ok(())
    }
    pub fn throw_held(&mut self, actor_id: u32) -> Result<()> {
        let (held, yaw, pitch) = {
            let ctx = self
                .context(actor_id)
                .ok_or_else(|| missing("unknown actor id"))?;
            (ctx.player.held_entity, ctx.player.yaw, ctx.player.pitch)
        };
        let Some(eid) = held else {
            return Err(invalid("actor is not holding an entity"));
        };
        if let Some(ctx) = self.context_mut(actor_id) {
            ctx.player.held_entity = None;
        }
        if let Some(ent) = self.state.entities.get(&eid) {
            let dir = look_dir(yaw, pitch);
            let vel = dir * self.state.config.throw_speed;
            if let Some(body) = self.state.bodies.get_mut(ent.body) {
                body.set_linvel(vector(vel), true);
            }
        }
        self.state.events.push(EventRecord {
            tick: self.state.tick,
            actor: Some(actor_id),
            event: Event::Released {
                entity: eid,
                thrown: true,
            },
        });
        Ok(())
    }
    pub fn actor_status(&self, id: u32) -> Result<ActorStatus> {
        let ctx = self
            .context(id)
            .ok_or_else(|| missing("unknown actor id"))?;
        let p = &ctx.player;
        let player = PlayerState {
            feet: p.feet.to_array(),
            velocity: p.actual_velocity.to_array(),
            desired_velocity: (p.velocity
                + if p.grounded {
                    p.support_velocity
                } else {
                    Vec3::ZERO
                })
            .to_array(),
            grounded: p.grounded,
            ground_normal: p.normal.to_array(),
            support: p.support,
            support_velocity: if p.grounded {
                p.support_velocity.to_array()
            } else {
                [0.; 3]
            },
            height: p.height,
            crouched: p.height < self.state.config.standing_height,
            yaw: p.yaw,
        };
        Ok(ActorStatus {
            id,
            player,
            pitch: p.pitch,
            sliding: p.slide_ticks > 0,
            dashing: p.dash_remaining > 0,
            dash_cooldown_ticks: p.dash_cooldown,
            swimming: p.swimming,
            climbing: p.climbing,
            wall_running: p.wall_running,
            wall_normal: p.wall_normal.map(|n| n.to_array()),
            extra_jumps_left: p.extra_jumps_left,
            held_entity: p.held_entity,
        })
    }
    pub fn stats(&self) -> Stats {
        let dynamic_bodies = self
            .state
            .entities
            .values()
            .filter(|e| e.spec.motion == Motion::Dynamic)
            .count();
        let sleeping_bodies = self
            .state
            .entities
            .values()
            .filter(|e| e.spec.motion == Motion::Dynamic && self.state.bodies[e.body].is_sleeping())
            .count();
        let triangles = self
            .state
            .entities
            .values()
            .map(|e| {
                if let ShapeSpec::Mesh { triangles, .. } = &e.spec.shape {
                    triangles.len()
                } else {
                    0
                }
            })
            .sum();
        Stats {
            actors: self.state.actors.len() + 1,
            tick: self.tick(),
            entities: self.state.entities.len(),
            dynamic_bodies,
            sleeping_bodies,
            active_contacts: self.state.contacts.len(),
            triangles,
            joints: self.state.joints.len(),
            projectiles: self.state.projectiles.len(),
            vehicles: self.state.vehicles.len(),
        }
    }
    pub fn observe(&self) -> Observation {
        let ranges = std::array::from_fn(|i| {
            let angle = self.state.controller.player.yaw + i as f32 * std::f32::consts::FRAC_PI_4;
            self.raycast(
                self.eye(),
                Vec3::new(angle.sin(), 0., angle.cos()) * self.state.config.sensor_range,
                super::QueryMask::default(),
            )
            .ok()
            .flatten()
            .map_or(self.state.config.sensor_range, |h| h.distance)
        });
        let bodies = self
            .state
            .entities
            .values()
            .filter(|e| e.spec.motion != Motion::Static)
            .map(|e| self.body(e.spec.id).expect("validated entity handle"))
            .collect();
        Observation {
            actors: self
                .actor_ids()
                .into_iter()
                .map(|id| super::actors::ActorView {
                    id,
                    state: self.actor(id).expect("actor"),
                })
                .collect(),
            tick: self.tick(),
            player: self.player(),
            ranges,
            bodies,
            events: self.state.events.clone(),
            events_truncated: false,
        }
    }
    pub(crate) fn parameters() -> rp::IntegrationParameters {
        rp::IntegrationParameters {
            dt: DT,
            max_ccd_substeps: 4,
            ..Default::default()
        }
    }
    pub(crate) fn refresh_all_queries(&mut self) {
        self.state
            .bodies
            .propagate_modified_body_positions_to_colliders(&mut self.state.colliders);
        let params = Self::parameters();
        for (h, c) in self.state.colliders.iter() {
            self.state.broad.set_aabb(&params, h, c.compute_aabb());
        }
    }
    pub(crate) fn physics_step(&mut self) {
        let s = &mut self.state;
        self.pipeline.step(
            rp::Vector::new(0., -s.config.gravity, 0.),
            &Self::parameters(),
            &mut s.islands,
            &mut s.broad,
            &mut s.narrow,
            &mut s.bodies,
            &mut s.colliders,
            &mut s.impulse_joints,
            &mut s.multibody_joints,
            &mut s.soft_bodies,
            &mut s.ccd,
            &(),
            &(),
        );
    }
    pub(crate) fn prepare_platforms(&mut self) {
        for &id in &self.state.driven {
            let e = &self.state.entities[&id];
            if let Some(path) = e.spec.path {
                let phase = ((self.state.tick - e.born_at) % path.period_ticks as u64) as u32;
                let half = path.period_ticks / 2;
                let mut fraction = if phase <= half {
                    phase as f32 / half as f32
                } else {
                    (path.period_ticks - phase) as f32 / half as f32
                };
                if e.spec.path_ease {
                    fraction = 0.5 - 0.5 * (fraction * std::f32::consts::PI).cos();
                }
                let target =
                    Vec3::from_array(e.spec.position).lerp(Vec3::from_array(path.end), fraction);
                let body = &mut self.state.bodies[e.body];
                body.set_linvel((vector(target) - body.translation()) / DT, true);
            }
        }
        if self.state.controller.player.grounded {
            if let Some(e) = self
                .state
                .controller
                .player
                .support
                .and_then(|id| self.state.entities.get(&id))
            {
                self.state.controller.player.support_velocity = super::vec3(
                    self.state.bodies[e.body]
                        .velocity_at_point(vector(self.state.controller.player.feet)),
                );
            }
        }
    }
    pub(crate) fn update_events(&mut self) {
        let shape = self.state.colliders[self.state.controller.collider].shape();
        let pose = *self.state.bodies[self.state.controller.body].position();
        let mask = super::QueryMask {
            sensors: true,
            ..Default::default()
        };
        let sensors: BTreeSet<_> = self
            .queries(mask)
            .intersect_shape(pose, shape)
            .filter(|(_, c)| c.is_sensor())
            .map(|(_, c)| c.user_data as u32)
            .collect();
        let entered: Vec<_> = sensors
            .difference(&self.state.controller.sensors)
            .copied()
            .collect();
        let exited: Vec<_> = self
            .state
            .controller
            .sensors
            .difference(&sensors)
            .copied()
            .collect();
        for entity in entered {
            self.emit(Event::SensorEntered { entity });
        }
        for entity in exited {
            self.emit(Event::SensorExited { entity });
        }
        self.state.controller.sensors = sensors;
    }
    pub(crate) fn update_contact_events(&mut self) {
        self.scratch_contacts.clear();
        self.scratch_contacts.extend(
            self.state
                .narrow
                .contact_pairs()
                .filter(|p| p.has_any_active_contact())
                .map(|p| {
                    let a = self.state.colliders[p.collider1].user_data as u32;
                    let b = self.state.colliders[p.collider2].user_data as u32;
                    (a.min(b), a.max(b))
                }),
        );
        self.scratch_contacts.sort_unstable();
        self.scratch_contacts.dedup();
        let old = &self.state.contacts;
        let new = &self.scratch_contacts;
        let mut a = 0;
        let mut b = 0;
        while a < old.len() || b < new.len() {
            let event = if a == old.len() || (b < new.len() && new[b] < old[a]) {
                let (x, y) = new[b];
                b += 1;
                Some(Event::ContactStarted { a: x, b: y })
            } else if b == new.len() || old[a] < new[b] {
                let (x, y) = old[a];
                a += 1;
                Some(Event::ContactEnded { a: x, b: y })
            } else {
                a += 1;
                b += 1;
                None
            };
            if let Some(event) = event {
                self.state.events.push(EventRecord {
                    tick: self.state.tick,
                    actor: None,
                    event,
                });
            }
        }
        std::mem::swap(&mut self.state.contacts, &mut self.scratch_contacts);
    }
}
pub(crate) fn look_dir(yaw: f32, pitch: f32) -> Vec3 {
    let cp = pitch.cos();
    Vec3::new(yaw.sin() * cp, pitch.sin(), yaw.cos() * cp).normalize_or_zero()
}
pub(crate) fn capsule(radius: f32, height: f32) -> rp::SharedShape {
    rp::SharedShape::capsule_y((height * 0.5 - radius).max(0.), radius)
}
pub(crate) fn groups(layers: u32, mask: u32) -> rp::InteractionGroups {
    rp::InteractionGroups::new(
        rp::Group::from_bits_retain(layers),
        rp::Group::from_bits_retain(mask),
        rp::InteractionTestMode::And,
    )
}
pub(crate) fn build_shape(spec: &ShapeSpec) -> Result<rp::SharedShape> {
    Ok(match spec {
        ShapeSpec::Compound { parts } => rp::SharedShape::compound(
            parts
                .iter()
                .map(|vertices| {
                    Ok((
                        rp::Pose::IDENTITY,
                        build_shape(&ShapeSpec::Convex {
                            vertices: vertices.clone(),
                        })?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?,
        ),
        ShapeSpec::Box { half } => rp::SharedShape::cuboid(half[0], half[1], half[2]),
        ShapeSpec::Sphere { radius } => rp::SharedShape::ball(*radius),
        ShapeSpec::Capsule { radius, height } => capsule(*radius, *height),
        ShapeSpec::Cylinder {
            half_height,
            radius,
        } => rp::SharedShape::cylinder(*half_height, *radius),
        ShapeSpec::Cone {
            half_height,
            radius,
        } => rp::SharedShape::cone(*half_height, *radius),
        ShapeSpec::Mesh {
            vertices,
            triangles,
        } => rp::SharedShape::trimesh_with_flags(
            vertices
                .iter()
                .map(|v| rp::Vector::from_array(*v))
                .collect(),
            triangles.clone(),
            rp::TriMeshFlags::FIX_INTERNAL_EDGES,
        )
        .map_err(|e| invalid(e.to_string()))?,
        ShapeSpec::Convex { vertices } => rp::SharedShape::convex_hull(
            &vertices
                .iter()
                .map(|v| rp::Vector::from_array(*v))
                .collect::<Vec<_>>(),
        )
        .ok_or_else(|| invalid("convex hull must have noncoplanar volume"))?,
    })
}
