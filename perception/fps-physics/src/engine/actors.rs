use super::simulation::{capsule, groups, Player};
use super::{invalid, missing, rp, vector, Config, PlayerState, Result, Simulation, DT};
use crate::{Action, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
pub const MAX_ACTORS: usize = 64;
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ActorSpec {
    pub id: u32,
    pub spawn: [f32; 3],
    #[serde(default)]
    pub yaw: f32,
    #[serde(default = "actor_color")]
    pub color: [f32; 3],
}
fn actor_color() -> [f32; 3] {
    [0.15, 0.85, 0.7]
}
impl ActorSpec {
    pub fn new(id: u32, spawn: [f32; 3]) -> Self {
        Self {
            id,
            spawn,
            yaw: 0.,
            color: actor_color(),
        }
    }
    pub fn validate(&self) -> Result<()> {
        if self.id == 0 {
            return Err(invalid("actor 0 is the primary actor"));
        }
        super::scene::bounded_vec(self.spawn, 10_000., "actor spawn")?;
        Action {
            yaw: self.yaw,
            ..Default::default()
        }
        .validate()
        .map_err(invalid)?;
        if self
            .color
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.).contains(v))
        {
            return Err(invalid("actor color outside 0..=1"));
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActorAction {
    pub id: u32,
    pub action: Action,
}
#[derive(Clone, Debug, Serialize)]
pub struct ActorView {
    pub id: u32,
    pub state: PlayerState,
}
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Controller {
    pub id: u32,
    pub player: Player,
    pub body: rp::RigidBodyHandle,
    pub collider: rp::ColliderHandle,
    pub sensors: BTreeSet<u32>,
    pub pending_carry: Vec3,
    pub pending_support: Option<u32>,
    pub before: Vec3,
    pub color: [f32; 3],
}
impl Simulation {
    pub(crate) fn context(&self, id: u32) -> Option<&Controller> {
        if self.state.controller.id == id {
            Some(&self.state.controller)
        } else if id == 0 {
            self.state.actors.get(&self.state.controller.id)
        } else {
            self.state.actors.get(&id)
        }
    }
    pub(crate) fn context_mut(&mut self, id: u32) -> Option<&mut Controller> {
        if self.state.controller.id == id {
            Some(&mut self.state.controller)
        } else if id == 0 {
            self.state.actors.get_mut(&self.state.controller.id)
        } else {
            self.state.actors.get_mut(&id)
        }
    }
    pub(crate) fn apply_actor_velocity_delta(&mut self, id: u32, delta: Vec3) {
        if let Some(c) = self.context_mut(id) {
            c.player.velocity += delta;
            if delta.y > 0.25 {
                c.player.grounded = false;
                c.player.support = None;
                c.player.coyote = 0;
            }
        }
    }
    // The active controller is a private workspace. Swap it back before returning;
    // no world/body data is cloned and public checkpoints occur only between ticks.
    pub(crate) fn with_actor<R>(&mut self, id: u32, f: impl FnOnce(&mut Self) -> R) -> R {
        if id == 0 {
            return f(self);
        }
        std::mem::swap(
            &mut self.state.controller,
            self.state.actors.get_mut(&id).expect("validated actor"),
        );
        let result = f(self);
        std::mem::swap(
            &mut self.state.controller,
            self.state.actors.get_mut(&id).expect("validated actor"),
        );
        result
    }
    pub fn actor_ids(&self) -> Vec<u32> {
        std::iter::once(0)
            .chain(self.state.actors.keys().copied())
            .collect()
    }
    pub fn actor(&self, id: u32) -> Result<PlayerState> {
        let c = self
            .context(id)
            .ok_or_else(|| missing("unknown actor id"))?;
        Ok(view(&c.player, &self.state.config))
    }
    pub fn actor_eye(&self, id: u32) -> Result<Vec3> {
        let c = self
            .context(id)
            .ok_or_else(|| missing("unknown actor id"))?;
        Ok(c.player.feet + Vec3::Y * (c.player.height - 0.15))
    }
    pub fn add_actor(&mut self, spec: ActorSpec) -> Result<()> {
        spec.validate()?;
        if self.state.actors.len() + 1 >= MAX_ACTORS
            || self.state.used_ids.contains(&spec.id)
            || self.state.used_ids.len() >= 100_000
        {
            return Err(invalid("actor capacity reached or ID already used"));
        }
        let saved = self.snapshot();
        let feet = Vec3::from_array(spec.spawn);
        let height = self.state.config.standing_height;
        let player = Player {
            feet,
            velocity: Vec3::ZERO,
            actual_velocity: Vec3::ZERO,
            height,
            grounded: false,
            normal: Vec3::Y,
            support: None,
            support_velocity: Vec3::ZERO,
            yaw: spec.yaw,
            pitch: 0.,
            jump_held: false,
            buffer: 0,
            coyote: 0,
            dash_held: false,
            dash_remaining: 0,
            dash_cooldown: 0,
            dash_dir: Vec3::Z,
            extra_jumps_left: self.state.config.extra_jumps,
            slide_ticks: 0,
            swimming: false,
            climbing: false,
            wall_normal: None,
            wall_entity: None,
            wall_running: false,
            grab_held: false,
            held_entity: None,
        };
        let body = self.state.bodies.insert(
            rp::RigidBodyBuilder::kinematic_position_based()
                .translation(vector(feet + Vec3::Y * height * 0.5))
                .locked_axes(rp::LockedAxes::ROTATION_LOCKED),
        );
        let collider = self.state.colliders.insert_with_parent(
            rp::ColliderBuilder::new(capsule(self.state.config.radius, height))
                .user_data(spec.id as u128)
                .friction(0.)
                .collision_groups(groups(
                    super::scene::PLAYER_LAYER,
                    self.state.config.collision_mask,
                )),
            body,
            &mut self.state.bodies,
        );
        self.state.actors.insert(
            spec.id,
            Controller {
                id: spec.id,
                player,
                body,
                collider,
                sensors: BTreeSet::new(),
                pending_carry: Vec3::ZERO,
                pending_support: None,
                before: feet,
                color: spec.color,
            },
        );
        self.state.used_ids.insert(spec.id);
        self.refresh_all_queries();
        if let Err(error) = self.with_actor(spec.id, |sim| sim.resolve_spawn()) {
            self.restore(&saved);
            return Err(error);
        }
        self.bump_render_key(&rmp_serde::to_vec(&spec).map_err(|e| invalid(e.to_string()))?);
        Ok(())
    }
    pub fn remove_actor(&mut self, id: u32) -> Result<()> {
        if id == 0 {
            return Err(invalid("primary actor cannot be removed"));
        }
        let c = self
            .state
            .actors
            .remove(&id)
            .ok_or_else(|| missing("unknown actor id"))?;
        self.state.bodies.remove(
            c.body,
            &mut self.state.islands,
            &mut self.state.colliders,
            &mut self.state.impulse_joints,
            &mut self.state.multibody_joints,
            &mut self.state.soft_bodies,
            true,
        );
        self.state.broad = rp::BroadPhaseBvh::new();
        self.bump_render_key(&id.to_le_bytes());
        self.refresh_all_queries();
        Ok(())
    }
    pub fn step_actors(&mut self, actions: &[ActorAction]) -> Result<()> {
        if self.state.tick == u64::MAX {
            return Err(invalid("tick overflow"));
        }
        if actions.len() > MAX_ACTORS {
            return Err(invalid("too many actor actions"));
        }
        for (i, input) in actions.iter().enumerate() {
            input.action.validate().map_err(invalid)?;
            if self.context(input.id).is_none() {
                return Err(missing("unknown actor id"));
            }
            if actions[..i].iter().any(|a| a.id == input.id) {
                return Err(invalid("duplicate actor action"));
            }
        }
        self.state.tick += 1;
        self.state.events.clear();
        self.debug_sweeps.clear();
        self.prepare_platforms();
        self.apply_volumes_and_conveyors();
        self.step_vehicles();
        let mut ids = [0u32; MAX_ACTORS];
        let count = self.state.actors.len() + 1;
        for (i, &id) in self.state.actors.keys().enumerate() {
            ids[i + 1] = id;
        }
        for &id in &ids[..count] {
            let action = actions.iter().find(|a| a.id == id).map_or_else(
                || {
                    let ctx = self.context(id).expect("actor");
                    Action {
                        yaw: ctx.player.yaw,
                        pitch: ctx.player.pitch,
                        ..Default::default()
                    }
                },
                |a| a.action,
            );
            self.with_actor(id, |sim| {
                sim.state.controller.before = sim.state.controller.player.feet;
                if let Some(e) = sim
                    .state
                    .controller
                    .player
                    .support
                    .and_then(|id| sim.state.entities.get(&id))
                {
                    sim.state.controller.player.support_velocity = super::vec3(
                        sim.state.bodies[e.body]
                            .velocity_at_point(vector(sim.state.controller.player.feet)),
                    );
                }
                sim.move_player(action);
                // Publish the target collider to subsequent controllers. IDs have a stable
                // priority, so two kinematic capsules cannot move through one another.
                let center = vector(
                    sim.state.controller.player.feet
                        + Vec3::Y * (sim.state.controller.player.height * 0.5),
                );
                let h = sim.state.controller.collider;
                sim.state.bodies[sim.state.controller.body].set_translation(center, true);
                sim.state
                    .bodies
                    .propagate_modified_body_positions_to_colliders(&mut sim.state.colliders);
                sim.state.broad.set_aabb(
                    &Self::parameters(),
                    h,
                    sim.state.colliders[h].compute_aabb(),
                );
            });
        }
        // Attached collider poses belong to the body. Restore each start pose for
        // integration, retaining the planned end as its kinematic target.
        for &id in &ids[..count] {
            self.with_actor(id, |sim| {
                let c = &sim.state.controller;
                let offset = Vec3::Y * c.player.height * 0.5;
                let body = &mut sim.state.bodies[c.body];
                body.set_translation(vector(c.before + offset), true);
                body.set_next_kinematic_translation(vector(c.player.feet + offset));
            });
        }
        self.refresh_actor_queries();
        self.physics_step();
        for &id in &ids[..count] {
            self.with_actor(id, |sim| {
                sim.finish_player();
                sim.state.controller.player.actual_velocity =
                    (sim.state.controller.player.feet - sim.state.controller.before) / DT;
                sim.update_events();
            });
        }
        self.update_contact_events();
        self.check_breakable_entities();
        self.check_breakable_joints();
        self.step_projectiles();
        Ok(())
    }
    pub fn observe_actor(&self, id: u32) -> Result<super::Observation> {
        let player = self.actor(id)?;
        let eye = self.actor_eye(id)?;
        let ranges = std::array::from_fn(|i| {
            let angle = player.yaw + i as f32 * std::f32::consts::FRAC_PI_4;
            self.raycast(
                eye,
                Vec3::new(angle.sin(), 0., angle.cos()) * self.state.config.sensor_range,
                super::QueryMask {
                    exclude: Some(id),
                    include_player: true,
                    ..Default::default()
                },
            )
            .ok()
            .flatten()
            .map_or(self.state.config.sensor_range, |h| h.distance)
        });
        let mut observation = self.observe();
        observation.player = player;
        observation.ranges = ranges;
        Ok(observation)
    }
    fn refresh_actor_queries(&mut self) {
        self.state
            .bodies
            .propagate_modified_body_positions_to_colliders(&mut self.state.colliders);
        let params = Self::parameters();
        for h in std::iter::once(self.state.controller.collider)
            .chain(self.state.actors.values().map(|c| c.collider))
        {
            self.state
                .broad
                .set_aabb(&params, h, self.state.colliders[h].compute_aabb());
        }
    }
}
#[cfg(feature = "viewer")]
#[derive(Clone)]
pub(crate) struct VisualSpec {
    pub id: u32,
    pub shape: super::ShapeSpec,
    pub motion: super::Motion,
}
impl Simulation {
    pub(crate) fn bump_render_key(&mut self, data: &[u8]) {
        let mut hash = blake3::Hasher::new();
        hash.update(&self.state.render_key);
        hash.update(data);
        self.state.render_key = *hash.finalize().as_bytes();
    }
    #[cfg(feature = "viewer")]
    pub(crate) fn visuals(&self) -> Vec<VisualSpec> {
        let mut visuals: Vec<_> = self
            .state
            .entities
            .values()
            .filter(|e| !e.spec.sensor)
            .map(|e| VisualSpec {
                id: e.spec.id,
                shape: e.spec.shape.clone(),
                motion: e.spec.motion,
            })
            .collect();
        for id in self.actor_ids() {
            visuals.push(VisualSpec {
                id,
                shape: super::ShapeSpec::Capsule {
                    radius: self.config().radius,
                    height: self.config().standing_height,
                },
                motion: super::Motion::Kinematic,
            });
        }
        visuals
    }
    #[cfg(feature = "viewer")]
    pub(crate) fn visual_color(&self, id: u32) -> [f32; 3] {
        self.context(id)
            .map_or_else(|| self.state.entities[&id].spec.color, |c| c.color)
    }
    #[cfg(feature = "viewer")]
    pub(crate) fn visual_material(&self, id: u32) -> (super::TextureKind, f32, f32) {
        if self.context(id).is_some() {
            return (super::TextureKind::Solid, 1.0, 1.0);
        }
        let spec = &self.state.entities[&id].spec;
        if let Some(zone) = spec.zone {
            match zone {
                super::ZoneEffect::Fluid { .. } => {
                    (super::TextureKind::Water, spec.texture_scale, 0.42)
                }
                super::ZoneEffect::Gravity { .. } => {
                    (super::TextureKind::Grid, spec.texture_scale, 0.22)
                }
                super::ZoneEffect::Wind { .. } => {
                    (super::TextureKind::Hazard, spec.texture_scale, 0.20)
                }
                super::ZoneEffect::BouncePad { .. } => {
                    (super::TextureKind::Hazard, spec.texture_scale, 0.35)
                }
                super::ZoneEffect::Climbable { .. } => {
                    (super::TextureKind::Metal, spec.texture_scale, 0.55)
                }
            }
        } else {
            (spec.texture, spec.texture_scale, 1.0)
        }
    }
    #[cfg(feature = "viewer")]
    pub(crate) fn zone_visuals(&self) -> Vec<VisualSpec> {
        self.state
            .entities
            .values()
            .filter(|e| e.spec.sensor && e.spec.zone.is_some())
            .map(|e| VisualSpec {
                id: e.spec.id,
                shape: e.spec.shape.clone(),
                motion: e.spec.motion,
            })
            .collect()
    }
}
fn view(p: &Player, c: &Config) -> PlayerState {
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
        crouched: p.height < c.standing_height,
        yaw: p.yaw,
    }
}
