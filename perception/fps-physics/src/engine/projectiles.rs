use serde::{Deserialize, Serialize};

use crate::Vec3;

use super::{
    invalid, missing,
    queries::QueryMask,
    scene::{bounded_vec, ShapeSpec, DT},
    simulation::{Event, Simulation},
    Result,
};

pub const MAX_PROJECTILES: usize = 512;

fn default_one() -> f32 {
    1.0
}
fn default_restitution() -> f32 {
    0.5
}
fn default_ttl() -> u32 {
    360
}
fn default_mask() -> u32 {
    u32::MAX
}
fn default_proj_color() -> [f32; 3] {
    [1.0, 0.72, 0.18]
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ProjectileSpec {
    pub id: u32,
    pub origin: [f32; 3],
    pub velocity: [f32; 3],
    #[serde(default)]
    pub radius: f32,
    #[serde(default = "default_one")]
    pub gravity_scale: f32,
    #[serde(default = "default_one")]
    pub mass: f32,
    #[serde(default = "default_restitution")]
    pub restitution: f32,
    #[serde(default)]
    pub max_bounces: u8,
    #[serde(default = "default_ttl")]
    pub ttl_ticks: u32,
    #[serde(default)]
    pub explosion_radius: Option<f32>,
    #[serde(default)]
    pub explosion_impulse: f32,
    #[serde(default)]
    pub explode_on_impact: bool,
    #[serde(default = "default_mask")]
    pub collision_mask: u32,
    #[serde(default)]
    pub exclude: Option<u32>,
    #[serde(default = "default_proj_color")]
    pub color: [f32; 3],
}

impl ProjectileSpec {
    pub fn validate(&self) -> Result<()> {
        if self.id == 0 {
            return Err(invalid("projectile id must be non-zero"));
        }
        bounded_vec(self.origin, 10_000.0, "projectile origin")?;
        bounded_vec(self.velocity, 500.0, "projectile velocity")?;
        if !self.radius.is_finite() || !(0.0..=5.0).contains(&self.radius) {
            return Err(invalid("projectile radius outside 0..=5"));
        }
        if !self.gravity_scale.is_finite() || !(-20.0..=20.0).contains(&self.gravity_scale) {
            return Err(invalid("projectile gravity_scale outside -20..=20"));
        }
        if !self.mass.is_finite() || !(0.001..=10_000.0).contains(&self.mass) {
            return Err(invalid("projectile mass outside 0.001..=10000"));
        }
        if !self.restitution.is_finite() || !(0.0..=1.0).contains(&self.restitution) {
            return Err(invalid("projectile restitution outside 0..=1"));
        }
        if !(1..=60_000).contains(&self.ttl_ticks) {
            return Err(invalid("projectile ttl_ticks outside 1..=60000"));
        }
        if let Some(r) = self.explosion_radius {
            if !r.is_finite() || !(0.05..=1000.0).contains(&r) {
                return Err(invalid("projectile explosion_radius outside 0.05..=1000"));
            }
        }
        if !self.explosion_impulse.is_finite()
            || !(0.0..=1_000_000.0).contains(&self.explosion_impulse)
        {
            return Err(invalid("projectile explosion_impulse outside 0..=1000000"));
        }
        if self
            .color
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err(invalid("projectile color channels must be in 0..=1"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ProjectileState {
    pub id: u32,
    pub position: [f32; 3],
    pub prev_position: [f32; 3],
    pub velocity: [f32; 3],
    pub radius: f32,
    pub remaining_ticks: u32,
    pub bounces_done: u8,
    pub color: [f32; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Projectile {
    pub(crate) spec: ProjectileSpec,
    pub(crate) position: [f32; 3],
    pub(crate) prev_position: [f32; 3],
    pub(crate) velocity: [f32; 3],
    pub(crate) remaining_ticks: u32,
    pub(crate) bounces_done: u8,
}

impl Simulation {
    pub fn spawn_projectile(&mut self, spec: ProjectileSpec) -> Result<()> {
        spec.validate()?;
        if self.state.projectiles.len() >= MAX_PROJECTILES {
            return Err(invalid(format!(
                "projectile count exceeds MAX_PROJECTILES ({MAX_PROJECTILES})"
            )));
        }
        if self.state.projectiles.contains_key(&spec.id) {
            return Err(invalid(format!("projectile id {} already exists", spec.id)));
        }
        if let Some(ex) = spec.exclude {
            if self.context(ex).is_none() && !self.state.entities.contains_key(&ex) {
                return Err(missing("projectile exclude entity does not exist"));
            }
        }
        let proj = Projectile {
            position: spec.origin,
            prev_position: spec.origin,
            velocity: spec.velocity,
            remaining_ticks: spec.ttl_ticks,
            bounces_done: 0,
            spec,
        };
        self.state.projectiles.insert(proj.spec.id, proj);
        Ok(())
    }

    pub fn remove_projectile(&mut self, id: u32) -> Result<()> {
        if self.state.projectiles.remove(&id).is_none() {
            return Err(missing(format!("unknown projectile {id}")));
        }
        Ok(())
    }

    pub fn projectiles(&self) -> Vec<ProjectileState> {
        self.state
            .projectiles
            .values()
            .map(|p| ProjectileState {
                id: p.spec.id,
                position: p.position,
                prev_position: p.prev_position,
                velocity: p.velocity,
                radius: p.spec.radius,
                remaining_ticks: p.remaining_ticks,
                bounces_done: p.bounces_done,
                color: p.spec.color,
            })
            .collect()
    }

    pub(crate) fn step_projectiles(&mut self) {
        if self.state.projectiles.is_empty() {
            return;
        }
        let ids: Vec<u32> = self.state.projectiles.keys().copied().collect();
        let g = self.state.config.gravity;

        for id in ids {
            let Some(mut p) = self.state.projectiles.remove(&id) else {
                continue;
            };
            if p.remaining_ticks == 0 {
                if let Some(r) = p.spec.explosion_radius {
                    let _ = self.explode(p.position, r, p.spec.explosion_impulse, true);
                }
                continue;
            }
            p.remaining_ticks -= 1;
            p.prev_position = p.position;
            let mut vel = Vec3::from_array(p.velocity);
            vel.y -= g * p.spec.gravity_scale * DT;
            let start = Vec3::from_array(p.position);
            let delta = vel * DT;

            if delta.length_squared() < 1e-12 {
                p.velocity = vel.to_array();
                self.state.projectiles.insert(id, p);
                continue;
            }

            let mask = QueryMask {
                layers: p.spec.collision_mask,
                sensors: false,
                include_player: true,
                exclude: p.spec.exclude.filter(|ex| {
                    self.context(*ex).is_some() || self.state.entities.contains_key(ex)
                }),
                motion: None,
            };
            let hit = if p.spec.radius > 0.0 {
                self.shapecast(
                    &ShapeSpec::Sphere {
                        radius: p.spec.radius,
                    },
                    start,
                    [0.0, 0.0, 0.0, 1.0],
                    delta,
                    mask,
                )
                .ok()
                .flatten()
            } else {
                self.raycast(start, delta, mask).ok().flatten()
            };

            let Some(hit) = hit else {
                p.position = (start + delta).to_array();
                p.velocity = vel.to_array();
                self.state.projectiles.insert(id, p);
                continue;
            };

            let normal = Vec3::from_array(hit.normal).normalize_or_zero();
            let hit_center = if p.spec.radius > 0.0 {
                start + delta * hit.fraction
            } else {
                Vec3::from_array(hit.point)
            };
            self.emit(Event::ProjectileHit {
                id,
                entity: Some(hit.entity),
                position: hit.point,
                normal: hit.normal,
                bounce: p.bounces_done,
            });

            // Transfer linear impulse to the hit entity or actor.
            let impact_impulse = vel * p.spec.mass;
            if self.state.entities.contains_key(&hit.entity) {
                let _ = self.apply_impulse_at_point(
                    hit.entity,
                    impact_impulse,
                    Vec3::from_array(hit.point),
                );
                self.record_impact_for_breakable(hit.entity, impact_impulse.length());
            } else {
                let dv = impact_impulse / self.state.config.mass.max(1.0);
                self.apply_actor_velocity_delta(hit.entity, dv);
            }

            if p.spec.explode_on_impact {
                if let Some(r) = p.spec.explosion_radius {
                    let blast_pos =
                        (hit_center + normal * (p.spec.radius.max(0.03) + 0.02)).to_array();
                    let _ = self.explode(blast_pos, r, p.spec.explosion_impulse, true);
                    continue;
                }
            }

            if p.bounces_done < p.spec.max_bounces {
                let vn = vel.dot(normal);
                if vn < 0.0 {
                    vel -= (1.0 + p.spec.restitution) * vn * normal;
                }
                let bounced_pos = hit_center + normal * (p.spec.radius.max(0.01) + 0.01);
                p.position = bounced_pos.to_array();
                p.velocity = vel.to_array();
                p.bounces_done = p.bounces_done.saturating_add(1);
                self.state.projectiles.insert(id, p);
            } else if p.spec.explosion_radius.is_some() {
                // Fuse grenade that ran out of bounces rests cleanly until timer expires.
                p.position = (hit_center + normal * (p.spec.radius.max(0.01) + 0.01)).to_array();
                p.velocity = [0.0; 3];
                self.state.projectiles.insert(id, p);
            }
        }
    }
}
