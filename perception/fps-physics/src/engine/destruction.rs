use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::Vec3;

use super::{
    invalid,
    queries::QueryMask,
    scene::{bounded_vec, EntitySpec, Motion, MAX_ENTITIES},
    simulation::{Event, Simulation},
    vec3, Result,
};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ExplosionReport {
    pub center: [f32; 3],
    pub radius: f32,
    pub impulse: f32,
    pub affected_bodies: Vec<u32>,
    pub affected_actors: Vec<u32>,
    pub broken_entities: Vec<u32>,
    pub broken_joints: Vec<u32>,
}

impl Simulation {
    pub(crate) fn allocate_auto_id(&mut self) -> Option<u32> {
        let mut id = self.state.next_auto_id.max(1_000_000);
        while self.state.used_ids.contains(&id) || self.context(id).is_some() || id == 0 {
            id = id.checked_add(1)?;
        }
        self.state.next_auto_id = id.saturating_add(1);
        Some(id)
    }

    pub(crate) fn record_impact_for_breakable(&mut self, id: u32, impulse: f32) {
        if let Some(&limit) = self.state.breakables.get(&id) {
            if impulse.is_finite() && impulse > limit {
                self.state
                    .pending_breaks
                    .entry(id)
                    .and_modify(|prev| *prev = prev.max(impulse))
                    .or_insert(impulse);
            }
        }
    }

    pub fn explode(
        &mut self,
        center: [f32; 3],
        radius: f32,
        impulse: f32,
        occlusion: bool,
    ) -> Result<ExplosionReport> {
        bounded_vec(center, 100_000.0, "explosion center")?;
        if !radius.is_finite() || radius <= 0.0 || radius > 1000.0 {
            return Err(invalid("explosion radius outside (0..=1000]"));
        }
        if !impulse.is_finite() || !(0.0..=1_000_000.0).contains(&impulse) {
            return Err(invalid("explosion impulse outside 0..=1000000"));
        }

        self.emit(Event::Explosion {
            center,
            radius,
            impulse,
        });

        let c = Vec3::from_array(center);
        let mut report = ExplosionReport {
            center,
            radius,
            impulse,
            affected_bodies: Vec::new(),
            affected_actors: Vec::new(),
            broken_entities: Vec::new(),
            broken_joints: Vec::new(),
        };

        let mut candidate_ids = Vec::new();
        let ball = super::rp::Ball::new(radius);
        let pose = super::rp::Pose::from_translation(super::vector(c));
        for (_, col) in self
            .queries(QueryMask {
                sensors: false,
                include_player: false,
                ..Default::default()
            })
            .intersect_shape(pose, &ball)
        {
            let eid = col.user_data as u32;
            if self.state.entities.contains_key(&eid) {
                candidate_ids.push(eid);
            }
        }
        candidate_ids.sort_unstable();
        candidate_ids.dedup();

        let mut to_shatter: Vec<(u32, f32)> = Vec::new();
        let mut affected_set = BTreeSet::new();

        for id in candidate_ids {
            let Some(ent) = self.state.entities.get(&id) else {
                continue;
            };
            let Some(col) = self.state.colliders.get(ent.collider) else {
                continue;
            };
            let closest = col
                .shape()
                .project_point(col.position(), super::vector(c), true);
            let hit_point = vec3(closest.point);
            let body_pos = vec3(self.state.bodies[ent.body].translation());
            let dist = c.distance(hit_point);
            if dist >= radius {
                continue;
            }
            if occlusion && dist > 0.05 {
                let delta = hit_point - c;
                if let Ok(Some(occluder)) = self.raycast(
                    c,
                    delta * 0.99,
                    QueryMask {
                        sensors: false,
                        include_player: false,
                        ..Default::default()
                    },
                ) {
                    if occluder.entity != id && occluder.fraction < 0.96 {
                        continue;
                    }
                }
            }

            let atten = (1.0 - dist / radius).clamp(0.0, 1.0);
            let blast_imp = impulse * atten;
            let raw_dir = body_pos - c;
            let dir = if raw_dir.length_squared() > 1e-6 {
                raw_dir.normalize()
            } else {
                let pt_dir = hit_point - c;
                if pt_dir.length_squared() > 1e-6 {
                    pt_dir.normalize()
                } else {
                    Vec3::Y
                }
            };

            if ent.spec.motion == Motion::Dynamic {
                let _ = self.apply_impulse_at_point(id, dir * blast_imp, hit_point);
                report.affected_bodies.push(id);
                affected_set.insert(id);
            }

            if let Some(&limit) = self.state.breakables.get(&id) {
                if blast_imp >= limit {
                    to_shatter.push((id, blast_imp));
                }
            }
        }

        // Apply explosion impulse to actors (player 0 and secondary actors).
        let mut actor_ids = Vec::with_capacity(self.state.actors.len() + 1);
        actor_ids.push(self.state.controller.id);
        actor_ids.extend(self.state.actors.keys().copied());
        actor_ids.sort_unstable();

        for actor_id in actor_ids {
            let Some(ctx) = self.context(actor_id) else {
                continue;
            };
            let actor_center = ctx.player.feet + Vec3::Y * (ctx.player.height * 0.5);
            let dist = c.distance(actor_center);
            if dist >= radius {
                continue;
            }
            if occlusion && dist > 0.1 {
                let delta = actor_center - c;
                if let Ok(Some(occluder)) = self.raycast(
                    c,
                    delta * 0.98,
                    QueryMask {
                        sensors: false,
                        include_player: true,
                        exclude: Some(actor_id),
                        ..Default::default()
                    },
                ) {
                    if self.state.entities.contains_key(&occluder.entity)
                        && occluder.fraction < 0.95
                    {
                        continue;
                    }
                }
            }
            let atten = (1.0 - dist / radius).clamp(0.0, 1.0);
            let dir = {
                let d = actor_center - c;
                if d.length_squared() > 1e-6 {
                    d.normalize()
                } else {
                    Vec3::Y
                }
            };
            let dv = dir * ((impulse / self.state.config.mass.max(1.0)) * atten);
            self.apply_actor_velocity_delta(actor_id, dv);
            report.affected_actors.push(actor_id);
        }

        // Break joints directly overloaded by blast or attached to shattering bodies.
        let shatter_ids: BTreeSet<u32> = to_shatter.iter().map(|(id, _)| *id).collect();
        let joint_ids: Vec<u32> = self.state.joints.keys().copied().collect();
        for jid in joint_ids {
            let Some(j) = self.state.joints.get(&jid) else {
                continue;
            };
            let attached_broken =
                shatter_ids.contains(&j.spec.entity1) || shatter_ids.contains(&j.spec.entity2);
            let overload = if let Some(limit) = j.spec.break_impulse {
                let e1_pos = self
                    .state
                    .entities
                    .get(&j.spec.entity1)
                    .map(|e| vec3(self.state.bodies[e.body].translation()))
                    .unwrap_or(c);
                let dist = c.distance(e1_pos);
                let imp_here = if dist < radius {
                    impulse * (1.0 - dist / radius).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (imp_here >= limit) || attached_broken && affected_set.contains(&j.spec.entity1)
            } else {
                false
            };
            if overload || attached_broken {
                if let Some(removed) = self.state.joints.remove(&jid) {
                    self.state.impulse_joints.remove(removed.handle, true);
                    self.emit(Event::JointBroken {
                        id: jid,
                        impulse: j_impulse_or(&removed.spec.break_impulse, impulse),
                    });
                    report.broken_joints.push(jid);
                }
            }
        }

        for (id, imp) in to_shatter {
            if self.shatter_entity(id, imp) {
                report.broken_entities.push(id);
            }
        }

        Ok(report)
    }

    pub(crate) fn check_breakable_entities(&mut self) {
        if self.state.breakables.is_empty() && self.state.pending_breaks.is_empty() {
            return;
        }
        let mut to_shatter: Vec<(u32, f32)> = std::mem::take(&mut self.state.pending_breaks)
            .into_iter()
            .collect();
        let breakable_entries: Vec<(u32, f32)> = self
            .state
            .breakables
            .iter()
            .map(|(&id, &lim)| (id, lim))
            .collect();

        for (id, limit) in breakable_entries {
            if to_shatter.iter().any(|&(existing, _)| existing == id) {
                continue;
            }
            let Some(ent) = self.state.entities.get(&id) else {
                continue;
            };
            let mut max_imp = 0.0f32;
            for pair in self.state.narrow.contact_pairs_with(ent.collider) {
                if pair.has_any_active_contact() {
                    let mag = pair.total_impulse_magnitude();
                    if mag.is_finite() {
                        max_imp = max_imp.max(mag);
                    }
                }
            }
            if max_imp > limit {
                to_shatter.push((id, max_imp));
            }
        }

        to_shatter.sort_unstable_by_key(|&(id, _)| id);
        for (id, imp) in to_shatter {
            self.shatter_entity(id, imp);
        }
    }

    pub(crate) fn shatter_entity(&mut self, id: u32, impulse: f32) -> bool {
        let Some(ent) = self.state.entities.get(&id) else {
            return false;
        };
        let body = &self.state.bodies[ent.body];
        let pos = vec3(body.translation());
        let rot_arr = body.rotation().to_array();
        let rot = glam::Quat::from_array(rot_arr);
        let linvel = vec3(body.linvel());
        let angvel = vec3(body.angvel());
        let local_aabb = self.state.colliders[ent.collider]
            .shape()
            .compute_local_aabb();
        let full_half = Vec3::new(
            ((local_aabb.maxs.x - local_aabb.mins.x) * 0.5).clamp(0.06, 20.0),
            ((local_aabb.maxs.y - local_aabb.mins.y) * 0.5).clamp(0.06, 20.0),
            ((local_aabb.maxs.z - local_aabb.mins.z) * 0.5).clamp(0.06, 20.0),
        );
        let friction = ent.spec.friction;
        let restitution = ent.spec.restitution;
        let density = ent.spec.density;
        let linear_damping = ent.spec.linear_damping;
        let angular_damping = ent.spec.angular_damping;
        let gravity_scale = ent.spec.gravity_scale;
        let ccd = ent.spec.ccd;
        let layers = ent.spec.layers;
        let collides_with = ent.spec.collides_with;
        let base_color = ent.spec.color;

        if self.remove_entity(id).is_err() {
            return false;
        }

        let shard_half = Vec3::new(
            (full_half.x * 0.48).max(0.03),
            (full_half.y * 0.48).max(0.03),
            (full_half.z * 0.96).max(0.03),
        );
        let offsets = if full_half.y >= full_half.z {
            [
                Vec3::new(-full_half.x * 0.5, -full_half.y * 0.5, 0.0),
                Vec3::new(full_half.x * 0.5, -full_half.y * 0.5, 0.0),
                Vec3::new(-full_half.x * 0.5, full_half.y * 0.5, 0.0),
                Vec3::new(full_half.x * 0.5, full_half.y * 0.5, 0.0),
            ]
        } else {
            [
                Vec3::new(-full_half.x * 0.5, 0.0, -full_half.z * 0.5),
                Vec3::new(full_half.x * 0.5, 0.0, -full_half.z * 0.5),
                Vec3::new(-full_half.x * 0.5, 0.0, full_half.z * 0.5),
                Vec3::new(full_half.x * 0.5, 0.0, full_half.z * 0.5),
            ]
        };
        let actual_half = if full_half.y >= full_half.z {
            shard_half
        } else {
            Vec3::new(
                (full_half.x * 0.48).max(0.03),
                (full_half.y * 0.96).max(0.03),
                (full_half.z * 0.48).max(0.03),
            )
        };

        let mut shard_ids = Vec::new();
        for (idx, local_off) in offsets.into_iter().enumerate() {
            if self.state.entities.len() >= MAX_ENTITIES {
                break;
            }
            let Some(shard_id) = self.allocate_auto_id() else {
                break;
            };
            let world_off = rot * local_off;
            let sep_dir = if world_off.length_squared() > 1e-6 {
                world_off.normalize()
            } else {
                Vec3::Y
            };
            let shard_vel = linvel + angvel.cross(world_off) + sep_dir * (0.75 + 0.15 * idx as f32);
            let tint = (0.85 + 0.05 * idx as f32).min(1.0);
            let mut spec = EntitySpec::cuboid(
                shard_id,
                (pos + world_off).to_array(),
                actual_half.to_array(),
            );
            spec.rotation = rot_arr;
            spec.motion = Motion::Dynamic;
            spec.linear_velocity = shard_vel.clamp_length_max(199.0).to_array();
            spec.angular_velocity = angvel.clamp_length_max(19.0).to_array();
            spec.friction = friction;
            spec.restitution = restitution;
            spec.density = density;
            spec.linear_damping = linear_damping;
            spec.angular_damping = angular_damping;
            spec.gravity_scale = gravity_scale;
            spec.ccd = ccd;
            spec.layers = layers;
            spec.collides_with = collides_with;
            spec.color = [
                (base_color[0] * tint).clamp(0.0, 1.0),
                (base_color[1] * tint).clamp(0.0, 1.0),
                (base_color[2] * tint).clamp(0.0, 1.0),
            ];
            if self.add_entity(spec).is_ok() {
                shard_ids.push(shard_id);
            }
        }

        self.emit(Event::Broken {
            id,
            impulse,
            shards: shard_ids,
        });
        true
    }
}

fn j_impulse_or(limit: &Option<f32>, fallback: f32) -> f32 {
    limit.unwrap_or(fallback)
}
