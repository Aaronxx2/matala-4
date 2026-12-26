use crate::Vec3;
use rapier3d::parry::query::intersection_test;

use super::{
    rp,
    scene::{ZoneEffect, DT},
    simulation::{Event, Simulation},
    vec3, vector,
};

#[derive(Clone, Debug, Default)]
pub(crate) struct ActorZoneSample {
    pub(crate) in_fluid: bool,
    pub(crate) fluid_density: f32,
    pub(crate) fluid_drag: f32,
    pub(crate) fluid_flow: Vec3,
    pub(crate) gravity_override: Option<Vec3>,
    pub(crate) wind_accel: Vec3,
    pub(crate) wind_drag: f32,
    pub(crate) bounce: Option<(u32, Vec3, bool)>,
    pub(crate) climb_speed: Option<f32>,
}

fn aabb_overlaps(a: &rp::Aabb, b: &rp::Aabb, pad: f32) -> bool {
    a.mins.x - pad <= b.maxs.x
        && a.maxs.x + pad >= b.mins.x
        && a.mins.y - pad <= b.maxs.y
        && a.maxs.y + pad >= b.mins.y
        && a.mins.z - pad <= b.maxs.z
        && a.maxs.z + pad >= b.mins.z
}

fn rotated_zone_vec(entity_collider: &rp::Collider, v: [f32; 3]) -> Vec3 {
    let raw = Vec3::from_array(v);
    let q = glam::Quat::from_array(entity_collider.position().rotation.to_array());
    q * raw
}

impl Simulation {
    pub(crate) fn sample_actor_zones(&self) -> ActorZoneSample {
        if self.state.zones.is_empty() {
            return ActorZoneSample::default();
        }
        let mut out = ActorZoneSample::default();
        let p = &self.state.controller.player;
        let c = &self.state.config;
        let center = p.feet + Vec3::Y * (p.height * 0.5);
        let pose = rp::Pose::from_translation(vector(center));
        let half_seg = ((p.height - c.radius * 2.0) * 0.5).max(0.0);
        let capsule = rp::Capsule::new_y(half_seg, c.radius);
        let climb_capsule = rp::Capsule::new_y(half_seg, c.radius + 0.14);
        let ext = Vec3::new(c.radius, p.height * 0.5, c.radius);
        let actor_aabb = rp::Aabb::new(vector(center - ext), vector(center + ext));

        for (&zone_id, &zone) in &self.state.zones {
            let Some(entity) = self.state.entities.get(&zone_id) else {
                continue;
            };
            let Some(zone_col) = self.state.colliders.get(entity.collider) else {
                continue;
            };
            let zone_aabb = zone_col.compute_aabb();
            let pad = if matches!(zone, ZoneEffect::Climbable { .. }) {
                0.15
            } else {
                0.0
            };
            if !aabb_overlaps(&actor_aabb, &zone_aabb, pad) {
                continue;
            }
            let test_shape: &dyn rp::Shape = if matches!(zone, ZoneEffect::Climbable { .. }) {
                &climb_capsule
            } else {
                &capsule
            };
            let hit = intersection_test(&pose, test_shape, zone_col.position(), zone_col.shape())
                .is_ok_and(|res| res.intersecting);
            if !hit {
                continue;
            }
            match zone {
                ZoneEffect::Fluid {
                    density,
                    linear_drag,
                    angular_drag: _,
                    flow,
                } => {
                    out.in_fluid = true;
                    out.fluid_density = out.fluid_density.max(density);
                    out.fluid_drag = out.fluid_drag.max(linear_drag);
                    out.fluid_flow += rotated_zone_vec(zone_col, flow);
                }
                ZoneEffect::Gravity { gravity } => {
                    out.gravity_override = Some(Vec3::from_array(gravity));
                }
                ZoneEffect::Wind { force, drag } => {
                    let accel = Vec3::from_array(force) / self.state.config.mass.max(1.0);
                    out.wind_accel += accel;
                    out.wind_drag = out.wind_drag.max(drag);
                }
                ZoneEffect::BouncePad {
                    velocity,
                    preserve_horizontal,
                } => {
                    out.bounce = Some((zone_id, Vec3::from_array(velocity), preserve_horizontal));
                }
                ZoneEffect::Climbable { speed } => {
                    out.climb_speed = Some(out.climb_speed.map_or(speed, |s| s.max(speed)));
                }
            }
        }
        out
    }

    pub(crate) fn apply_volumes_and_conveyors(&mut self) {
        self.apply_zones_to_bodies();
        self.apply_conveyors_to_bodies();
    }

    fn apply_zones_to_bodies(&mut self) {
        if self.state.zones.is_empty() {
            return;
        }
        let world_g = self.state.config.gravity;
        let zone_entries: Vec<(u32, ZoneEffect)> =
            self.state.zones.iter().map(|(&id, &z)| (id, z)).collect();
        let body_ids: Vec<u32> = self.state.entities.keys().copied().collect();
        let mut bounce_events = Vec::new();

        for id in body_ids {
            let Some(entity) = self.state.entities.get(&id) else {
                continue;
            };
            if entity.spec.motion != super::scene::Motion::Dynamic || entity.spec.sensor {
                continue;
            }
            let body_handle = entity.body;
            let col_handle = entity.collider;
            let density = entity.spec.density.max(0.01);
            let Some(body_col) = self.state.colliders.get(col_handle) else {
                continue;
            };
            let body_aabb = body_col.compute_aabb();
            let body_pose = *body_col.position();
            let body_shape = body_col.shared_shape().clone();

            for &(zone_id, zone) in &zone_entries {
                if zone_id == id {
                    continue;
                }
                let Some(zone_entity) = self.state.entities.get(&zone_id) else {
                    continue;
                };
                let Some(zone_col) = self.state.colliders.get(zone_entity.collider) else {
                    continue;
                };
                let zone_aabb = zone_col.compute_aabb();
                if !aabb_overlaps(&body_aabb, &zone_aabb, 0.0) {
                    continue;
                }
                let hit = intersection_test(
                    &body_pose,
                    body_shape.as_ref(),
                    zone_col.position(),
                    zone_col.shape(),
                )
                .is_ok_and(|r| r.intersecting);
                if !hit {
                    continue;
                }
                let zone_flow_world = match zone {
                    ZoneEffect::Fluid { flow, .. } => rotated_zone_vec(zone_col, flow),
                    _ => Vec3::ZERO,
                };
                let Some(body) = self.state.bodies.get_mut(body_handle) else {
                    continue;
                };
                let mass = body.mass();
                if mass <= 0.0 || !body.is_dynamic() {
                    continue;
                }
                match zone {
                    ZoneEffect::Fluid {
                        density: fluid_density,
                        linear_drag,
                        angular_drag,
                        flow: _,
                    } => {
                        let sub_y = (zone_aabb.maxs.y.min(body_aabb.maxs.y)
                            - zone_aabb.mins.y.max(body_aabb.mins.y))
                        .max(0.0);
                        let height = (body_aabb.maxs.y - body_aabb.mins.y).max(0.05);
                        let submerged = (sub_y / height).clamp(0.0, 1.0);
                        if submerged <= 0.0 {
                            continue;
                        }
                        let g_scale = body.gravity_scale();
                        let buoy_dv = Vec3::Y
                            * (world_g * g_scale * (fluid_density / density) * submerged * DT);
                        let lin = vec3(body.linvel());
                        let rel = lin - zone_flow_world;
                        let damp = (-linear_drag * submerged * DT).exp();
                        let new_lin = zone_flow_world + rel * damp + buoy_dv;
                        body.set_linvel(vector(new_lin), true);
                        let ang = vec3(body.angvel()) * (-angular_drag * submerged * DT).exp();
                        body.set_angvel(vector(ang), true);
                    }
                    ZoneEffect::Gravity { gravity } => {
                        let g_scale = body.gravity_scale();
                        let default_g = Vec3::new(0.0, -world_g, 0.0) * g_scale;
                        let target_g = Vec3::from_array(gravity) * g_scale;
                        let delta_v = (target_g - default_g) * DT;
                        body.apply_impulse(vector(delta_v * mass), true);
                    }
                    ZoneEffect::Wind { force, drag } => {
                        let wind_dv = (Vec3::from_array(force) / mass) * DT;
                        let damped = vec3(body.linvel()) * (-drag * DT).exp() + wind_dv;
                        body.set_linvel(vector(damped), true);
                    }
                    ZoneEffect::BouncePad {
                        velocity,
                        preserve_horizontal,
                    } => {
                        let target = Vec3::from_array(velocity);
                        let speed = target.length();
                        if speed > 1.0e-4 {
                            let dir = target / speed;
                            let vel = vec3(body.linvel());
                            if vel.dot(dir) < speed * 0.85 {
                                let next = if preserve_horizontal {
                                    Vec3::new(
                                        if target.x.abs() > 1e-4 {
                                            target.x
                                        } else {
                                            vel.x
                                        },
                                        target.y,
                                        if target.z.abs() > 1e-4 {
                                            target.z
                                        } else {
                                            vel.z
                                        },
                                    )
                                } else {
                                    target
                                };
                                body.set_linvel(vector(next), true);
                                bounce_events.push((Some(id), zone_id));
                            }
                        }
                    }
                    ZoneEffect::Climbable { .. } => {}
                }
            }
        }
        for (entity, zone) in bounce_events {
            self.emit(Event::Bounced { entity, zone });
        }
    }

    fn apply_conveyors_to_bodies(&mut self) {
        if self.state.conveyors.is_empty() {
            return;
        }
        let conveyor_ids: Vec<(u32, [f32; 3])> = self
            .state
            .conveyors
            .iter()
            .map(|(&id, &v)| (id, v))
            .collect();
        let mut updates: Vec<(rp::RigidBodyHandle, Vec3, f32)> = Vec::new();

        for (conv_id, local_vel) in conveyor_ids {
            let Some(conv_ent) = self.state.entities.get(&conv_id) else {
                continue;
            };
            if conv_ent.spec.sensor {
                continue;
            }
            let Some(conv_col) = self.state.colliders.get(conv_ent.collider) else {
                continue;
            };
            let world_vel = rotated_zone_vec(conv_col, local_vel);
            let belt_speed = world_vel.length();
            if belt_speed < 1.0e-5 {
                continue;
            }
            let belt_dir = world_vel / belt_speed;
            let conv_friction = conv_ent.spec.friction;

            for pair in self.state.narrow.contact_pairs_with(conv_ent.collider) {
                if !pair.has_any_active_contact() {
                    continue;
                }
                let other_handle = if pair.collider1 == conv_ent.collider {
                    pair.collider2
                } else {
                    pair.collider1
                };
                let Some(other_col) = self.state.colliders.get(other_handle) else {
                    continue;
                };
                let Some(other_body_handle) = other_col.parent() else {
                    continue;
                };
                let Some(body) = self.state.bodies.get(other_body_handle) else {
                    continue;
                };
                if !body.is_dynamic() {
                    continue;
                }
                let other_friction = other_col.friction();
                let grip = (conv_friction * other_friction).clamp(0.05, 1.5);
                let vel = vec3(body.linvel());
                let cur_along = vel.dot(belt_dir);
                let alpha = 1.0 - (-14.0 * grip * DT).exp();
                let dv = belt_dir * ((belt_speed - cur_along) * alpha);
                updates.push((other_body_handle, dv, body.mass()));
            }
        }

        for (body_handle, dv, mass) in updates {
            if let Some(body) = self.state.bodies.get_mut(body_handle) {
                if body.is_dynamic() {
                    body.apply_impulse(vector(dv * mass), true);
                }
            }
        }
    }
}
