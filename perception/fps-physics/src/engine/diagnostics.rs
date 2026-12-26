use super::{PlayerState, Simulation};
use crate::Vec3;
use serde::{Deserialize, Serialize};
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DebugLine {
    pub from: [f32; 3],
    pub to: [f32; 3],
    pub color: [f32; 3],
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DebugSweep {
    pub contacts: Vec<DebugContact>,
    pub actor: u32,
    pub origin: [f32; 3],
    pub desired: [f32; 3],
    pub actual: [f32; 3],
    pub hits: usize,
}
#[derive(Clone, Debug, Serialize)]
pub struct DebugActor {
    pub id: u32,
    pub radius: f32,
    pub state: PlayerState,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DebugContact {
    pub a: u32,
    pub b: u32,
    pub point: [f32; 3],
    pub normal: [f32; 3],
}
#[derive(Debug, Serialize)]
pub struct DebugFrame {
    pub penetrations: Vec<DebugPenetration>,
    pub tick: u64,
    pub actors: Vec<DebugActor>,
    pub contacts: Vec<DebugContact>,
    pub sweeps: Vec<DebugSweep>,
    pub lines: Vec<DebugLine>,
    pub truncated: bool,
}
#[derive(Clone, Debug, Serialize)]
pub struct DebugPenetration {
    pub actor: u32,
    pub entity: u32,
    pub depth: f32,
    pub normal: [f32; 3],
}
impl Simulation {
    pub fn penetrations(&self, id: u32) -> super::Result<Vec<DebugPenetration>> {
        let c = self
            .context(id)
            .ok_or_else(|| super::missing("unknown actor id"))?;
        let shape = self.state.colliders[c.collider].shape();
        let pose = *self.state.bodies[c.body].position();
        let mut reports = Vec::new();
        for (_, collider) in self
            .queries(super::QueryMask {
                exclude: Some(id),
                include_player: true,
                ..Default::default()
            })
            .intersect_shape(pose, shape)
        {
            if let Ok(Some(contact)) = rapier3d::parry::query::contact(
                &pose,
                shape,
                collider.position(),
                collider.shape(),
                0.,
            ) {
                if contact.dist < -0.0001 {
                    reports.push(DebugPenetration {
                        actor: id,
                        entity: collider.user_data as u32,
                        depth: -contact.dist,
                        normal: contact.normal1.to_array(),
                    });
                }
            }
            if reports.len() >= 256 {
                break;
            }
        }
        Ok(reports)
    }
    pub fn set_diagnostics(&mut self, enabled: bool) {
        self.debug_enabled = enabled;
        if !enabled {
            self.debug_sweeps.clear();
        }
    }
    pub fn debug_frame(&self, max_lines: usize) -> DebugFrame {
        let max_lines = max_lines.min(20_000);
        let mut lines = Vec::new();
        let mut truncated = false;
        let mut line = |a: Vec3, b: Vec3, color: [f32; 3]| {
            if lines.len() < max_lines {
                lines.push(DebugLine {
                    from: a.to_array(),
                    to: b.to_array(),
                    color,
                });
            } else {
                truncated = true;
            }
        };
        let actors: Vec<_> = self
            .actor_ids()
            .into_iter()
            .map(|id| DebugActor {
                id,
                radius: self.state.config.radius,
                state: self.actor(id).expect("actor"),
            })
            .collect();
        for actor in &actors {
            let feet = Vec3::from_array(actor.state.feet);
            let r = actor.radius;
            let bottom = feet + Vec3::Y * r;
            let top = feet + Vec3::Y * (actor.state.height - r);
            for i in 0..16 {
                let a = i as f32 * std::f32::consts::TAU / 16.;
                let b = (i + 1) as f32 * std::f32::consts::TAU / 16.;
                let pa = Vec3::new(a.cos() * r, 0., a.sin() * r);
                let pb = Vec3::new(b.cos() * r, 0., b.sin() * r);
                line(bottom + pa, bottom + pb, [0.2, 0.9, 0.8]);
                line(top + pa, top + pb, [0.2, 0.9, 0.8]);
            }
            for axis in [Vec3::X, Vec3::Z] {
                for sign in [-1., 1.] {
                    line(
                        bottom + axis * r * sign,
                        top + axis * r * sign,
                        [0.2, 0.9, 0.8],
                    );
                }
                for i in 0..12 {
                    let a = i as f32 * std::f32::consts::PI / 12.;
                    let b = (i + 1) as f32 * std::f32::consts::PI / 12.;
                    line(
                        top + axis * a.cos() * r + Vec3::Y * a.sin() * r,
                        top + axis * b.cos() * r + Vec3::Y * b.sin() * r,
                        [0.2, 0.9, 0.8],
                    );
                    line(
                        bottom + axis * a.cos() * r - Vec3::Y * a.sin() * r,
                        bottom + axis * b.cos() * r - Vec3::Y * b.sin() * r,
                        [0.2, 0.9, 0.8],
                    );
                }
            }
            line(
                feet,
                feet + Vec3::from_array(actor.state.ground_normal) * 0.6,
                [0.3, 1., 0.3],
            );
        }
        let mut contacts = Vec::new();
        for pair in self.state.narrow.contact_pairs() {
            for m in pair.manifolds() {
                for c in &m.points {
                    let point = super::vec3(
                        *self.state.colliders[pair.collider1].position()
                            * (m.subshape_pos1()
                                .copied()
                                .unwrap_or(super::rp::Pose::IDENTITY)
                                * c.local_p1),
                    );
                    let normal = super::vec3(m.data.normal);
                    if contacts.len() < max_lines {
                        contacts.push(DebugContact {
                            a: self.state.colliders[pair.collider1].user_data as u32,
                            b: self.state.colliders[pair.collider2].user_data as u32,
                            point: point.to_array(),
                            normal: normal.to_array(),
                        });
                        line(point, point + normal * 0.35, [1., 0.5, 0.15]);
                    }
                }
            }
        }
        for sweep in &self.debug_sweeps {
            for contact in &sweep.contacts {
                let point = Vec3::from_array(contact.point);
                line(
                    point,
                    point + Vec3::from_array(contact.normal) * 0.4,
                    [1., 0.2, 0.2],
                );
            }
            let origin = Vec3::from_array(sweep.origin);
            line(
                origin,
                origin + Vec3::from_array(sweep.desired),
                [1., 0.2, 0.4],
            );
            line(
                origin,
                origin + Vec3::from_array(sweep.actual),
                [0.2, 0.6, 1.],
            );
        }
        for joint in self.state.joints.values() {
            if let (Some(e1), Some(e2)) = (
                self.state.entities.get(&joint.spec.entity1),
                self.state.entities.get(&joint.spec.entity2),
            ) {
                let p1 = self.state.bodies[e1.body].position();
                let p2 = self.state.bodies[e2.body].position();
                let a1 = super::vec3(*p1 * super::rp::Vector::from_array(joint.spec.anchor1));
                let a2 = super::vec3(*p2 * super::rp::Vector::from_array(joint.spec.anchor2));
                let c1 = super::vec3(p1.translation);
                let c2 = super::vec3(p2.translation);
                line(c1, a1, [0.95, 0.85, 0.2]);
                line(c2, a2, [0.95, 0.85, 0.2]);
                line(a1, a2, [1.0, 0.45, 0.2]);
            }
        }
        for proj in self.state.projectiles.values() {
            let p = Vec3::from_array(proj.position);
            let prev = Vec3::from_array(proj.prev_position);
            line(prev, p, proj.spec.color);
            let r = proj.spec.radius.max(0.06);
            line(p - Vec3::X * r, p + Vec3::X * r, proj.spec.color);
            line(p - Vec3::Y * r, p + Vec3::Y * r, proj.spec.color);
            line(p - Vec3::Z * r, p + Vec3::Z * r, proj.spec.color);
        }
        for (&zid, &zone) in &self.state.zones {
            let Some(ent) = self.state.entities.get(&zid) else {
                continue;
            };
            let aabb = self.state.colliders[ent.collider].compute_aabb();
            let color = match zone {
                super::ZoneEffect::Fluid { .. } => [0.15, 0.65, 1.0],
                super::ZoneEffect::Gravity { .. } => [0.75, 0.35, 1.0],
                super::ZoneEffect::Wind { .. } => [0.3, 1.0, 0.75],
                super::ZoneEffect::BouncePad { .. } => [0.45, 1.0, 0.2],
                super::ZoneEffect::Climbable { .. } => [1.0, 0.65, 0.15],
            };
            let min = Vec3::new(aabb.mins.x, aabb.mins.y, aabb.mins.z);
            let max = Vec3::new(aabb.maxs.x, aabb.maxs.y, aabb.maxs.z);
            let c = [
                Vec3::new(min.x, min.y, min.z),
                Vec3::new(max.x, min.y, min.z),
                Vec3::new(max.x, min.y, max.z),
                Vec3::new(min.x, min.y, max.z),
                Vec3::new(min.x, max.y, min.z),
                Vec3::new(max.x, max.y, min.z),
                Vec3::new(max.x, max.y, max.z),
                Vec3::new(min.x, max.y, max.z),
            ];
            for (i, j) in [
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 4),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
            ] {
                line(c[i], c[j], color);
            }
        }
        for vehicle in self.state.vehicles.values() {
            let Some(ent) = self.state.entities.get(&vehicle.spec.chassis_entity) else {
                continue;
            };
            let body = &self.state.bodies[ent.body];
            let c_pos = super::vec3(body.translation());
            let c_rot = glam::Quat::from_array(body.rotation().to_array());
            for (w_spec, w_rt) in vehicle.spec.wheels.iter().zip(&vehicle.wheels) {
                let mount = c_pos + c_rot * Vec3::from_array(w_spec.offset);
                let hub = Vec3::from_array(w_rt.state.hub_position);
                let comp = w_rt.state.compression.clamp(0.0, 1.0);
                let strut_color = if !w_rt.state.grounded {
                    [0.45, 0.55, 0.7]
                } else {
                    [comp, 1.0 - comp * 0.65, 0.2]
                };
                line(mount, hub, strut_color);
                if w_rt.state.grounded {
                    let pt = Vec3::from_array(w_rt.state.contact_point);
                    let n = Vec3::from_array(w_rt.state.contact_normal);
                    line(hub, pt, [0.8, 0.8, 0.85]);
                    line(
                        pt,
                        pt + n * (w_rt.state.load / 6000.0).clamp(0.1, 1.4),
                        [0.3, 1.0, 0.35],
                    );
                    let steer_rot = c_rot * glam::Quat::from_rotation_y(w_rt.state.steer_angle);
                    let fwd = steer_rot * Vec3::Z;
                    let right = steer_rot * Vec3::X;
                    let f_long = fwd * (w_rt.state.longitudinal_force / 4000.0).clamp(-1.8, 1.8);
                    let f_lat = right * (w_rt.state.lateral_force / 4000.0).clamp(-1.8, 1.8);
                    line(pt, pt + f_long, [1.0, 0.55, 0.15]);
                    line(pt, pt + f_lat, [0.15, 0.85, 1.0]);
                }
            }
        }
        DebugFrame {
            penetrations: self
                .actor_ids()
                .into_iter()
                .flat_map(|id| self.penetrations(id).unwrap_or_default())
                .take(1024)
                .collect(),
            tick: self.tick(),
            actors,
            contacts,
            sweeps: self.debug_sweeps.clone(),
            lines,
            truncated,
        }
    }
}
