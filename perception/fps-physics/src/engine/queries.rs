use super::{invalid, rp, vec3, vector, Motion, Result, ShapeSpec, Simulation};
use crate::Vec3;
use rapier3d::parry::query::ShapeCastOptions;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct QueryMask {
    pub layers: u32,
    pub sensors: bool,
    pub include_player: bool,
    pub exclude: Option<u32>,
    pub motion: Option<Motion>,
}
impl Default for QueryMask {
    fn default() -> Self {
        Self {
            layers: u32::MAX,
            sensors: false,
            include_player: false,
            exclude: None,
            motion: None,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct QueryHit {
    pub entity: u32,
    pub fraction: f32,
    pub distance: f32,
    pub point: [f32; 3],
    pub normal: [f32; 3],
}
impl Simulation {
    pub(crate) fn queries(&self, mask: QueryMask) -> rp::QueryPipeline<'_> {
        let mut flags = if mask.sensors {
            rp::QueryFilterFlags::empty()
        } else {
            rp::QueryFilterFlags::EXCLUDE_SENSORS
        };
        if let Some(motion) = mask.motion {
            flags |= match motion {
                Motion::Static => rp::QueryFilterFlags::ONLY_FIXED,
                Motion::Dynamic => rp::QueryFilterFlags::ONLY_DYNAMIC,
                Motion::Kinematic => rp::QueryFilterFlags::ONLY_KINEMATIC,
            };
        }
        let exclude_collider = mask.exclude.and_then(|id| {
            self.context(id)
                .map(|c| c.collider)
                .or_else(|| self.state.entities.get(&id).map(|e| e.collider))
        });
        let filter = rp::QueryFilter {
            flags,
            groups: Some(super::simulation::groups(u32::MAX, mask.layers)),
            exclude_collider,
            exclude_rigid_body: if mask.include_player {
                None
            } else {
                Some(self.state.controller.body)
            },
            predicate: None,
        };
        self.state.broad.as_query_pipeline(
            self.state.narrow.query_dispatcher(),
            &self.state.bodies,
            &self.state.colliders,
            filter,
        )
    }
    fn validate_mask(&self, mask: QueryMask) -> Result<()> {
        if mask
            .exclude
            .is_some_and(|id| self.context(id).is_none() && !self.state.entities.contains_key(&id))
        {
            return Err(super::missing("excluded entity id does not exist"));
        }
        Ok(())
    }
    pub fn raycast(&self, origin: Vec3, delta: Vec3, mask: QueryMask) -> Result<Option<QueryHit>> {
        validate_segment(origin, delta)?;
        self.validate_mask(mask)?;
        Ok(self
            .queries(mask)
            .cast_ray_and_get_normal(&rp::Ray::new(vector(origin), vector(delta)), 1., true)
            .map(|(h, hit)| QueryHit {
                entity: self.state.colliders[h].user_data as u32,
                fraction: hit.time_of_impact,
                distance: hit.time_of_impact * delta.length(),
                point: (origin + delta * hit.time_of_impact).to_array(),
                normal: hit.normal.to_array(),
            }))
    }
    pub fn shapecast(
        &self,
        shape: &ShapeSpec,
        origin: Vec3,
        rotation: [f32; 4],
        delta: Vec3,
        mask: QueryMask,
    ) -> Result<Option<QueryHit>> {
        validate_segment(origin, delta)?;
        self.validate_mask(mask)?;
        let (shape, pose) = query_shape(shape, origin, rotation)?;
        Ok(self
            .queries(mask)
            .cast_shape(
                &pose,
                vector(delta),
                shape.as_ref(),
                ShapeCastOptions {
                    max_time_of_impact: 1.,
                    stop_at_penetration: true,
                    compute_impact_geometry_on_penetration: true,
                    ..Default::default()
                },
            )
            .map(|(h, hit)| QueryHit {
                entity: self.state.colliders[h].user_data as u32,
                fraction: hit.time_of_impact,
                distance: hit.time_of_impact * delta.length(),
                point: hit.witness1.to_array(),
                normal: hit.normal1.to_array(),
            }))
    }
    pub fn overlaps(
        &self,
        shape: &ShapeSpec,
        origin: Vec3,
        rotation: [f32; 4],
        mask: QueryMask,
    ) -> Result<Vec<u32>> {
        self.validate_mask(mask)?;
        let (shape, pose) = query_shape(shape, origin, rotation)?;
        let mut ids: Vec<_> = self
            .queries(mask)
            .intersect_shape(pose, shape.as_ref())
            .map(|(_, c)| c.user_data as u32)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        Ok(ids)
    }
    pub(crate) fn ground_probe(&self) -> Option<(u32, Vec3, Vec3)> {
        let p = &self.state.controller.player;
        let c = &self.state.config;
        let center = vector(p.feet + Vec3::Y * (p.height * 0.5));
        let shape = self.state.colliders[self.state.controller.collider].shared_shape();
        let mask = QueryMask {
            layers: c.collision_mask,
            ..Default::default()
        };
        let (h, hit) = self.queries(mask).cast_shape(
            &rp::Pose::from_translation(center),
            rp::Vector::NEG_Y,
            shape.as_ref(),
            ShapeCastOptions {
                max_time_of_impact: c.skin * 3. + 0.025,
                stop_at_penetration: false,
                ..Default::default()
            },
        )?;
        if hit.normal1.y + 0.001 < c.max_slope_degrees.to_radians().cos() {
            return None;
        }
        let collider = &self.state.colliders[h];
        let velocity = collider
            .parent()
            .and_then(|body| self.state.bodies.get(body))
            .map_or(Vec3::ZERO, |body| {
                vec3(body.velocity_at_point(vector(p.feet)))
            });
        Some((collider.user_data as u32, vec3(hit.normal1), velocity))
    }
}
fn validate_segment(origin: Vec3, delta: Vec3) -> Result<()> {
    super::scene::bounded_vec(origin.to_array(), 100_000., "query origin")?;
    super::scene::bounded_vec(delta.to_array(), 100_000., "query delta")?;
    if delta.length_squared() < 1e-12 {
        return Err(invalid("query segment must have nonzero length"));
    }
    Ok(())
}
fn query_shape(
    spec: &ShapeSpec,
    origin: Vec3,
    rotation: [f32; 4],
) -> Result<(rp::SharedShape, rp::Pose)> {
    spec.validate()?;
    super::scene::bounded_vec(origin.to_array(), 100_000., "query origin")?;
    let q = glam::Quat::from_array(rotation);
    if !q.is_finite() || (q.length_squared() - 1.).abs() > 0.001 {
        return Err(invalid("query rotation must be a unit quaternion"));
    }
    if matches!(spec, ShapeSpec::Mesh { .. } | ShapeSpec::Compound { .. }) {
        return Err(invalid(
            "query shape must be convex; meshes are supported as targets",
        ));
    }
    Ok((
        super::simulation::build_shape(spec)?,
        rp::Pose::from_parts(vector(origin), rp::Rotation::from_array(rotation)),
    ))
}
