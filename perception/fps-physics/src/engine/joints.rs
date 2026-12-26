use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::{
    invalid, missing, rp,
    simulation::{Event, Simulation},
    EngineError, Result,
};

pub const MAX_JOINTS: usize = 512;

fn default_true() -> bool {
    true
}

fn default_identity_quat() -> [f32; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

fn default_axis_z() -> [f32; 3] {
    [0.0, 0.0, 1.0]
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct JointMotor {
    #[serde(default)]
    pub target_pos: f32,
    #[serde(default)]
    pub target_vel: f32,
    #[serde(default)]
    pub stiffness: f32,
    #[serde(default)]
    pub damping: f32,
    #[serde(default)]
    pub max_force: Option<f32>,
}

impl Default for JointMotor {
    fn default() -> Self {
        Self {
            target_pos: 0.0,
            target_vel: 0.0,
            stiffness: 0.0,
            damping: 0.0,
            max_force: None,
        }
    }
}

impl JointMotor {
    pub fn validate(&self) -> Result<()> {
        if !self.target_pos.is_finite()
            || !self.target_vel.is_finite()
            || !self.stiffness.is_finite()
            || !self.damping.is_finite()
        {
            return Err(invalid("joint motor parameters must be finite"));
        }
        if self.stiffness < 0.0 || self.damping < 0.0 {
            return Err(invalid(
                "joint motor stiffness and damping must be non-negative",
            ));
        }
        if let Some(max_force) = self.max_force {
            if !max_force.is_finite() || max_force < 0.0 {
                return Err(invalid(
                    "joint motor max_force must be finite and non-negative",
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn apply(&self, joint: &mut rp::GenericJoint, axis: rp::JointAxis) {
        joint.set_motor(
            axis,
            self.target_pos,
            self.target_vel,
            self.stiffness,
            self.damping,
        );
        joint.set_motor_max_force(axis, self.max_force.unwrap_or(f32::MAX));
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum JointKind {
    Fixed {
        #[serde(default = "default_identity_quat")]
        rotation1: [f32; 4],
        #[serde(default = "default_identity_quat")]
        rotation2: [f32; 4],
    },
    Revolute {
        #[serde(default = "default_axis_z")]
        axis: [f32; 3],
        #[serde(default)]
        limits: Option<[f32; 2]>,
        #[serde(default)]
        motor: Option<JointMotor>,
    },
    Prismatic {
        #[serde(default = "default_axis_z")]
        axis: [f32; 3],
        #[serde(default)]
        limits: Option<[f32; 2]>,
        #[serde(default)]
        motor: Option<JointMotor>,
    },
    Spherical {
        #[serde(default)]
        limits_y: Option<[f32; 2]>,
        #[serde(default)]
        limits_z: Option<[f32; 2]>,
    },
    Rope {
        max_distance: f32,
    },
    Spring {
        rest_length: f32,
        stiffness: f32,
        damping: f32,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct JointSpec {
    pub id: u32,
    pub entity1: u32,
    pub entity2: u32,
    #[serde(default)]
    pub anchor1: [f32; 3],
    #[serde(default)]
    pub anchor2: [f32; 3],
    #[serde(default = "default_true")]
    pub contacts_enabled: bool,
    #[serde(default)]
    pub break_impulse: Option<f32>,
    pub kind: JointKind,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct JointState {
    pub id: u32,
    pub entity1: u32,
    pub entity2: u32,
    pub kind: JointKind,
    pub anchor1: [f32; 3],
    pub anchor2: [f32; 3],
    pub contacts_enabled: bool,
    pub break_impulse: Option<f32>,
    pub last_impulse: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Joint {
    pub(crate) spec: JointSpec,
    pub(crate) handle: rp::ImpulseJointHandle,
}

fn check_vec3(v: [f32; 3], label: &str) -> Result<rp::Vector> {
    if !v.iter().all(|x| x.is_finite()) {
        return Err(invalid(format!("{label} must be finite")));
    }
    Ok(rp::Vector::from_array(v))
}

fn check_axis(v: [f32; 3], label: &str) -> Result<rp::Vector> {
    let vec = check_vec3(v, label)?;
    let len = vec.length();
    if len <= 1.0e-5 {
        return Err(invalid(format!("{label} must be non-zero")));
    }
    Ok(vec / len)
}

fn check_quat(q: [f32; 4], label: &str) -> Result<rp::Rotation> {
    if !q.iter().all(|x| x.is_finite()) {
        return Err(invalid(format!("{label} must be finite")));
    }
    let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (len_sq - 1.0).abs() > 0.05 {
        return Err(invalid(format!("{label} must be normalized")));
    }
    let len = len_sq.sqrt();
    Ok(rp::Rotation::from_array([
        q[0] / len,
        q[1] / len,
        q[2] / len,
        q[3] / len,
    ]))
}

fn check_limits(limits: Option<[f32; 2]>, label: &str) -> Result<Option<[f32; 2]>> {
    if let Some([min, max]) = limits {
        if !min.is_finite() || !max.is_finite() || min > max {
            return Err(invalid(format!("{label} must have finite min <= max")));
        }
    }
    Ok(limits)
}

impl JointSpec {
    pub fn validate(&self) -> Result<()> {
        if self.id == 0 {
            return Err(invalid("joint id must be non-zero"));
        }
        if self.entity1 == 0 || self.entity2 == 0 {
            return Err(invalid("joint entity ids must be non-zero"));
        }
        if self.entity1 == self.entity2 {
            return Err(invalid("joint entity1 and entity2 must differ"));
        }
        check_vec3(self.anchor1, "joint anchor1")?;
        check_vec3(self.anchor2, "joint anchor2")?;
        if let Some(break_impulse) = self.break_impulse {
            if !break_impulse.is_finite() || break_impulse <= 0.0 {
                return Err(invalid("joint break_impulse must be finite and positive"));
            }
        }
        match &self.kind {
            JointKind::Fixed {
                rotation1,
                rotation2,
            } => {
                check_quat(*rotation1, "fixed joint rotation1")?;
                check_quat(*rotation2, "fixed joint rotation2")?;
            }
            JointKind::Revolute {
                axis,
                limits,
                motor,
            } => {
                check_axis(*axis, "revolute joint axis")?;
                check_limits(*limits, "revolute joint limits")?;
                if let Some(m) = motor {
                    m.validate()?;
                }
            }
            JointKind::Prismatic {
                axis,
                limits,
                motor,
            } => {
                check_axis(*axis, "prismatic joint axis")?;
                check_limits(*limits, "prismatic joint limits")?;
                if let Some(m) = motor {
                    m.validate()?;
                }
            }
            JointKind::Spherical { limits_y, limits_z } => {
                check_limits(*limits_y, "spherical joint limits_y")?;
                check_limits(*limits_z, "spherical joint limits_z")?;
            }
            JointKind::Rope { max_distance } => {
                if !max_distance.is_finite() || *max_distance <= 0.0 {
                    return Err(invalid("rope joint max_distance must be finite and > 0"));
                }
            }
            JointKind::Spring {
                rest_length,
                stiffness,
                damping,
            } => {
                if !rest_length.is_finite() || *rest_length < 0.0 {
                    return Err(invalid("spring joint rest_length must be finite and >= 0"));
                }
                if !stiffness.is_finite() || *stiffness < 0.0 {
                    return Err(invalid("spring joint stiffness must be finite and >= 0"));
                }
                if !damping.is_finite() || *damping < 0.0 {
                    return Err(invalid("spring joint damping must be finite and >= 0"));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn build_generic(&self) -> Result<rp::GenericJoint> {
        let a1 = check_vec3(self.anchor1, "joint anchor1")?;
        let a2 = check_vec3(self.anchor2, "joint anchor2")?;
        let mut generic: rp::GenericJoint = match &self.kind {
            JointKind::Fixed {
                rotation1,
                rotation2,
            } => {
                let r1 = check_quat(*rotation1, "fixed joint rotation1")?;
                let r2 = check_quat(*rotation2, "fixed joint rotation2")?;
                rp::FixedJointBuilder::new()
                    .contacts_enabled(self.contacts_enabled)
                    .local_frame1(rp::Pose::from_parts(a1, r1))
                    .local_frame2(rp::Pose::from_parts(a2, r2))
                    .into()
            }
            JointKind::Revolute {
                axis,
                limits,
                motor,
            } => {
                let ax = check_axis(*axis, "revolute joint axis")?;
                let mut builder = rp::RevoluteJointBuilder::new(ax)
                    .contacts_enabled(self.contacts_enabled)
                    .local_anchor1(a1)
                    .local_anchor2(a2);
                if let Some(lim) = limits {
                    builder = builder.limits(*lim);
                }
                let mut j: rp::GenericJoint = builder.into();
                if let Some(m) = motor {
                    m.apply(&mut j, rp::JointAxis::AngX);
                }
                j
            }
            JointKind::Prismatic {
                axis,
                limits,
                motor,
            } => {
                let ax = check_axis(*axis, "prismatic joint axis")?;
                let mut builder = rp::PrismaticJointBuilder::new(ax)
                    .contacts_enabled(self.contacts_enabled)
                    .local_anchor1(a1)
                    .local_anchor2(a2);
                if let Some(lim) = limits {
                    builder = builder.limits(*lim);
                }
                let mut j: rp::GenericJoint = builder.into();
                if let Some(m) = motor {
                    m.apply(&mut j, rp::JointAxis::LinX);
                }
                j
            }
            JointKind::Spherical { limits_y, limits_z } => {
                let mut builder = rp::SphericalJointBuilder::new()
                    .contacts_enabled(self.contacts_enabled)
                    .local_anchor1(a1)
                    .local_anchor2(a2);
                if let Some(lim) = limits_y {
                    builder = builder.limits(rp::JointAxis::AngY, *lim);
                }
                if let Some(lim) = limits_z {
                    builder = builder.limits(rp::JointAxis::AngZ, *lim);
                }
                builder.into()
            }
            JointKind::Rope { max_distance } => rp::RopeJointBuilder::new(*max_distance)
                .contacts_enabled(self.contacts_enabled)
                .local_anchor1(a1)
                .local_anchor2(a2)
                .into(),
            JointKind::Spring {
                rest_length,
                stiffness,
                damping,
            } => rp::SpringJointBuilder::new(*rest_length, *stiffness, *damping)
                .contacts_enabled(self.contacts_enabled)
                .local_anchor1(a1)
                .local_anchor2(a2)
                .into(),
        };
        generic.user_data = self.id as u128;
        Ok(generic)
    }
}

pub(crate) fn joint_impulse_magnitude(impulses: &rp::SpatialVector) -> f32 {
    impulses.iter().take(6).map(|&v| v * v).sum::<f32>().sqrt()
}

pub(crate) fn insert_joint_into_state(
    spec: JointSpec,
    entities: &BTreeMap<u32, super::simulation::Entity>,
    bodies: &rp::RigidBodySet,
    impulse_joints: &mut rp::ImpulseJointSet,
    joints: &mut BTreeMap<u32, Joint>,
    used_joint_ids: &mut std::collections::BTreeSet<u32>,
) -> Result<()> {
    spec.validate()?;
    if joints.len() >= MAX_JOINTS {
        return Err(invalid(format!(
            "joint count exceeds MAX_JOINTS ({MAX_JOINTS})"
        )));
    }
    if used_joint_ids.contains(&spec.id) {
        return Err(invalid(format!("joint id {} already used", spec.id)));
    }
    let e1 = entities
        .get(&spec.entity1)
        .ok_or_else(|| missing(format!("unknown entity1 {}", spec.entity1)))?;
    let e2 = entities
        .get(&spec.entity2)
        .ok_or_else(|| missing(format!("unknown entity2 {}", spec.entity2)))?;
    let _ = bodies
        .get(e1.body)
        .ok_or_else(|| missing("missing body1"))?;
    let _ = bodies
        .get(e2.body)
        .ok_or_else(|| missing("missing body2"))?;
    let generic = spec.build_generic()?;
    let handle = impulse_joints.insert(e1.body, e2.body, generic, true);
    used_joint_ids.insert(spec.id);
    joints.insert(spec.id, Joint { spec, handle });
    Ok(())
}

impl Simulation {
    pub fn add_joint(&mut self, spec: JointSpec) -> Result<()> {
        insert_joint_into_state(
            spec,
            &self.state.entities,
            &self.state.bodies,
            &mut self.state.impulse_joints,
            &mut self.state.joints,
            &mut self.state.used_joint_ids,
        )
    }

    pub fn remove_joint(&mut self, id: u32) -> Result<()> {
        let Some(joint) = self.state.joints.remove(&id) else {
            return Err(missing(format!("unknown joint {id}")));
        };
        self.state.impulse_joints.remove(joint.handle, true);
        Ok(())
    }

    pub fn set_joint_motor(&mut self, id: u32, motor: Option<JointMotor>) -> Result<()> {
        if let Some(m) = &motor {
            m.validate()?;
        }
        let Some(joint) = self.state.joints.get_mut(&id) else {
            return Err(missing(format!("unknown joint {id}")));
        };
        let axis = match &mut joint.spec.kind {
            JointKind::Revolute { motor: slot, .. } => {
                *slot = motor.clone();
                rp::JointAxis::AngX
            }
            JointKind::Prismatic { motor: slot, .. } => {
                *slot = motor.clone();
                rp::JointAxis::LinX
            }
            _ => {
                return Err(EngineError {
                    code: "invalid_argument".into(),
                    message: format!("joint {id} does not support motors"),
                })
            }
        };
        if let Some(ij) = self.state.impulse_joints.get_mut(joint.handle, true) {
            if let Some(m) = &motor {
                m.apply(&mut ij.data, axis);
            } else {
                ij.data.set_motor(axis, 0.0, 0.0, 0.0, 0.0);
                ij.data.motor_axes.remove(axis.into());
            }
        }
        Ok(())
    }

    pub fn joint(&self, id: u32) -> Option<JointState> {
        let joint = self.state.joints.get(&id)?;
        let last_impulse = self
            .state
            .impulse_joints
            .get(joint.handle)
            .map(|ij| joint_impulse_magnitude(&ij.impulses))
            .unwrap_or(0.0);
        Some(JointState {
            id: joint.spec.id,
            entity1: joint.spec.entity1,
            entity2: joint.spec.entity2,
            kind: joint.spec.kind.clone(),
            anchor1: joint.spec.anchor1,
            anchor2: joint.spec.anchor2,
            contacts_enabled: joint.spec.contacts_enabled,
            break_impulse: joint.spec.break_impulse,
            last_impulse,
        })
    }

    pub fn joints(&self) -> Vec<JointState> {
        self.state
            .joints
            .keys()
            .filter_map(|&id| self.joint(id))
            .collect()
    }

    pub(crate) fn check_breakable_joints(&mut self) {
        if self.state.joints.is_empty() {
            return;
        }
        let mut to_break = Vec::new();
        for (&id, joint) in &self.state.joints {
            if let Some(limit) = joint.spec.break_impulse {
                if let Some(ij) = self.state.impulse_joints.get(joint.handle) {
                    let impulse = joint_impulse_magnitude(&ij.impulses);
                    if impulse.is_finite() && impulse > limit {
                        to_break.push((id, impulse));
                    }
                }
            }
        }
        for (id, impulse) in to_break {
            if let Some(joint) = self.state.joints.remove(&id) {
                self.state.impulse_joints.remove(joint.handle, true);
                self.emit(Event::JointBroken { id, impulse });
            }
        }
    }
}
