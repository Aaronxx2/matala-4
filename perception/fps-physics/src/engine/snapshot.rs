use super::{
    invalid,
    simulation::{capsule, State},
    Result, Simulation,
};
const MAGIC: &[u8; 12] = b"FPS6-R0361A\0";
const MAX_BYTES: usize = 64 * 1024 * 1024;
/// Complete world checkpoint, including warm-start contacts, sleep and input-edge state.
/// Snapshots are private engine data, pinned to engine/backend version, not a scene format.
#[derive(Clone)]
pub struct Snapshot {
    state: State,
    // Ephemeral inspection data is retained by in-memory checkpoints, but never
    // encoded into the trusted physical state format or its replay hash.
    sweeps: Vec<super::diagnostics::DebugSweep>,
}
impl Snapshot {
    pub fn encode(&self) -> Result<Vec<u8>> {
        let payload = rmp_serde::to_vec(&self.state).map_err(|e| invalid(e.to_string()))?;
        if payload.len() > MAX_BYTES {
            return Err(invalid("snapshot exceeds 64 MiB"));
        }
        let mut bytes = Vec::with_capacity(payload.len() + 44);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(blake3::hash(&payload).as_bytes());
        bytes.extend_from_slice(&payload);
        Ok(bytes)
    }
    /// Decode only engine-generated, trusted snapshots. The digest detects accidental corruption;
    /// it is not authentication. Untrusted external input must use validated Scene instead.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 44 || bytes.len() > MAX_BYTES + 44 || &bytes[..12] != MAGIC {
            return Err(invalid("snapshot version/size mismatch"));
        }
        let payload = &bytes[44..];
        if &bytes[12..44] != blake3::hash(payload).as_bytes() {
            return Err(invalid("snapshot digest mismatch"));
        }
        let state: State = rmp_serde::from_slice(payload).map_err(|e| invalid(e.to_string()))?;
        state.config.validate()?;
        if state.entities.len() > super::MAX_ENTITIES
            || state.bodies.len() != state.entities.len() + state.actors.len() + 1
            || state.colliders.len() != state.entities.len() + state.actors.len() + 1
        {
            return Err(invalid("snapshot entity counts mismatch"));
        }
        if state.bodies.get(state.controller.body).is_none()
            || state.colliders.get(state.controller.collider).is_none()
        {
            return Err(invalid("snapshot player handle invalid"));
        }
        for (&id, e) in &state.entities {
            e.spec.validate()?;
            if id != e.spec.id
                || e.born_at > state.tick
                || state.bodies.get(e.body).is_none()
                || state
                    .colliders
                    .get(e.collider)
                    .is_none_or(|c| c.parent() != Some(e.body))
            {
                return Err(invalid("snapshot entity handle mismatch"));
            }
        }
        if !state.controller.player.feet.is_finite()
            || !state.controller.player.velocity.is_finite()
        {
            return Err(invalid("snapshot player contains invalid numbers"));
        }
        if state.controller.id != 0 || state.actors.len() >= super::MAX_ACTORS {
            return Err(invalid("snapshot actor topology invalid"));
        }
        for (&id, c) in &state.actors {
            if c.id != id
                || state.bodies.get(c.body).is_none()
                || state.colliders.get(c.collider).is_none()
            {
                return Err(invalid("snapshot actor handle invalid"));
            }
        }
        if state.joints.len() > super::joints::MAX_JOINTS {
            return Err(invalid("snapshot joint count invalid"));
        }
        for (&id, j) in &state.joints {
            j.spec.validate()?;
            if id != j.spec.id || state.impulse_joints.get(j.handle).is_none() {
                return Err(invalid("snapshot joint handle invalid"));
            }
        }
        if state.projectiles.len() > super::projectiles::MAX_PROJECTILES {
            return Err(invalid("snapshot projectile count invalid"));
        }
        for (&id, p) in &state.projectiles {
            p.spec.validate()?;
            if id != p.spec.id {
                return Err(invalid("snapshot projectile id mismatch"));
            }
        }
        if state.vehicles.len() > super::vehicles::MAX_VEHICLES {
            return Err(invalid("snapshot vehicle count invalid"));
        }
        for (&id, v) in &state.vehicles {
            v.spec.validate()?;
            if id != v.spec.id
                || !state.entities.contains_key(&v.spec.chassis_entity)
                || v.wheels.len() != v.spec.wheels.len()
            {
                return Err(invalid("snapshot vehicle topology mismatch"));
            }
        }
        Ok(Self {
            state,
            sweeps: Vec::new(),
        })
    }
}
impl Simulation {
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            state: self.state.clone(),
            sweeps: self.debug_sweeps.clone(),
        }
    }
    pub fn restore(&mut self, snapshot: &Snapshot) {
        self.state = snapshot.state.clone();
        self.pipeline = super::rp::PhysicsPipeline::new();
        self.collisions.clear();
        self.debug_sweeps = snapshot.sweeps.clone();
        self.state.controller.pending_carry = crate::Vec3::ZERO;
        self.state.controller.pending_support = None;
        self.standing = capsule(self.state.config.radius, self.state.config.standing_height);
        self.crouching = capsule(self.state.config.radius, self.state.config.crouching_height);
    }
    pub fn state_hash(&self) -> Result<String> {
        let payload = rmp_serde::to_vec(&self.state).map_err(|e| invalid(e.to_string()))?;
        Ok(blake3::hash(&payload).to_hex().to_string())
    }
}
