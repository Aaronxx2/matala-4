use serde::{Deserialize, Serialize};
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Action {
    /// Local [right, forward], magnitude clamped to one. Forward at yaw zero is +Z.
    pub movement: [f32; 2],
    /// Absolute yaw in radians, positive rotates forward toward +X.
    pub yaw: f32,
    /// Optional pitch in radians for 3D swimming, climbing, dashing and grabbing.
    pub pitch: f32,
    pub jump: bool,
    pub crouch: bool,
    pub sprint: bool,
    pub dash: bool,
    pub grab: bool,
}
impl Action {
    pub fn validate(self) -> Result<Self, &'static str> {
        if !self.yaw.is_finite()
            || self.yaw.abs() > 1e6
            || !self.pitch.is_finite()
            || self.pitch.abs() > 1e6
            || self
                .movement
                .iter()
                .any(|x| !x.is_finite() || x.abs() > 1e6)
        {
            return Err("action must contain finite bounded numbers");
        }
        Ok(self)
    }
}
