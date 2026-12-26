//! Platform-independent touch routing. The app shell owns Android/iOS lifecycle.
use super::{invalid, Result};
use crate::Action;
use std::collections::BTreeMap;
#[derive(Clone, Copy)]
enum Finger {
    Stick { start: [f32; 2], current: [f32; 2] },
    Look { last: [f32; 2] },
    Jump,
    Crouch,
    Sprint,
}
pub struct TouchControls {
    size: [f32; 2],
    fingers: BTreeMap<u64, Finger>,
    look: [f32; 2],
}
impl TouchControls {
    pub fn new(width: f32, height: f32) -> Result<Self> {
        if !width.is_finite() || !height.is_finite() || width < 1. || height < 1. {
            return Err(invalid("invalid touch viewport"));
        }
        Ok(Self {
            size: [width, height],
            fingers: BTreeMap::new(),
            look: [0.; 2],
        })
    }
    pub fn resize(&mut self, width: f32, height: f32) -> Result<()> {
        *self = Self::new(width, height)?;
        Ok(())
    }
    fn position(&self, p: [f32; 2]) -> Result<()> {
        if p.iter().any(|v| !v.is_finite())
            || p[0] < 0.
            || p[1] < 0.
            || p[0] > self.size[0]
            || p[1] > self.size[1]
        {
            return Err(invalid("touch outside viewport"));
        }
        Ok(())
    }
    pub fn down(&mut self, id: u64, p: [f32; 2]) -> Result<()> {
        self.position(p)?;
        if self.fingers.len() >= 10 || self.fingers.contains_key(&id) {
            return Err(invalid("duplicate finger or touch capacity exceeded"));
        }
        let x = p[0] / self.size[0];
        let y = p[1] / self.size[1];
        let role = if x > 0.85 && y > 0.75 {
            Finger::Jump
        } else if x > 0.7 && y > 0.75 {
            Finger::Crouch
        } else if x < 0.15 && y < 0.2 {
            Finger::Sprint
        } else if x < 0.45
            && !self
                .fingers
                .values()
                .any(|f| matches!(f, Finger::Stick { .. }))
        {
            Finger::Stick {
                start: p,
                current: p,
            }
        } else {
            Finger::Look { last: p }
        };
        self.fingers.insert(id, role);
        Ok(())
    }
    pub fn moved(&mut self, id: u64, p: [f32; 2]) -> Result<()> {
        self.position(p)?;
        let finger = self
            .fingers
            .get_mut(&id)
            .ok_or_else(|| invalid("unknown finger"))?;
        match finger {
            Finger::Stick { current, .. } => *current = p,
            Finger::Look { last } => {
                let scale = 2.5 / self.size[0].min(self.size[1]);
                self.look[0] += (p[0] - last[0]) * scale;
                self.look[1] -= (p[1] - last[1]) * scale;
                *last = p;
            }
            _ => {}
        }
        Ok(())
    }
    pub fn up(&mut self, id: u64) {
        self.fingers.remove(&id);
    }
    pub fn clear(&mut self) {
        self.fingers.clear();
        self.look = [0.; 2];
    }
    pub fn take_look_delta(&mut self) -> [f32; 2] {
        std::mem::replace(&mut self.look, [0.; 2])
    }
    pub fn action(&self, yaw: f32) -> Action {
        let mut action = Action {
            yaw,
            ..Default::default()
        };
        for finger in self.fingers.values() {
            match finger {
                Finger::Stick { start, current } => {
                    let radius = self.size[0].min(self.size[1]) * 0.16;
                    let v = glam::Vec2::new(
                        (current[0] - start[0]) / radius,
                        (start[1] - current[1]) / radius,
                    )
                    .clamp_length_max(1.);
                    action.movement = v.to_array();
                }
                Finger::Jump => action.jump = true,
                Finger::Crouch => action.crouch = true,
                Finger::Sprint => action.sprint = true,
                _ => {}
            }
        }
        action
    }
}
