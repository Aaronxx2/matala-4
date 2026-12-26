use super::{invalid, rp, vec3, vector, Event, QueryMask, Result, Simulation, DT};
use crate::{Action, Vec3};
use rapier3d::control::{CharacterAutostep, CharacterLength, KinematicCharacterController};

fn player_solid_queries(s: &super::simulation::State) -> rp::QueryPipeline<'_> {
    let filter = rp::QueryFilter::default()
        .exclude_rigid_body(s.controller.body)
        .exclude_sensors()
        .groups(super::simulation::groups(
            super::scene::PLAYER_LAYER,
            s.config.collision_mask,
        ));
    s.broad
        .as_query_pipeline(s.narrow.query_dispatcher(), &s.bodies, &s.colliders, filter)
}

impl Simulation {
    fn controller(&self) -> KinematicCharacterController {
        let c = &self.state.config;
        KinematicCharacterController {
            offset: CharacterLength::Absolute(c.skin),
            autostep: if c.step_height > 0. {
                Some(CharacterAutostep {
                    max_height: CharacterLength::Absolute(c.step_height),
                    min_width: CharacterLength::Absolute(c.step_min_width),
                    include_dynamic_bodies: false,
                })
            } else {
                None
            },
            max_slope_climb_angle: c.max_slope_degrees.to_radians(),
            min_slope_slide_angle: c.max_slope_degrees.to_radians(),
            snap_to_ground: if c.ground_snap > 0. {
                Some(CharacterLength::Absolute(c.ground_snap))
            } else {
                None
            },
            ..Default::default()
        }
    }
    pub(crate) fn resolve_spawn(&mut self) -> Result<()> {
        let shape = &self.standing;
        let mut pose = *self.state.bodies[self.state.controller.body].position();
        let controller = self.controller();
        let mask = QueryMask {
            layers: self.state.config.collision_mask,
            ..Default::default()
        };
        let mut total = rp::Vector::ZERO;
        for _ in 0..8 {
            let correction = controller
                .move_shape(
                    DT,
                    &self.queries(mask),
                    shape.as_ref(),
                    &pose,
                    rp::Vector::ZERO,
                    |_| {},
                )
                .translation;
            pose.translation += correction;
            total += correction;
            if correction.length_squared() < 1e-10 {
                break;
            }
        }
        // Detect unresolved penetration directly instead of reporting a seemingly valid spawn.
        let bad = self
            .queries(mask)
            .intersect_shape(pose, shape.as_ref())
            .any(|(_, collider)| {
                rapier3d::parry::query::contact(
                    &pose,
                    shape.as_ref(),
                    collider.position(),
                    collider.shape(),
                    0.,
                )
                .is_ok_and(|c| c.is_some_and(|c| c.dist < -0.001))
            });
        if bad || total.length() > self.state.config.radius {
            return Err(invalid(
                "spawn intersects solid geometry; choose a free capsule volume",
            ));
        }
        self.state.controller.player.feet += vec3(total);
        self.state.bodies[self.state.controller.body].set_position(pose, true);
        self.refresh_all_queries();
        self.finish_player();
        self.state.controller.player.velocity = Vec3::ZERO;
        self.state.events.clear();
        Ok(())
    }
    pub(crate) fn move_player(&mut self, action: Action) {
        let zones = self.sample_actor_zones();
        {
            let p = &mut self.state.controller.player;
            p.pitch = action.pitch;
            p.dash_cooldown = p.dash_cooldown.saturating_sub(1);
            p.swimming = zones.in_fluid;
            p.climbing = zones.climb_speed.is_some();
        }
        self.apply_actor_bounce_and_grab(&zones, action);
        self.update_slide_and_height(action);
        self.try_ledge_mantle(action);
        self.update_dash(action);
        self.accelerate_with_zones(action, &zones);
        let jumped = self.update_jump_with_zones(action, &zones);
        let controller = self.controller();
        let center = self.state.controller.player.feet
            + Vec3::Y * (self.state.controller.player.height * 0.5);
        let pose = rp::Pose::from_translation(vector(center));
        let shape = self.state.colliders[self.state.controller.collider]
            .shared_shape()
            .clone();
        self.state.controller.pending_carry = Vec3::ZERO;
        self.state.controller.pending_support = None;
        // Isolate the controller's approximate carrier movement, then replace only that
        // component with the exact rigid transform of the foot anchor after integration.
        // Locomotion still goes through the full collision/step/slope controller.
        if self.state.controller.player.grounded && !jumped {
            if let Some(id) = self
                .state
                .controller
                .player
                .support
                .filter(|id| self.state.entities.contains_key(id))
            {
                let e = &self.state.entities[&id];
                let body = &self.state.bodies[e.body];
                if e.spec.motion == super::Motion::Kinematic {
                    let foot = vector(self.state.controller.player.feet);
                    let local = body.position().inverse() * foot;
                    let exact = body.predict_position_using_velocity(DT) * local - foot;
                    let baseline = controller.move_shape(
                        DT,
                        &self.queries(QueryMask {
                            layers: self.state.config.collision_mask,
                            ..Default::default()
                        }),
                        shape.as_ref(),
                        &pose,
                        rp::Vector::NEG_Y * self.state.config.gravity * DT * DT,
                        |_| {},
                    );
                    self.state.controller.pending_carry = vec3(exact - baseline.translation);
                    self.state.controller.pending_support = Some(id);
                }
            }
        }
        let conveyor_vel = if self.state.controller.player.grounded && !jumped {
            self.conveyor_world_velocity(self.state.controller.player.support)
        } else {
            Vec3::ZERO
        };
        self.collisions.clear();
        let desired = vector((self.state.controller.player.velocity + conveyor_vel) * DT);
        let mut movement = {
            let queries = player_solid_queries(&self.state);
            controller.move_shape(DT, &queries, shape.as_ref(), &pose, desired, |collision| {
                self.collisions.push(collision)
            })
        };
        // Guard against Rapier's `snap_to_ground` (`stop_at_penetration: false`) tunneling through
        // thin slabs/platforms (< ground_snap) onto a lower floor into deep penetration.
        let c_skin = self.state.config.skin;
        if movement.translation.y < desired.y - c_skin * 2.0 {
            let queries = player_solid_queries(&self.state);
            let final_pose = rp::Pose::from_translation(pose.translation + movement.translation);
            let tunneled =
                queries
                    .intersect_shape(final_pose, shape.as_ref())
                    .any(|(_, collider)| {
                        rapier3d::parry::query::contact(
                            &final_pose,
                            shape.as_ref(),
                            collider.position(),
                            collider.shape(),
                            0.,
                        )
                        .is_ok_and(|c| c.is_some_and(|c| c.dist < -c_skin * 2.0))
                    });
            if tunneled {
                let mut no_snap = controller;
                no_snap.snap_to_ground = None;
                self.collisions.clear();
                movement =
                    no_snap.move_shape(DT, &queries, shape.as_ref(), &pose, desired, |col| {
                        self.collisions.push(col)
                    });
            }
        }
        {
            let s = &mut self.state;
            let filter = rp::QueryFilter::default()
                .exclude_rigid_body(s.controller.body)
                .exclude_sensors();
            let mut queries = s.broad.as_query_pipeline_mut(
                s.narrow.query_dispatcher(),
                &mut s.bodies,
                &mut s.colliders,
                filter,
            );
            controller.solve_character_collision_impulses(
                DT,
                &mut queries,
                shape.as_ref(),
                s.config.mass,
                &self.collisions,
            );
        }
        self.state.controller.player.wall_normal = None;
        self.state.controller.player.wall_entity = None;
        self.state.controller.player.wall_running = false;
        let max_slope_cos = self.state.config.max_slope_degrees.to_radians().cos();
        for collision in &self.collisions {
            let normal = vec3(collision.hit.normal1);
            if normal.y >= max_slope_cos {
                if self.state.controller.player.velocity.y < 0. {
                    self.state.controller.player.velocity.y = 0.;
                }
            } else if normal.y < -0.1 && self.state.controller.player.velocity.y > 0. {
                self.state.controller.player.velocity.y = 0.;
            } else if !self.state.controller.player.grounded && normal.y.abs() < 0.35 {
                let entity = self.state.colliders[collision.handle].user_data as u32;
                let flat_n = normal.with_y(0.0).normalize_or_zero();
                if flat_n.length_squared() > 0.5 {
                    self.state.controller.player.wall_normal = Some(flat_n);
                    self.state.controller.player.wall_entity = Some(entity);
                }
            }
        }
        {
            let c = &self.state.config;
            let p = &mut self.state.controller.player;
            if c.wall_run_enabled
                && !p.grounded
                && !p.swimming
                && !p.climbing
                && p.wall_normal.is_some()
                && p.velocity.with_y(0.0).length() >= c.wall_run_min_speed
                && action.movement[1] > 0.2
            {
                p.wall_running = true;
            }
        }
        self.state.controller.player.feet += vec3(movement.translation);
        if self.debug_enabled {
            self.debug_sweeps.push(super::diagnostics::DebugSweep {
                contacts: self
                    .collisions
                    .iter()
                    .take(32)
                    .map(|collision| super::diagnostics::DebugContact {
                        a: self.state.controller.id,
                        b: self.state.colliders[collision.handle].user_data as u32,
                        point: collision.hit.witness1.to_array(),
                        normal: collision.hit.normal1.to_array(),
                    })
                    .collect(),
                actor: self.state.controller.id,
                origin: center.to_array(),
                desired: vec3(desired).to_array(),
                actual: vec3(movement.translation).to_array(),
                hits: self.collisions.len(),
            });
        }
        self.state.bodies[self.state.controller.body].set_next_kinematic_translation(vector(
            self.state.controller.player.feet
                + Vec3::Y * (self.state.controller.player.height * 0.5),
        ));
        if jumped {
            self.state.controller.player.grounded = false;
            self.state.controller.player.support = None;
        }
    }
    fn conveyor_world_velocity(&self, support: Option<u32>) -> Vec3 {
        let Some(id) = support else {
            return Vec3::ZERO;
        };
        let Some(&local_vel) = self.state.conveyors.get(&id) else {
            return Vec3::ZERO;
        };
        let Some(ent) = self.state.entities.get(&id) else {
            return Vec3::ZERO;
        };
        let rot = glam::Quat::from_array(self.state.bodies[ent.body].rotation().to_array());
        rot * Vec3::from_array(local_vel)
    }

    fn apply_actor_bounce_and_grab(
        &mut self,
        zones: &super::volumes::ActorZoneSample,
        action: Action,
    ) {
        if let Some((zone_id, bounce_vel, preserve_horiz)) = zones.bounce {
            let speed = bounce_vel.length();
            if speed > 1.0e-4 {
                let dir = bounce_vel / speed;
                let vel = self.state.controller.player.velocity;
                if vel.dot(dir) < speed * 0.85 {
                    let p = &mut self.state.controller.player;
                    if preserve_horiz {
                        if bounce_vel.x.abs() > 1.0e-4 {
                            p.velocity.x = bounce_vel.x;
                        }
                        p.velocity.y = bounce_vel.y;
                        if bounce_vel.z.abs() > 1.0e-4 {
                            p.velocity.z = bounce_vel.z;
                        }
                    } else {
                        p.velocity = bounce_vel;
                    }
                    p.grounded = false;
                    p.support = None;
                    p.coyote = 0;
                    p.slide_ticks = 0;
                    self.emit(Event::Bounced {
                        entity: None,
                        zone: zone_id,
                    });
                }
            }
        }

        let grab_pressed = action.grab && !self.state.controller.player.grab_held;
        self.state.controller.player.grab_held = action.grab;
        if grab_pressed {
            if let Some(held) = self.state.controller.player.held_entity.take() {
                let carry_vel = self.state.controller.player.actual_velocity;
                if let Some(ent) = self.state.entities.get(&held) {
                    if let Some(body) = self.state.bodies.get_mut(ent.body) {
                        body.set_linvel(vector(carry_vel), true);
                    }
                }
                self.emit(Event::Released {
                    entity: held,
                    thrown: false,
                });
            } else {
                let eye = self.state.controller.player.feet
                    + Vec3::Y * (self.state.controller.player.height - 0.15);
                let dir = super::simulation::look_dir(action.yaw, action.pitch);
                if let Ok(Some(hit)) = self.raycast(
                    eye,
                    dir * self.state.config.grab_range,
                    QueryMask {
                        layers: self.state.config.collision_mask,
                        ..Default::default()
                    },
                ) {
                    if let Some(ent) = self.state.entities.get(&hit.entity) {
                        if ent.spec.motion == super::Motion::Dynamic && !ent.spec.sensor {
                            let mass = self.state.bodies[ent.body].mass();
                            if mass > 0.0 && mass <= self.state.config.grab_max_mass {
                                self.state.controller.player.held_entity = Some(hit.entity);
                                self.emit(Event::Grabbed { entity: hit.entity });
                            }
                        }
                    }
                }
            }
        }

        if let Some(held) = self.state.controller.player.held_entity {
            if let Some(ent) = self.state.entities.get(&held) {
                if ent.spec.motion == super::Motion::Dynamic {
                    let eye = self.state.controller.player.feet
                        + Vec3::Y * (self.state.controller.player.height - 0.15);
                    let dir = super::simulation::look_dir(action.yaw, action.pitch);
                    let target = eye + dir * self.state.config.grab_distance;
                    let body = &mut self.state.bodies[ent.body];
                    let pos = vec3(body.translation());
                    let vel =
                        ((target - pos) * self.state.config.grab_stiffness).clamp_length_max(40.0);
                    body.set_linvel(vector(vel), true);
                    let ang = vec3(body.angvel()) * 0.85;
                    body.set_angvel(vector(ang), true);
                } else {
                    self.state.controller.player.held_entity = None;
                }
            } else {
                self.state.controller.player.held_entity = None;
            }
        }
    }

    fn update_slide_and_height(&mut self, action: Action) {
        let c = &self.state.config;
        let start_slide = {
            let p = &mut self.state.controller.player;
            if p.slide_ticks > 0 {
                if !action.crouch
                    || !p.grounded
                    || p.velocity.with_y(0.0).length() < c.crouch_speed * 0.9
                {
                    p.slide_ticks = 0;
                } else {
                    p.slide_ticks = p.slide_ticks.saturating_sub(1);
                }
                false
            } else if p.grounded
                && action.crouch
                && !p.swimming
                && !p.climbing
                && p.height >= c.standing_height - 0.05
                && p.velocity.with_y(0.0).length() >= c.slide_speed_threshold
            {
                let dir = p.velocity.with_y(0.0).normalize_or_zero();
                p.velocity.x += dir.x * c.slide_boost;
                p.velocity.z += dir.z * c.slide_boost;
                p.slide_ticks = 48;
                true
            } else {
                false
            }
        };
        if start_slide {
            self.emit(Event::SlideStarted);
        }
        let sliding = self.state.controller.player.slide_ticks > 0;
        self.update_height(action.crouch || sliding);
    }

    fn update_dash(&mut self, action: Action) {
        let c = &self.state.config;
        let pressed = action.dash && !self.state.controller.player.dash_held;
        self.state.controller.player.dash_held = action.dash;
        if pressed
            && self.state.controller.player.dash_remaining == 0
            && self.state.controller.player.dash_cooldown == 0
        {
            let yaw = action.yaw.rem_euclid(std::f32::consts::TAU);
            let input = glam::Vec2::from_array(action.movement).clamp_length_max(1.0);
            let (sin, cos) = yaw.sin_cos();
            let wish = Vec3::new(
                input.x * cos + input.y * sin,
                0.0,
                input.y * cos - input.x * sin,
            );
            let dir = if wish.length_squared() > 1e-4 {
                wish.normalize()
            } else {
                Vec3::new(sin, 0.0, cos)
            };
            let p = &mut self.state.controller.player;
            p.dash_dir = dir;
            p.dash_remaining = c.dash_ticks;
            p.dash_cooldown = c.dash_ticks.saturating_add(c.dash_cooldown_ticks);
            p.velocity.x = dir.x * c.dash_speed;
            p.velocity.z = dir.z * c.dash_speed;
            if p.velocity.y < 0.0 {
                p.velocity.y = 0.0;
            }
            self.emit(Event::Dashed);
        }
    }

    fn try_ledge_mantle(&mut self, action: Action) {
        let c = &self.state.config;
        let p = &self.state.controller.player;
        if !c.ledge_mantle_enabled
            || p.grounded
            || p.swimming
            || p.climbing
            || action.movement[1] <= 0.3
        {
            return;
        }
        let yaw = action.yaw.rem_euclid(std::f32::consts::TAU);
        let (sin, cos) = yaw.sin_cos();
        let fwd = Vec3::new(sin, 0.0, cos);
        let mask = QueryMask {
            layers: c.collision_mask,
            ..Default::default()
        };
        let chest = p.feet + Vec3::Y * (p.height * 0.55);
        let waist = p.feet + Vec3::Y * (c.ledge_mantle_min_height + 0.08);
        let reach = fwd * (c.radius + 0.45);
        let hit_chest = self.raycast(chest, reach, mask).ok().flatten();
        let hit_waist = self.raycast(waist, reach, mask).ok().flatten();
        let Some(wall_hit) = hit_chest.or(hit_waist) else {
            return;
        };
        if wall_hit.normal[1].abs() > 0.35 {
            return;
        }
        let hit_pos = Vec3::from_array(wall_hit.point);
        let probe_xz = Vec3::new(hit_pos.x, p.feet.y, hit_pos.z) + fwd * (c.radius + 0.08);
        let top_start = Vec3::new(
            probe_xz.x,
            p.feet.y + c.ledge_mantle_max_height + 0.1,
            probe_xz.z,
        );
        let span = c.ledge_mantle_max_height - c.ledge_mantle_min_height + 0.2;
        let Ok(Some(top_hit)) = self.raycast(top_start, Vec3::NEG_Y * span, mask) else {
            return;
        };
        let ledge_y = top_hit.point[1];
        let climb = ledge_y - p.feet.y;
        if climb < c.ledge_mantle_min_height || climb > c.ledge_mantle_max_height {
            return;
        }
        if top_hit.normal[1] + 0.001 < c.max_slope_degrees.to_radians().cos() {
            return;
        }
        let dest_feet = Vec3::new(probe_xz.x, ledge_y + c.skin * 2.0, probe_xz.z);
        let dest_center = dest_feet + Vec3::Y * (p.height * 0.5);
        let Ok(overlaps) = self.overlaps(
            &super::ShapeSpec::Capsule {
                radius: c.radius * 0.95,
                height: p.height,
            },
            dest_center,
            [0.0, 0.0, 0.0, 1.0],
            mask,
        ) else {
            return;
        };
        if !overlaps.is_empty() {
            return;
        }
        let p = &mut self.state.controller.player;
        p.feet = dest_feet;
        p.velocity = Vec3::ZERO;
        p.wall_running = false;
        p.wall_normal = None;
        let body = &mut self.state.bodies[self.state.controller.body];
        body.set_translation(vector(dest_center), true);
        self.emit(Event::Mantled {
            ledge: Some(wall_hit.entity),
        });
    }

    fn accelerate(&mut self, action: Action) {
        let grip = if self.state.controller.player.grounded {
            self.state
                .controller
                .player
                .support
                .and_then(|id| self.state.entities.get(&id))
                .map_or(1.0, |e| (e.spec.friction / 0.7).clamp(0.03, 2.0))
        } else {
            1.0
        };
        let c = &self.state.config;
        let p = &mut self.state.controller.player;
        p.yaw = action.yaw.rem_euclid(std::f32::consts::TAU);
        let input = glam::Vec2::from_array(action.movement).clamp_length_max(1.);
        let (sin, cos) = p.yaw.sin_cos();
        let wish = Vec3::new(
            input.x * cos + input.y * sin,
            0.,
            input.y * cos - input.x * sin,
        );
        let speed = if p.height < c.standing_height - 0.001 {
            c.crouch_speed
        } else if action.sprint {
            c.sprint_speed
        } else {
            c.speed
        };
        let flat = p.velocity.with_y(0.);
        let result = if !p.grounded && input.length_squared() < 1e-8 {
            flat * (-c.air_drag * DT).exp()
        } else {
            let accel = if p.grounded {
                if input.length_squared() < 1e-8 {
                    c.ground_braking * grip
                } else {
                    c.ground_acceleration * grip
                }
            } else {
                c.air_acceleration
            };
            flat + (wish * speed - flat).clamp_length_max(accel * DT)
        };
        p.velocity.x = result.x;
        p.velocity.z = result.z;
    }

    fn accelerate_with_zones(&mut self, action: Action, zones: &super::volumes::ActorZoneSample) {
        let c = &self.state.config;
        if self.state.controller.player.dash_remaining > 0 {
            let p = &mut self.state.controller.player;
            p.yaw = action.yaw.rem_euclid(std::f32::consts::TAU);
            p.dash_remaining -= 1;
            p.velocity.x = p.dash_dir.x * c.dash_speed;
            p.velocity.z = p.dash_dir.z * c.dash_speed;
            p.velocity.y = 0.0;
            return;
        }
        if let Some(climb_speed) = zones.climb_speed {
            let p = &mut self.state.controller.player;
            p.yaw = action.yaw.rem_euclid(std::f32::consts::TAU);
            let input = glam::Vec2::from_array(action.movement).clamp_length_max(1.0);
            let (sin, cos) = p.yaw.sin_cos();
            let right = Vec3::new(cos, 0.0, -sin);
            let horiz = right * (input.x * climb_speed * 0.7);
            let vert = if action.crouch {
                -climb_speed
            } else {
                let sign = if action.pitch < -0.5 { -1.0 } else { 1.0 };
                input.y * climb_speed * sign
            };
            p.velocity.x = horiz.x;
            p.velocity.z = horiz.z;
            p.velocity.y = vert;
            p.grounded = false;
            return;
        }
        if zones.in_fluid {
            let p = &mut self.state.controller.player;
            p.yaw = action.yaw.rem_euclid(std::f32::consts::TAU);
            let input = glam::Vec2::from_array(action.movement).clamp_length_max(1.0);
            let fwd = super::simulation::look_dir(p.yaw, action.pitch);
            let (sin, cos) = p.yaw.sin_cos();
            let right = Vec3::new(cos, 0.0, -sin);
            let mut wish = fwd * input.y + right * input.x;
            if action.jump {
                wish.y += 1.0;
            }
            if action.crouch {
                wish.y -= 1.0;
            }
            let wish_dir = wish.clamp_length_max(1.0);
            let swim_speed = if action.sprint {
                c.sprint_speed * 0.85
            } else {
                c.speed * 0.65
            };
            let target = zones.fluid_flow + wish_dir * swim_speed;
            let damped =
                zones.fluid_flow + (p.velocity - zones.fluid_flow) * (-zones.fluid_drag * DT).exp();
            p.velocity =
                damped + (target - damped).clamp_length_max(c.ground_acceleration * 0.6 * DT);
            return;
        }
        if self.state.controller.player.slide_ticks > 0 {
            let c = &self.state.config;
            let p = &mut self.state.controller.player;
            p.yaw = action.yaw.rem_euclid(std::f32::consts::TAU);
            let flat = p.velocity.with_y(0.0) * (-c.slide_friction * DT).exp();
            p.velocity.x = flat.x;
            p.velocity.z = flat.z;
        } else {
            self.accelerate(action);
        }
        if zones.wind_accel != Vec3::ZERO || zones.wind_drag > 0.0 {
            let p = &mut self.state.controller.player;
            if zones.wind_drag > 0.0 {
                p.velocity *= (-zones.wind_drag * DT).exp();
            }
            p.velocity += zones.wind_accel * DT;
        }
    }

    fn update_height(&mut self, crouch: bool) {
        let c = &self.state.config;
        let p = &self.state.controller.player;
        let goal = if crouch {
            c.crouching_height
        } else {
            c.standing_height
        };
        let delta = c.crouch_transition_speed * DT;
        let target = if (goal - p.height).abs() <= delta {
            goal
        } else {
            p.height + (goal - p.height).signum() * delta
        };
        if p.height == target {
            return;
        }
        if target > p.height {
            // Growing an upright capsule is exactly a sweep of its top sphere.
            // Test only the added volume; existing foot/ground contact cannot
            // obstruct standing up, even within the solver's contact tolerance.
            let center = vector(p.feet + Vec3::Y * (p.height - c.radius));
            if self
                .queries(QueryMask {
                    layers: c.collision_mask,
                    ..Default::default()
                })
                .cast_shape(
                    &rp::Pose::from_translation(center),
                    rp::Vector::Y,
                    &rp::Ball::new(c.radius),
                    rapier3d::parry::query::ShapeCastOptions {
                        max_time_of_impact: target - p.height,
                        target_distance: c.skin,
                        stop_at_penetration: false,
                        ..Default::default()
                    },
                )
                .is_some()
            {
                return;
            }
        }
        let proposed = super::simulation::capsule(c.radius, target);
        self.state.controller.player.height = target;
        self.state.colliders[self.state.controller.collider].set_shape(proposed);
        self.state.bodies[self.state.controller.body].set_translation(
            vector(self.state.controller.player.feet + Vec3::Y * target * 0.5),
            true,
        );
    }

    fn update_jump_with_zones(
        &mut self,
        action: Action,
        zones: &super::volumes::ActorZoneSample,
    ) -> bool {
        if zones.in_fluid
            || zones.climb_speed.is_some()
            || self.state.controller.player.dash_remaining > 0
        {
            let jump_speed = self.state.config.jump_speed;
            let mass = self.state.config.mass;
            let gravity = self.state.config.gravity;
            let terminal_speed = self.state.config.terminal_speed;
            let mut jumped = false;
            if zones.climb_speed.is_some() && action.jump && !self.state.controller.player.jump_held
            {
                self.state.controller.player.velocity.y = jump_speed;
                self.emit(Event::Jumped);
                jumped = true;
            }
            if zones.in_fluid {
                let actor_density = (mass / 0.08).max(1.0);
                let buoy = (zones.fluid_density / actor_density - 1.0) * gravity * 0.25;
                self.state.controller.player.velocity.y = (self.state.controller.player.velocity.y
                    + buoy * DT)
                    .clamp(-terminal_speed * 0.25, terminal_speed * 0.5);
            }
            self.state.controller.player.jump_held = action.jump;
            return jumped;
        }
        if let Some(g_override) = zones.gravity_override {
            let jumped = self.update_jump(action.jump);
            let p = &mut self.state.controller.player;
            // Counteract default -c.gravity applied in update_jump and apply zone gravity vector.
            p.velocity.y += self.state.config.gravity * DT;
            p.velocity += g_override * DT;
            p.velocity.y = p.velocity.y.clamp(
                -self.state.config.terminal_speed,
                self.state.config.terminal_speed,
            );
            return jumped;
        }
        self.update_jump(action.jump)
    }
    fn update_jump(&mut self, jump: bool) -> bool {
        let support = self.state.controller.player.support;
        let conveyor_vel = self.conveyor_world_velocity(support);
        let c = &self.state.config;
        let p = &mut self.state.controller.player;
        if jump && !p.jump_held {
            p.buffer = c.jump_buffer_ticks.max(1);
        }
        p.jump_held = jump;
        if p.grounded {
            p.coyote = c.coyote_ticks.max(1);
            p.extra_jumps_left = c.extra_jumps;
        } else {
            p.coyote = p.coyote.saturating_sub(1);
        }
        let mut jumped = p.buffer > 0 && p.coyote > 0;
        let mut wall_jumped: Option<(Option<u32>, Vec3)> = None;
        let mut standard_or_extra = false;
        if jumped {
            if p.grounded {
                p.velocity += p.support_velocity;
            }
            p.velocity += conveyor_vel;
            p.velocity.y = c.jump_speed + p.support_velocity.y;
            p.support_velocity = Vec3::ZERO;
            p.grounded = false;
            p.coyote = 0;
            p.buffer = 0;
            p.slide_ticks = 0;
            standard_or_extra = true;
        } else if !p.grounded && p.buffer > 0 {
            if c.wall_jump_enabled {
                if let Some(wn) = p.wall_normal {
                    p.velocity.x = wn.x * c.wall_jump_away_speed;
                    p.velocity.z = wn.z * c.wall_jump_away_speed;
                    p.velocity.y = c.wall_jump_up_speed;
                    p.buffer = 0;
                    p.wall_running = false;
                    wall_jumped = Some((p.wall_entity, wn));
                    p.wall_normal = None;
                    jumped = true;
                }
            }
            if !jumped && p.extra_jumps_left > 0 {
                p.extra_jumps_left -= 1;
                p.velocity.y = c.jump_speed;
                p.buffer = 0;
                jumped = true;
                standard_or_extra = true;
            }
        }
        p.buffer = p.buffer.saturating_sub(1);
        if p.wall_running {
            p.velocity.y = (p.velocity.y - c.gravity * c.wall_run_gravity_scale * DT)
                .max(-c.wall_slide_max_fall);
        } else {
            p.velocity.y = (p.velocity.y - c.gravity * DT).max(-c.terminal_speed);
            if c.wall_jump_enabled && !p.grounded && p.wall_normal.is_some() {
                p.velocity.y = p.velocity.y.max(-c.wall_slide_max_fall);
            }
        }
        if let Some((wall, normal)) = wall_jumped {
            self.emit(Event::WallJumped {
                wall,
                normal: normal.to_array(),
            });
        } else if standard_or_extra {
            self.emit(Event::Jumped);
        }
        jumped
    }
    pub(crate) fn finish_player(&mut self) {
        self.correct_platform_transport();
        self.state.controller.player.feet =
            vec3(self.state.bodies[self.state.controller.body].translation())
                - Vec3::Y * (self.state.controller.player.height * 0.5);
        let was_grounded = self.state.controller.player.grounded;
        let ground = if self.state.controller.player.velocity.y <= 0.01 {
            self.ground_probe()
        } else {
            None
        };
        if let Some((id, normal, velocity)) = ground {
            let p = &mut self.state.controller.player;
            // Returning from flight converts horizontal world velocity back to support-relative velocity.
            if !p.grounded {
                p.velocity -= velocity;
            }
            p.grounded = true;
            p.normal = normal;
            p.support = Some(id);
            p.support_velocity = velocity;
            p.velocity.y = 0.;
            if !was_grounded {
                self.emit(Event::Landed { support: Some(id) });
            }
        } else {
            let p = &mut self.state.controller.player;
            if p.grounded {
                p.velocity += p.support_velocity;
            }
            p.grounded = false;
            p.normal = Vec3::Y;
            p.support = None;
            // Keep the last support velocity for coyote-time launch; it is not added again unless jumping.
        }
    }
    fn correct_platform_transport(&mut self) {
        let mut remaining = std::mem::replace(&mut self.state.controller.pending_carry, Vec3::ZERO);
        let Some(support) = self.state.controller.pending_support.take() else {
            return;
        };
        let shape = self.state.colliders[self.state.controller.collider]
            .shared_shape()
            .clone();
        let mut center = self.state.bodies[self.state.controller.body].translation();
        let filter = QueryMask {
            layers: self.state.config.collision_mask,
            exclude: Some(support),
            ..Default::default()
        };
        for _ in 0..4 {
            if remaining.length_squared() < 1e-12 {
                break;
            }
            let hit = self.queries(filter).cast_shape(
                &rp::Pose::from_translation(center),
                vector(remaining),
                shape.as_ref(),
                rapier3d::parry::query::ShapeCastOptions {
                    max_time_of_impact: 1.,
                    target_distance: self.state.config.skin,
                    stop_at_penetration: false,
                    ..Default::default()
                },
            );
            let Some((_, hit)) = hit else {
                center += vector(remaining);
                break;
            };
            let fraction = hit.time_of_impact.max(0.);
            center += vector(remaining) * fraction;
            remaining *= 1. - fraction;
            let normal = vec3(hit.normal1);
            remaining -= normal * remaining.dot(normal).min(0.);
        }
        self.state.bodies[self.state.controller.body].set_translation(center, true);
        self.state
            .bodies
            .propagate_modified_body_positions_to_colliders(&mut self.state.colliders);
        let h = self.state.controller.collider;
        self.state.broad.set_aabb(
            &Self::parameters(),
            h,
            self.state.colliders[h].compute_aabb(),
        );
    }
}
