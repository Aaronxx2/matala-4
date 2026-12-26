use fps_physics::{
    demo_scene, driving_scene,
    engine::{
        mobile::TouchControls,
        replay::{ReplayCommand, ReplayPlayer, ReplayTape},
    },
    graphics::{instance, Gpu, Renderer, View},
    Action, ActorAction, DriveType, Motion, QueryMask, Scene, Simulation, Snapshot, Vec3,
    VehicleInput, DT,
};
use std::{collections::HashSet, sync::Arc, time::Instant};
use winit::{
    application::ApplicationHandler,
    event::{DeviceEvent, ElementState, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowId},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum VehicleCam {
    #[default]
    Chase,
    Hood,
    Cockpit,
}
impl VehicleCam {
    fn next(self) -> Self {
        match self {
            Self::Chase => Self::Hood,
            Self::Hood => Self::Cockpit,
            Self::Cockpit => Self::Chase,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Chase => "chase",
            Self::Hood => "hood",
            Self::Cockpit => "cockpit",
        }
    }
}

#[derive(Clone, Default)]
struct Options {
    report: Option<std::path::PathBuf>,
    limit: Option<u64>,
    scene: Option<std::path::PathBuf>,
    replay: Option<std::path::PathBuf>,
    cursor: usize,
    debug: bool,
    driving: bool,
    capture: Option<std::path::PathBuf>,
    connect: Option<std::net::SocketAddr>,
}
struct State {
    network: Option<fps_physics::engine::network::UdpClient>,
    recording: bool,
    initial: Scene,
    scene_path: Option<std::path::PathBuf>,
    start_driving: bool,
    driving: Option<u32>,
    last_vehicle_input: Option<(u32, VehicleInput)>,
    vehicle_cam: VehicleCam,
    chase_yaw: f32,
    chase_eye: Vec3,
    orbit_yaw: f32,
    orbit_pitch: f32,
    tape: ReplayTape,
    replay: Option<ReplayPlayer>,
    controlled: u32,
    debug: bool,
    overview: bool,
    touch: TouchControls,
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    gpu: Gpu,
    renderer: Renderer,
    config: wgpu::SurfaceConfiguration,
    simulation: Simulation,
    saved: Option<(Snapshot, usize)>,
    previous_eye: Vec3,
    keys: HashSet<KeyCode>,
    yaw: f32,
    pitch: f32,
    captured: bool,
    last: Instant,
    accumulator: f32,
    frames: u64,
    limit: Option<u64>,
    size: (u32, u32),
}
impl State {
    async fn new(window: Arc<Window>, options: Options) -> Result<Self, String> {
        let instance = instance();
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| e.to_string())?;
        let gpu = Gpu::new(&instance, Some(&surface)).await?;
        let size = window.inner_size();
        let config = surface
            .get_default_config(&gpu.adapter, size.width.max(1), size.height.max(1))
            .ok_or("No surface configuration")?;
        surface.configure(&gpu.device, &config);
        let mut replay_scene = None;
        let mut replay = if let Some(path) = &options.replay {
            let tape: ReplayTape =
                serde_json::from_slice(&read_file(path)?).map_err(|e| e.to_string())?;
            replay_scene = Some(tape.scene.clone());
            Some(ReplayPlayer::new(tape).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let initial = if options.connect.is_some() {
            fps_physics::engine::network::network_scene()
        } else if let Some(path) = &options.scene {
            load_scene_or_blueprint(path)?
        } else if options.driving {
            driving_scene()
        } else {
            replay_scene.unwrap_or_else(demo_scene)
        };
        let mut simulation = Simulation::new(initial.clone()).map_err(|e| e.to_string())?;
        if let Some(player) = &mut replay {
            player
                .seek(options.cursor.min(player.len()))
                .map_err(|e| e.to_string())?;
            simulation.restore(&player.simulation().snapshot());
        }
        simulation.set_diagnostics(options.debug);
        let start_driving = options.driving && replay.is_none() && options.connect.is_none();
        let driving = if start_driving {
            simulation.vehicle_ids().into_iter().next()
        } else {
            None
        };
        let previous_eye = simulation.eye();
        let (chase_yaw, chase_eye) =
            driving
                .and_then(|vid| simulation.vehicle(vid).ok())
                .map_or((0.0, previous_eye), |v| {
                    let rot = glam::Quat::from_array(v.rotation);
                    let fwd = rot * Vec3::Z;
                    let y = fwd.x.atan2(fwd.z);
                    let pos = Vec3::from_array(v.position);
                    (y, pos - fwd * 6.2 + Vec3::Y * 2.35)
                });
        let renderer = Renderer::new(
            &gpu,
            &simulation,
            config.format,
            (config.width, config.height),
        );
        Ok(Self {
            network: options
                .connect
                .map(fps_physics::engine::network::UdpClient::connect)
                .transpose()
                .map_err(|e| e.to_string())?,
            recording: true,
            initial: initial.clone(),
            scene_path: options.scene.clone(),
            start_driving,
            driving,
            last_vehicle_input: None,
            vehicle_cam: VehicleCam::Chase,
            chase_yaw,
            chase_eye,
            orbit_yaw: 0.0,
            orbit_pitch: 0.0,
            tape: ReplayTape::new(initial),
            replay,
            controlled: 0,
            debug: options.debug,
            overview: false,
            touch: TouchControls::new(size.width.max(1) as f32, size.height.max(1) as f32)
                .map_err(|e| e.to_string())?,
            window,
            surface,
            gpu,
            renderer,
            config,
            simulation,
            saved: None,
            previous_eye,
            keys: HashSet::new(),
            yaw: 0.,
            pitch: 0.,
            captured: false,
            last: Instant::now(),
            accumulator: 0.,
            frames: 0,
            limit: options.limit,
            size: (size.width, size.height),
        })
    }
    fn capture(&mut self, grab: bool) {
        if grab {
            let result = self
                .window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| self.window.set_cursor_grab(CursorGrabMode::Confined));
            self.captured = result.is_ok();
        } else {
            let _ = self.window.set_cursor_grab(CursorGrabMode::None);
            self.captured = false;
        }
        self.window.set_cursor_visible(!self.captured);
    }
    fn resize(&mut self, width: u32, height: u32) {
        self.size = (width, height);
        if width == 0 || height == 0 {
            return;
        }
        if let Err(e) = self.touch.resize(width as f32, height as f32) {
            eprintln!("{e}");
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.gpu.device, &self.config);
        self.renderer.resize(&self.gpu, (width, height));
    }
    fn action(&self) -> Action {
        if self.driving.is_some() {
            return Action {
                yaw: self.yaw,
                pitch: self.pitch,
                ..Default::default()
            };
        }
        let any = |codes: &[KeyCode]| codes.iter().any(|key| self.keys.contains(key));
        let forward = any(&[KeyCode::KeyW, KeyCode::KeyZ]) as i8 - any(&[KeyCode::KeyS]) as i8;
        let right = any(&[KeyCode::KeyD]) as i8 - any(&[KeyCode::KeyA, KeyCode::KeyQ]) as i8;
        let touch = self.touch.action(self.yaw);
        Action {
            movement: [
                right as f32 + touch.movement[0],
                forward as f32 + touch.movement[1],
            ],
            yaw: self.yaw,
            pitch: self.pitch,
            jump: any(&[KeyCode::Space]) || touch.jump,
            crouch: any(&[KeyCode::ControlLeft, KeyCode::ControlRight]) || touch.crouch,
            sprint: any(&[KeyCode::ShiftLeft, KeyCode::ShiftRight]) || touch.sprint,
            dash: any(&[KeyCode::KeyF]),
            grab: any(&[KeyCode::KeyE]),
        }
    }
    fn vehicle_input(&self) -> VehicleInput {
        let any = |codes: &[KeyCode]| codes.iter().any(|key| self.keys.contains(key));
        let throttle = if any(&[KeyCode::KeyW, KeyCode::KeyZ, KeyCode::ArrowUp]) {
            1.0
        } else {
            0.0
        };
        let brake = if any(&[KeyCode::KeyS, KeyCode::ArrowDown]) {
            1.0
        } else {
            0.0
        };
        let steer_r = any(&[KeyCode::KeyD, KeyCode::ArrowRight]) as i8;
        let steer_l = any(&[KeyCode::KeyA, KeyCode::KeyQ, KeyCode::ArrowLeft]) as i8;
        let shift_up = any(&[KeyCode::ShiftLeft, KeyCode::ShiftRight]) as i8;
        let shift_dn = any(&[KeyCode::ControlLeft, KeyCode::ControlRight]) as i8;
        VehicleInput {
            throttle,
            brake,
            steer: (steer_r - steer_l) as f32,
            handbrake: any(&[KeyCode::Space]),
            shift: shift_up - shift_dn,
            clutch: 0.0,
        }
    }
    fn apply_vehicle_input(&mut self, id: u32, input: VehicleInput) {
        if self.last_vehicle_input == Some((id, input)) {
            return;
        }
        let command = ReplayCommand::VehicleInput { id, input };
        if command.apply(&mut self.simulation).is_ok() {
            self.last_vehicle_input = Some((id, input));
            if self.recording {
                let _ = self.tape.push(command);
            }
        }
    }
    fn toggle_vehicle(&mut self) {
        if self.replay.is_some() || self.network.is_some() {
            return;
        }
        if let Some(vid) = self.driving.take() {
            self.apply_vehicle_input(
                vid,
                VehicleInput {
                    handbrake: true,
                    ..Default::default()
                },
            );
            self.orbit_yaw = 0.0;
            self.orbit_pitch = 0.0;
            self.previous_eye = self
                .simulation
                .actor_eye(self.controlled)
                .unwrap_or_else(|_| self.simulation.eye());
            return;
        }
        let eye = self
            .simulation
            .actor_eye(self.controlled)
            .unwrap_or_else(|_| self.simulation.eye());
        let best = self.simulation.vehicles().into_iter().min_by(|a, b| {
            let da = Vec3::from_array(a.position).distance_squared(eye);
            let db = Vec3::from_array(b.position).distance_squared(eye);
            da.total_cmp(&db)
        });
        if let Some(v) = best {
            self.enter_vehicle(v.id);
        }
    }
    fn enter_vehicle(&mut self, vid: u32) {
        if let Ok(v) = self.simulation.vehicle(vid) {
            self.driving = Some(vid);
            self.orbit_yaw = 0.0;
            self.orbit_pitch = 0.0;
            let rot = glam::Quat::from_array(v.rotation);
            let fwd = rot * Vec3::Z;
            self.chase_yaw = fwd.x.atan2(fwd.z);
            self.chase_eye = Vec3::from_array(v.position) - fwd * 6.2 + Vec3::Y * 2.35;
        }
    }
    fn cycle_vehicle(&mut self) {
        let Some(cur) = self.driving else {
            return;
        };
        let ids = self.simulation.vehicle_ids();
        if ids.len() <= 1 {
            return;
        }
        self.apply_vehicle_input(
            cur,
            VehicleInput {
                handbrake: true,
                ..Default::default()
            },
        );
        let next = (ids.iter().position(|&id| id == cur).unwrap_or(0) + 1) % ids.len();
        self.enter_vehicle(ids[next]);
    }
    fn toggle_transmission(&mut self) {
        let Some(vid) = self.driving else {
            return;
        };
        if let Ok(spec) = self.simulation.vehicle_spec(vid) {
            let next = !spec.auto_transmission;
            let _ = self.simulation.set_vehicle_auto_transmission(vid, next);
        }
    }
    fn switch_scene(&mut self, scene: Scene, drive_first: bool) {
        if self.network.is_some() || self.replay.is_some() {
            return;
        }
        self.initial = scene;
        self.start_driving = drive_first;
        self.reset();
    }
    fn frame(&mut self) -> Result<(), String> {
        let now = Instant::now();
        self.accumulator += (now - self.last).as_secs_f32().min(DT * 8.);
        self.last = now;
        if self.size.0 == 0 || self.size.1 == 0 {
            self.accumulator = 0.;
            return Ok(());
        }
        let look = self.touch.take_look_delta();
        self.yaw = (self.yaw + look[0]).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch + look[1]).clamp(-1.5, 1.5);
        if self.simulation.actor(self.controlled).is_err() {
            self.controlled = 0;
        }
        if let Some(network) = &mut self.network {
            network.poll().map_err(|e| e.to_string())?;
            network.set_diagnostics(self.debug);
            if let Ok(prediction) = network.predictor() {
                let actor = prediction.actor();
                self.simulation.restore(&prediction.simulation().snapshot());
                if self.controlled != actor {
                    self.controlled = actor;
                    self.previous_eye = self
                        .simulation
                        .actor_eye(actor)
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        let action = self.action();
        if self.replay.is_some() {
            self.accumulator = 0.;
            self.previous_eye = self
                .simulation
                .actor_eye(self.controlled)
                .map_err(|e| e.to_string())?;
        }
        while self.accumulator >= DT && self.replay.is_none() {
            self.previous_eye = self
                .simulation
                .actor_eye(self.controlled)
                .map_err(|e| e.to_string())?;
            if let Some(network) = &mut self.network {
                if network.connected() {
                    network.step(action).map_err(|e| e.to_string())?;
                    self.simulation.restore(
                        &network
                            .predictor()
                            .map_err(|e| e.to_string())?
                            .simulation()
                            .snapshot(),
                    );
                }
            } else {
                if let Some(vid) = self.driving {
                    if self.simulation.vehicle(vid).is_ok() {
                        let vin = self.vehicle_input();
                        self.apply_vehicle_input(vid, vin);
                    } else {
                        self.driving = None;
                    }
                }
                let mut actions = vec![ActorAction {
                    id: self.controlled,
                    action,
                }];
                for id in self
                    .simulation
                    .actor_ids()
                    .into_iter()
                    .filter(|&id| id != self.controlled && id != 0)
                {
                    let phase = (self.simulation.tick() / 240 + id as u64) % 2;
                    actions.push(ActorAction {
                        id,
                        action: Action {
                            movement: [0., if phase == 0 { 0.5 } else { -0.5 }],
                            ..Default::default()
                        },
                    });
                }
                self.simulation
                    .step_actors(&actions)
                    .map_err(|e| e.to_string())?;
                if self.recording {
                    if let Err(e) = self.tape.push(ReplayCommand::Tick { actions }) {
                        self.recording = false;
                        eprintln!("{e}");
                    }
                }
            }
            self.accumulator -= DT;
        }
        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.resize(self.size.0, self.size.1);
                return Ok(());
            }
            Err(wgpu::SurfaceError::Timeout) => return Ok(()),
            Err(e) => return Err(e.to_string()),
        };
        let (eye, yaw, pitch, fov_degrees, hide_actor) = if let Some(vid) = self.driving {
            if let (Ok(v), Ok(spec)) = (
                self.simulation.vehicle(vid),
                self.simulation.vehicle_spec(vid),
            ) {
                let pos = Vec3::from_array(v.position);
                let rot = glam::Quat::from_array(v.rotation);
                let fwd = (rot * Vec3::Z).normalize_or_zero();
                let vel = Vec3::from_array(v.linear_velocity);
                let speed = v.speed_mps;
                let dyn_fov = (72.0 + (speed / 55.0).clamp(0.0, 1.0) * 14.0).clamp(72.0, 88.0);
                if self.overview {
                    (
                        pos + Vec3::new(0.0, 14.0, -18.0),
                        0.0,
                        -0.62,
                        72.0,
                        u32::MAX,
                    )
                } else {
                    match self.vehicle_cam {
                        VehicleCam::Chase => {
                            // Blend heading smoothly toward velocity direction when moving forward
                            // so drifts naturally open the camera angle into the slide.
                            let vel_flat = Vec3::new(vel.x, 0.0, vel.z);
                            let fwd_flat = Vec3::new(fwd.x, 0.0, fwd.z).normalize_or_zero();
                            let desired_dir = if v.forward_speed > 3.5
                                && vel_flat.length_squared() > 9.0
                            {
                                (fwd_flat * 0.65 + vel_flat.normalize() * 0.35).normalize_or_zero()
                            } else {
                                fwd_flat
                            };
                            let target_yaw = desired_dir.x.atan2(desired_dir.z);
                            let mut diff =
                                (target_yaw - self.chase_yaw).rem_euclid(std::f32::consts::TAU);
                            if diff > std::f32::consts::PI {
                                diff -= std::f32::consts::TAU;
                            }
                            self.chase_yaw =
                                (self.chase_yaw + diff * 0.10).rem_euclid(std::f32::consts::TAU);
                            if v.speed_mps > 2.5 && !self.captured {
                                self.orbit_yaw *= 0.94;
                                self.orbit_pitch *= 0.94;
                            }
                            let cam_yaw = self.chase_yaw + self.orbit_yaw;
                            let cam_pitch = (-0.20 + self.orbit_pitch).clamp(-1.1, 0.35);
                            let cam_fwd = Vec3::new(
                                cam_yaw.sin() * cam_pitch.cos(),
                                cam_pitch.sin(),
                                cam_yaw.cos() * cam_pitch.cos(),
                            );
                            let target_eye = pos
                                - Vec3::new(cam_yaw.sin(), 0.0, cam_yaw.cos()) * 6.2
                                + Vec3::Y * (2.35 - self.orbit_pitch * 2.5);
                            self.chase_eye = self.chase_eye.lerp(target_eye, 0.22);
                            let look_target = pos + Vec3::Y * 0.65 + fwd * 1.4;
                            let look_dir = (look_target - self.chase_eye).normalize_or_zero();
                            let final_yaw = if self.orbit_yaw.abs() > 0.02 {
                                cam_yaw
                            } else {
                                look_dir.x.atan2(look_dir.z)
                            };
                            let final_pitch = if self.orbit_yaw.abs() > 0.02 {
                                cam_fwd.y.clamp(-0.98, 0.98).asin()
                            } else {
                                look_dir.y.clamp(-0.98, 0.98).asin()
                            };
                            (self.chase_eye, final_yaw, final_pitch, dyn_fov, u32::MAX)
                        }
                        VehicleCam::Hood => {
                            let eye = pos + rot * Vec3::new(0.0, 0.72, 0.75);
                            let y = fwd.x.atan2(fwd.z) + self.orbit_yaw;
                            let p = (fwd.y.clamp(-0.95, 0.95).asin() - 0.04 + self.orbit_pitch)
                                .clamp(-1.2, 1.2);
                            (eye, y, p, dyn_fov + 2.0, u32::MAX)
                        }
                        VehicleCam::Cockpit => {
                            let eye = pos + rot * Vec3::from_array(spec.seat_offset);
                            let y = fwd.x.atan2(fwd.z) + self.orbit_yaw;
                            let p = (fwd.y.clamp(-0.95, 0.95).asin() - 0.03 + self.orbit_pitch)
                                .clamp(-1.2, 1.2);
                            (eye, y, p, dyn_fov, u32::MAX)
                        }
                    }
                }
            } else {
                (
                    self.previous_eye,
                    self.yaw,
                    self.pitch,
                    75.0,
                    self.controlled,
                )
            }
        } else if self.overview {
            (
                self.simulation
                    .actor_eye(self.controlled)
                    .map_err(|e| e.to_string())?
                    + Vec3::new(0., 4., -8.),
                self.yaw,
                -0.3,
                75.0,
                u32::MAX,
            )
        } else {
            (
                self.previous_eye.lerp(
                    self.simulation
                        .actor_eye(self.controlled)
                        .map_err(|e| e.to_string())?,
                    self.accumulator / DT,
                ),
                self.yaw,
                self.pitch,
                75.0,
                self.controlled,
            )
        };
        let encoder = self.renderer.render(
            &self.gpu,
            &frame.texture.create_view(&Default::default()),
            &View {
                debug: self.debug,
                actor: hide_actor,
                vehicle: self.driving,
                fov_degrees,
                size: (self.config.width, self.config.height),
                eye,
                yaw,
                pitch,
            },
            &self.simulation,
        );
        self.gpu.queue.submit(Some(encoder.finish()));
        frame.present();
        self.frames += 1;
        if self.frames.is_multiple_of(15) {
            if let Some(vid) = self.driving {
                if let (Ok(v), Ok(spec)) = (
                    self.simulation.vehicle(vid),
                    self.simulation.vehicle_spec(vid),
                ) {
                    let gear_str = if v.gear < 0 {
                        "R".to_string()
                    } else if v.gear == 0 {
                        "N".to_string()
                    } else {
                        v.gear.to_string()
                    };
                    let drive_str = match spec.drive_type {
                        DriveType::Fwd => "FWD",
                        DriveType::Rwd => "RWD",
                        DriveType::Awd => "AWD",
                    };
                    let mode_str = if spec.auto_transmission {
                        "AUTO"
                    } else {
                        "MAN"
                    };
                    self.window.set_title(&format!(
                        "FPS Physics | CAR #{vid} ({drive_str} {mode_str}) | {:5.1} km/h | G:{gear_str} | {:4.0} RPM | {} | cam:{} | V exit · Tab car · C cam · M auto/man · Space HB · 1/2 scene · F3 debug · R reset",
                        v.speed_kmh,
                        v.rpm,
                        if v.abs_active { "ABS" } else if v.handbrake { "HB" } else { "OK" },
                        self.vehicle_cam.label(),
                    ));
                }
            } else if self.frames.is_multiple_of(30) {
                let player = self
                    .simulation
                    .actor(self.controlled)
                    .map_err(|e| e.to_string())?;
                self.window.set_title(&format!("FPS Physics 0.3 | VULKAN | tick {} | {:.1} m/s | {} | WASD · Space · Ctrl · F dash · E grab · V drive · 1/2 scene · G shot · X boom · R reset",self.simulation.tick(),Vec3::from_array(player.velocity).length(),if player.grounded{"ground"}else{"air"}));
            }
        }
        Ok(())
    }
    fn fire_projectile(&mut self) {
        if self.replay.is_some() || self.network.is_some() {
            return;
        }
        let direction = Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.cos() * self.pitch.cos(),
        );
        let eye = self
            .simulation
            .actor_eye(self.controlled)
            .unwrap_or_else(|_| self.simulation.eye());
        let id = (self.simulation.tick() as u32).saturating_mul(17).max(1) + 50_000;
        let command = ReplayCommand::SpawnProjectile {
            projectile: fps_physics::ProjectileSpec {
                id,
                origin: (eye + direction * 0.6).to_array(),
                velocity: (direction * 26.0 + Vec3::Y * 2.0).to_array(),
                radius: 0.14,
                gravity_scale: 1.0,
                mass: 4.0,
                restitution: 0.6,
                max_bounces: 3,
                ttl_ticks: 240,
                explosion_radius: Some(4.5),
                explosion_impulse: 450.0,
                explode_on_impact: false,
                collision_mask: u32::MAX,
                exclude: Some(self.controlled),
                color: [1.0, 0.72, 0.18],
            },
        };
        if command.apply(&mut self.simulation).is_ok() {
            let _ = self.tape.push(command);
        }
    }
    fn trigger_explosion(&mut self) {
        if self.replay.is_some() || self.network.is_some() {
            return;
        }
        let direction = Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.cos() * self.pitch.cos(),
        );
        let eye = self
            .simulation
            .actor_eye(self.controlled)
            .unwrap_or_else(|_| self.simulation.eye());
        let center = self
            .simulation
            .raycast(
                eye,
                direction * 25.,
                QueryMask {
                    exclude: Some(self.controlled),
                    include_player: true,
                    ..Default::default()
                },
            )
            .ok()
            .flatten()
            .map_or((eye + direction * 8.).to_array(), |h| {
                (Vec3::from_array(h.point) + Vec3::from_array(h.normal) * 0.1).to_array()
            });
        let command = ReplayCommand::Explode {
            center,
            radius: 6.0,
            impulse: 600.0,
            occlusion: true,
        };
        if command.apply(&mut self.simulation).is_ok() {
            let _ = self.tape.push(command);
        }
    }
    fn push(&mut self) {
        if self.replay.is_some() || self.network.is_some() {
            return;
        }
        if self
            .simulation
            .actor_status(self.controlled)
            .is_ok_and(|st| st.held_entity.is_some())
        {
            let command = ReplayCommand::ThrowHeld {
                actor_id: self.controlled,
            };
            if command.apply(&mut self.simulation).is_ok() {
                let _ = self.tape.push(command);
            }
            return;
        }
        let direction = Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.cos() * self.pitch.cos(),
        );
        if let Ok(Some(hit)) = self.simulation.raycast(
            self.simulation
                .actor_eye(self.controlled)
                .unwrap_or_else(|_| self.simulation.eye()),
            direction * 30.,
            QueryMask {
                exclude: Some(self.controlled),
                include_player: true,
                ..Default::default()
            },
        ) {
            if self
                .simulation
                .body(hit.entity)
                .is_ok_and(|body| body.motion == Motion::Dynamic)
            {
                let command = ReplayCommand::Impulse {
                    id: hit.entity,
                    impulse: (direction * 100.).to_array(),
                };
                match command.apply(&mut self.simulation) {
                    Ok(()) => {
                        if let Err(e) = self.tape.push(command) {
                            eprintln!("{e}");
                        }
                    }
                    Err(e) => eprintln!("{e}"),
                }
            }
        }
    }
    fn reset(&mut self) {
        if self.network.is_some() {
            return;
        }
        self.recording = true;
        match Simulation::new(self.initial.clone()) {
            Ok(simulation) => {
                self.simulation = simulation;
                self.simulation.set_diagnostics(self.debug);
                self.tape = ReplayTape::new(self.initial.clone());
                self.replay = None;
                self.last_vehicle_input = None;
                self.driving = None;
                self.touch.clear();
                self.previous_eye = self.simulation.eye();
                self.yaw = 0.;
                self.pitch = 0.;
                self.orbit_yaw = 0.;
                self.orbit_pitch = 0.;
                self.accumulator = 0.;
                self.last = Instant::now();
                if self.start_driving {
                    if let Some(vid) = self.simulation.vehicle_ids().into_iter().next() {
                        self.enter_vehicle(vid);
                    }
                }
            }
            Err(e) => eprintln!("{e}"),
        }
    }
    fn save_capture(&self, path: Option<&std::path::Path>) -> Result<(), String> {
        if self.replay.is_some() {
            return Err(
                "capture is available in live mode; keep the original replay file when inspecting"
                    .into(),
            );
        }
        if self.network.is_some() {
            return Err("network sessions are captured on the authoritative server, not as local-only input tapes".into());
        }
        if !self.recording {
            return Err("replay buffer full; reset before making a new capture".into());
        }
        let target = path.map(std::path::Path::to_path_buf).unwrap_or_else(|| {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            std::path::PathBuf::from(format!(
                "captures/capture-{now}-tick{}.json",
                self.simulation.tick()
            ))
        });
        if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let payload = serde_json::to_vec_pretty(&self.tape).map_err(|e| e.to_string())?;
        if payload.len() > 32 * 1024 * 1024 {
            return Err(
                "capture exceeds the 32 MiB replay file budget; capture a shorter session".into(),
            );
        }
        std::fs::write(&target, payload).map_err(|e| e.to_string())?;
        eprintln!("Replay saved: {}", target.display());
        Ok(())
    }
    fn seek_replay(&mut self, direction: i32) {
        if let Some(replay) = &mut self.replay {
            let cursor = if direction == i32::MIN {
                0
            } else if direction == i32::MAX {
                replay.len()
            } else {
                replay
                    .cursor()
                    .saturating_add_signed(direction as isize)
                    .min(replay.len())
            };
            match replay.seek(cursor) {
                Ok(()) => {
                    self.simulation.restore(&replay.simulation().snapshot());
                    self.previous_eye = self.simulation.eye();
                    self.yaw = self.simulation.player().yaw;
                }
                Err(e) => eprintln!("{e}"),
            }
        }
    }
}
struct ResumeData {
    snapshot: Snapshot,
    tape: ReplayTape,
    initial: Scene,
    controlled: u32,
    yaw: f32,
    pitch: f32,
    overview: bool,
    debug: bool,
    recording: bool,
    replay_cursor: Option<usize>,
}
#[derive(Default)]
struct App {
    state: Option<State>,
    error: Option<String>,
    options: Options,
    suspended: Option<ResumeData>,
}
impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let result = event_loop
            .create_window(
                Window::default_attributes()
                    .with_title("FPS Physics · Vulkan · click to look · ZQSD/WASD")
                    .with_inner_size(winit::dpi::LogicalSize::new(1280, 720)),
            )
            .map_err(|e| e.to_string())
            .and_then(|w| pollster::block_on(State::new(Arc::new(w), self.options.clone())));
        match result {
            Ok(mut s) => {
                if let Some(resume) = self.suspended.take() {
                    if let (Some(replay), Some(cursor)) = (&mut s.replay, resume.replay_cursor) {
                        if let Err(e) = replay.seek(cursor) {
                            self.error = Some(e.to_string());
                            event_loop.exit();
                            return;
                        }
                    }
                    s.simulation.restore(&resume.snapshot);
                    s.tape = resume.tape;
                    s.initial = resume.initial;
                    s.controlled = resume.controlled;
                    s.yaw = resume.yaw;
                    s.pitch = resume.pitch;
                    s.overview = resume.overview;
                    s.debug = resume.debug;
                    s.recording = resume.recording;
                    s.simulation.set_diagnostics(s.debug);
                    s.previous_eye = s
                        .simulation
                        .actor_eye(s.controlled)
                        .unwrap_or_else(|_| s.simulation.eye());
                }
                self.state = Some(s);
            }
            Err(e) => {
                self.error = Some(e);
                event_loop.exit();
            }
        }
    }
    fn suspended(&mut self, _: &ActiveEventLoop) {
        if let Some(s) = self.state.take() {
            self.suspended = Some(ResumeData {
                snapshot: s.simulation.snapshot(),
                tape: s.tape,
                initial: s.initial,
                controlled: s.controlled,
                yaw: s.yaw,
                pitch: s.pitch,
                overview: s.overview,
                debug: s.debug,
                recording: s.recording,
                replay_cursor: s.replay.as_ref().map(|r| r.cursor()),
            });
        }
    }
    fn device_event(&mut self, _: &ActiveEventLoop, _: winit::event::DeviceId, event: DeviceEvent) {
        if let Some(s) = &mut self.state {
            if let DeviceEvent::MouseMotion { delta: (x, y) } = event {
                if s.captured {
                    if s.driving.is_some() {
                        s.orbit_yaw = (s.orbit_yaw + x as f32 * 0.0025).clamp(-2.8, 2.8);
                        s.orbit_pitch = (s.orbit_pitch - y as f32 * 0.002).clamp(-0.7, 0.45);
                    } else {
                        s.yaw = (s.yaw + x as f32 * 0.002).rem_euclid(std::f32::consts::TAU);
                        s.pitch = (s.pitch - y as f32 * 0.002).clamp(-1.5, 1.5);
                    }
                }
            }
        }
    }
    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(s) = &mut self.state else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => s.resize(size.width, size.height),
            WindowEvent::Focused(false) => {
                s.keys.clear();
                s.touch.clear();
                s.capture(false);
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => s.capture(true),
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Right,
                ..
            } => s.push(),
            WindowEvent::Touch(touch) => {
                use winit::event::TouchPhase;
                let p = [touch.location.x as f32, touch.location.y as f32];
                let result = match touch.phase {
                    TouchPhase::Started => s.touch.down(touch.id, p),
                    TouchPhase::Moved => s.touch.moved(touch.id, p),
                    TouchPhase::Ended | TouchPhase::Cancelled => {
                        s.touch.up(touch.id);
                        Ok(())
                    }
                };
                if let Err(e) = result {
                    eprintln!("{e}");
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if event.state == ElementState::Pressed {
                        s.keys.insert(code);
                        if code == KeyCode::Escape {
                            s.capture(false);
                        }
                        if !event.repeat {
                            match code {
                                KeyCode::KeyR => s.reset(),
                                KeyCode::KeyV => s.toggle_vehicle(),
                                KeyCode::KeyC if s.driving.is_some() => {
                                    s.vehicle_cam = s.vehicle_cam.next();
                                    s.orbit_yaw = 0.0;
                                    s.orbit_pitch = 0.0;
                                }
                                KeyCode::KeyM if s.driving.is_some() => s.toggle_transmission(),
                                KeyCode::Digit1 => s.switch_scene(demo_scene(), false),
                                KeyCode::Digit2 => s.switch_scene(driving_scene(), true),
                                KeyCode::KeyG if s.driving.is_none() => s.fire_projectile(),
                                KeyCode::KeyX if s.driving.is_none() => s.trigger_explosion(),
                                KeyCode::F3 => {
                                    s.debug = !s.debug;
                                    s.simulation.set_diagnostics(s.debug);
                                }
                                KeyCode::F4 => s.overview = !s.overview,
                                KeyCode::F6 => {
                                    if let Err(e) = s.save_capture(None) {
                                        eprintln!("{e}");
                                    }
                                }
                                KeyCode::F7 if s.network.is_none() && s.replay.is_none() => {
                                    if let Some(path) = s.scene_path.clone() {
                                        match load_scene_or_blueprint(&path) {
                                            Ok(scene) => {
                                                let drive = s.driving.is_some()
                                                    && !scene.vehicles.is_empty();
                                                s.switch_scene(scene, drive);
                                            }
                                            Err(e) => eprintln!("Reload failed: {e}"),
                                        }
                                    }
                                }
                                KeyCode::Tab if s.network.is_none() => {
                                    if s.driving.is_some() {
                                        s.cycle_vehicle();
                                    } else {
                                        let ids = s.simulation.actor_ids();
                                        let next = (ids
                                            .iter()
                                            .position(|&id| id == s.controlled)
                                            .unwrap_or(0)
                                            + 1)
                                            % ids.len();
                                        s.controlled = ids[next];
                                        s.previous_eye = s
                                            .simulation
                                            .actor_eye(s.controlled)
                                            .unwrap_or_else(|_| s.simulation.eye());
                                        s.yaw =
                                            s.simulation.actor(s.controlled).map_or(0., |p| p.yaw);
                                    }
                                }
                                KeyCode::ArrowLeft if s.replay.is_some() => s.seek_replay(-1),
                                KeyCode::ArrowRight if s.replay.is_some() => s.seek_replay(1),
                                KeyCode::Home if s.replay.is_some() => s.seek_replay(i32::MIN),
                                KeyCode::End if s.replay.is_some() => s.seek_replay(i32::MAX),
                                KeyCode::F5 if s.network.is_none() && s.replay.is_none() => {
                                    s.saved = Some((s.simulation.snapshot(), s.tape.commands.len()))
                                }
                                KeyCode::F9 if s.network.is_none() && s.replay.is_none() => {
                                    if let Some((saved, cursor)) = &s.saved {
                                        s.simulation.restore(saved);
                                        if let Err(e) = s.tape.truncate(*cursor) {
                                            eprintln!("{e}");
                                        }
                                        s.previous_eye = s.simulation.eye();
                                        s.yaw = s.simulation.player().yaw;
                                        s.accumulator = 0.;
                                        s.last = Instant::now();
                                    }
                                }
                                _ => {}
                            }
                        }
                    } else {
                        s.keys.remove(&code);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = s.frame() {
                    self.error = Some(e);
                    event_loop.exit();
                }
                if s.limit.is_some_and(|limit| s.frames >= limit) {
                    if let Some(path) = &self.options.capture {
                        if let Err(e) = s.save_capture(Some(path)) {
                            self.error = Some(e);
                        }
                    }
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }
    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let Some(s) = &self.state {
            if s.size.0 > 0 && s.size.1 > 0 {
                s.window.request_redraw();
            }
        }
    }
}
fn read_file(path: &std::path::Path) -> Result<Vec<u8>, String> {
    if std::fs::metadata(path).map_err(|e| e.to_string())?.len() > 32 * 1024 * 1024 {
        return Err("file exceeds 32 MiB".into());
    }
    std::fs::read(path).map_err(|e| e.to_string())
}
fn load_scene_or_blueprint(path: &std::path::Path) -> Result<Scene, String> {
    let bytes = read_file(path)?;
    if let Ok(scene) = serde_json::from_slice::<Scene>(&bytes) {
        return Ok(scene);
    }
    let bp: fps_physics::MapBlueprint = serde_json::from_slice(&bytes)
        .map_err(|e| format!("failed to parse as Scene or MapBlueprint: {e}"))?;
    let (scene, _) = bp.compile().map_err(|e| e.to_string())?;
    Ok(scene)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut options = Options::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--smoke-frames" => {
                options.limit = Some(args.next().ok_or("missing frame count")?.parse()?)
            }
            "--connect" => {
                options.connect = Some(args.next().ok_or("missing server address")?.parse()?)
            }
            "--report" => options.report = Some(args.next().ok_or("missing report path")?.into()),
            "--scene" => options.scene = Some(args.next().ok_or("missing scene path")?.into()),
            "--replay" => options.replay = Some(args.next().ok_or("missing replay path")?.into()),
            "--cursor" => options.cursor = args.next().ok_or("missing cursor")?.parse()?,
            "--debug" => options.debug = true,
            "--driving" => options.driving = true,
            "--capture" => {
                options.capture = Some(args.next().ok_or("missing capture path")?.into())
            }
            _ => return Err(format!("unknown option {arg}").into()),
        }
    }
    if options.connect.is_some() && (options.scene.is_some() || options.replay.is_some()) {
        return Err("--connect uses the reference network scene; choose either network, scene, or replay mode".into());
    }
    if options.replay.is_some() && options.scene.is_some() {
        return Err("a replay owns its scene; do not combine --scene and --replay".into());
    }
    let event_loop = EventLoop::new()?;
    let mut app = App {
        options,
        ..Default::default()
    };
    event_loop.run_app(&mut app)?;
    if let (Some(path), Some(state)) = (&app.options.report, &app.state) {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let network=state.network.as_ref().map(|n|serde_json::json!({"connected":n.connected(),"authority_packets":n.authority_packets()}));
        std::fs::write(
            path,
            serde_json::to_vec_pretty(
                &serde_json::json!({"frames":state.frames,"actor":state.controlled,"tick":state.simulation.tick(),"hash":state.simulation.state_hash()?,"network":network,"stats":state.simulation.stats(),"cursor":state.replay.as_ref().map(|r|r.cursor()),"debug":state.debug}),
            )?,
        )?;
    }
    if let Some(e) = app.error {
        return Err(e.into());
    }
    Ok(())
}
