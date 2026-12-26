//! Bounded authoritative UDP reference transport and client prediction.
//! Network packets contain validated DTOs, never serialized Rapier internals.
use super::{
    invalid, missing, rp, vector, ActorAction, ActorSpec, BodyState, Motion, PlayerState, Result,
    Scene, Simulation,
};
use crate::{Action, Vec3};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    io::ErrorKind,
    net::{SocketAddr, UdpSocket},
};
pub const MAX_DATAGRAM: usize = 1200;
const MAGIC: &[u8; 5] = b"FPSN3";
pub const MAX_PENDING: usize = 256;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AuthorityActor {
    pub id: u32,
    pub state: PlayerState,
    pub jump_held: bool,
    pub buffer: u8,
    pub coyote: u8,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AuthorityFrame {
    pub signature: String,
    pub tick: u64,
    pub actor: u32,
    pub acknowledged_input: u64,
    pub actors: Vec<AuthorityActor>,
    pub bodies: Vec<BodyState>,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct InputCommand {
    pub sequence: u64,
    pub action: Action,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Packet {
    Hello {
        signature: String,
    },
    Inputs {
        actor: u32,
        frames: Vec<InputCommand>,
    },
    Authority(AuthorityFrame),
}
pub fn encode(packet: &Packet) -> Result<Vec<u8>> {
    let payload = rmp_serde::to_vec(packet).map_err(|e| invalid(e.to_string()))?;
    if payload.len() + MAGIC.len() > MAX_DATAGRAM {
        return Err(invalid(
            "network packet exceeds 1200 bytes; reduce replicated actors/bodies",
        ));
    }
    let mut bytes = Vec::with_capacity(payload.len() + 5);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&payload);
    Ok(bytes)
}
pub fn decode(bytes: &[u8]) -> Result<Packet> {
    if bytes.len() < 6 || bytes.len() > MAX_DATAGRAM || &bytes[..5] != MAGIC {
        return Err(invalid("network packet size/version mismatch"));
    }
    let cursor = std::io::Cursor::new(&bytes[5..]);
    let mut deserializer = rmp_serde::Deserializer::new(cursor);
    deserializer.set_max_depth(24);
    let packet = Packet::deserialize(&mut deserializer).map_err(|e| invalid(e.to_string()))?;
    if deserializer.get_ref().position() as usize != bytes.len() - 5 {
        return Err(invalid("trailing network bytes"));
    }
    match &packet {
        Packet::Hello { signature } => {
            if signature.len() != 64 {
                return Err(invalid("invalid scene signature"));
            }
        }
        Packet::Inputs { frames, .. } => {
            if frames.is_empty() || frames.len() > 3 {
                return Err(invalid("input packet requires 1..=3 commands"));
            }
            for input in frames {
                input.action.validate().map_err(invalid)?;
            }
        }
        Packet::Authority(frame) => {
            if frame.actors.len() > 8 || frame.bodies.len() > 16 || frame.signature.len() != 64 {
                return Err(invalid("authority replication budget exceeded"));
            }
        }
    }
    Ok(packet)
}
pub fn network_scene() -> Scene {
    let mut scene = Scene::flat();
    scene.spawn = [-12., 0.02, -12.];
    for i in 0..4 {
        scene
            .actors
            .push(ActorSpec::new(20 + i, [-4.5 + i as f32 * 3., 0.02, 0.]));
        let mut e = super::EntitySpec::cuboid(2 + i, [7. + i as f32 * 1.1, 1., 7.], [0.5; 3]);
        e.motion = Motion::Dynamic;
        scene.entities.push(e);
    }
    scene
}
impl Simulation {
    pub fn network_signature(&self) -> Result<String> {
        let specs: Vec<_> = self.state.entities.values().map(|e| &e.spec).collect();
        let bytes = rmp_serde::to_vec(&(&self.state.config, specs, self.actor_ids()))
            .map_err(|e| invalid(e.to_string()))?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }
    pub fn authority_frame(&self, actor: u32, acknowledged_input: u64) -> Result<AuthorityFrame> {
        self.actor(actor)?;
        let ids = self.actor_ids();
        let bodies: Vec<_> = self
            .state
            .entities
            .values()
            .filter(|e| e.spec.motion != Motion::Static)
            .map(|e| self.body(e.spec.id).expect("body"))
            .collect();
        if ids.len() > 8 || bodies.len() > 16 {
            return Err(invalid(
                "reference replication supports <=8 actors and <=16 moving bodies",
            ));
        }
        let actors = ids
            .into_iter()
            .map(|id| {
                let c = self.context(id).expect("actor");
                AuthorityActor {
                    id,
                    state: self.actor(id).expect("actor"),
                    jump_held: c.player.jump_held,
                    buffer: c.player.buffer,
                    coyote: c.player.coyote,
                }
            })
            .collect();
        Ok(AuthorityFrame {
            signature: self.network_signature()?,
            tick: self.tick(),
            actor,
            acknowledged_input,
            actors,
            bodies,
        })
    }
    fn validate_authority(&self, frame: &AuthorityFrame) -> Result<()> {
        if frame.signature != self.network_signature()?
            || frame.tick > u64::MAX - MAX_PENDING as u64
        {
            return Err(invalid("authority scene signature/tick mismatch"));
        }
        let actor_ids: BTreeSet<_> = frame.actors.iter().map(|a| a.id).collect();
        let body_ids: BTreeSet<_> = frame.bodies.iter().map(|b| b.id).collect();
        let expected_bodies: BTreeSet<_> = self
            .state
            .entities
            .values()
            .filter(|e| e.spec.motion != Motion::Static)
            .map(|e| e.spec.id)
            .collect();
        if actor_ids.len() != frame.actors.len()
            || actor_ids != self.actor_ids().into_iter().collect()
            || body_ids.len() != frame.bodies.len()
            || body_ids != expected_bodies
        {
            return Err(invalid("authority topology mismatch"));
        }
        if self.state.entities.values().any(|e| e.born_at > frame.tick) {
            return Err(invalid("authority predates local topology"));
        }
        for a in &frame.actors {
            let p = &a.state;
            for value in [
                p.feet,
                p.velocity,
                p.desired_velocity,
                p.support_velocity,
                p.ground_normal,
            ] {
                super::scene::bounded_vec(value, 100_000., "authority actor vector")?;
            }
            Action {
                yaw: p.yaw,
                ..Default::default()
            }
            .validate()
            .map_err(invalid)?;
            if !p.height.is_finite()
                || p.height < self.config().crouching_height - 0.001
                || p.height > self.config().standing_height + 0.001
                || a.buffer > self.config().jump_buffer_ticks.max(1)
                || a.coyote > self.config().coyote_ticks.max(1)
                || (p.grounded && p.support.is_none())
                || (Vec3::from_array(p.ground_normal).length_squared() - 1.).abs() > 0.05
                || p.crouched != (p.height < self.config().standing_height)
                || p.support.is_some_and(|id| {
                    self.context(id).is_none() && !self.state.entities.contains_key(&id)
                })
            {
                return Err(invalid("invalid authority motor state"));
            }
        }
        for b in &frame.bodies {
            if self.state.entities[&b.id].spec.motion != b.motion {
                return Err(invalid("authority body type mismatch"));
            }
            for value in [b.position, b.linear_velocity, b.angular_velocity] {
                super::scene::bounded_vec(value, 100_000., "authority body vector")?;
            }
            let q = glam::Quat::from_array(b.rotation);
            if !q.is_finite() || (q.length_squared() - 1.).abs() > 0.001 {
                return Err(invalid("invalid authority orientation"));
            }
        }
        Ok(())
    }
    fn apply_authority(&mut self, frame: &AuthorityFrame) {
        for a in &frame.actors {
            self.with_actor(a.id, |sim| {
                let p = &mut sim.state.controller.player;
                let s = &a.state;
                p.feet = Vec3::from_array(s.feet);
                p.actual_velocity = Vec3::from_array(s.velocity);
                p.grounded = s.grounded;
                p.normal = Vec3::from_array(s.ground_normal);
                p.support = s.support;
                p.support_velocity = Vec3::from_array(s.support_velocity);
                p.velocity = Vec3::from_array(s.desired_velocity)
                    - if p.grounded {
                        p.support_velocity
                    } else {
                        Vec3::ZERO
                    };
                p.height = s.height;
                p.yaw = s.yaw;
                p.jump_held = a.jump_held;
                p.buffer = a.buffer;
                p.coyote = a.coyote;
                p.dash_remaining = 0;
                p.dash_cooldown = 0;
                p.slide_ticks = 0;
                p.wall_running = false;
                p.wall_normal = None;
                p.held_entity = None;
                let center = vector(p.feet + Vec3::Y * p.height * 0.5);
                sim.state.colliders[sim.state.controller.collider].set_shape(
                    super::simulation::capsule(sim.state.config.radius, p.height),
                );
                let body = &mut sim.state.bodies[sim.state.controller.body];
                body.set_position(rp::Pose::from_translation(center), true);
                body.set_next_kinematic_translation(center);
                sim.state.controller.sensors.clear();
                sim.state.controller.pending_carry = Vec3::ZERO;
                sim.state.controller.pending_support = None;
            });
        }
        for b in &frame.bodies {
            let body = &mut self.state.bodies[self.state.entities[&b.id].body];
            body.set_position(
                rp::Pose::from_parts(
                    rp::Vector::from_array(b.position),
                    rp::Rotation::from_array(b.rotation).normalize(),
                ),
                true,
            );
            body.set_linvel(rp::Vector::from_array(b.linear_velocity), true);
            body.set_angvel(rp::Vector::from_array(b.angular_velocity), true);
            if b.sleeping {
                body.sleep();
            }
        }
        // Teleport through Rapier's mutation API. Preserve its coherent contact/island
        // graphs; resetting just one graph leaves stale persistent island handles.
        self.state.tick = frame.tick;
        self.debug_sweeps.clear();
        self.state.events.clear();
        self.state.contacts.clear();
        self.pipeline = rp::PhysicsPipeline::new();
        self.refresh_all_queries();
    }
}
#[derive(Debug, Serialize)]
pub struct ReconcileReport {
    pub accepted: bool,
    pub replayed: usize,
    pub correction_distance: f32,
}
pub struct PredictionClient {
    simulation: Simulation,
    actor: u32,
    sequence: u64,
    ack: u64,
    last_authority: Option<u64>,
    pending: VecDeque<InputCommand>,
}
impl PredictionClient {
    pub fn new(scene: Scene, actor: u32) -> Result<Self> {
        let simulation = Simulation::new(scene)?;
        simulation.actor(actor)?;
        Ok(Self {
            simulation,
            actor,
            sequence: 0,
            ack: 0,
            last_authority: None,
            pending: VecDeque::new(),
        })
    }
    pub fn predict(&mut self, action: Action) -> Result<InputCommand> {
        action.validate().map_err(invalid)?;
        if self.pending.len() >= MAX_PENDING {
            return Err(invalid(
                "prediction history full; resynchronization required",
            ));
        }
        let sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| invalid("input sequence overflow"))?;
        self.simulation.step_actors(&[ActorAction {
            id: self.actor,
            action,
        }])?;
        let command = InputCommand { sequence, action };
        self.sequence = sequence;
        self.pending.push_back(command);
        Ok(command)
    }
    pub fn reconcile(&mut self, frame: &AuthorityFrame) -> Result<ReconcileReport> {
        if self.last_authority.is_some_and(|tick| frame.tick <= tick)
            || frame.acknowledged_input < self.ack
        {
            return Ok(ReconcileReport {
                accepted: false,
                replayed: 0,
                correction_distance: 0.,
            });
        }
        if frame.actor != self.actor || frame.acknowledged_input > self.sequence {
            return Err(invalid("authority input acknowledgement mismatch"));
        }
        self.simulation.validate_authority(frame)?;
        let before = Vec3::from_array(self.simulation.actor(self.actor)?.feet);
        while self
            .pending
            .front()
            .is_some_and(|i| i.sequence <= frame.acknowledged_input)
        {
            self.pending.pop_front();
        }
        self.simulation.apply_authority(frame);
        for input in &self.pending {
            self.simulation.step_actors(&[ActorAction {
                id: self.actor,
                action: input.action,
            }])?;
        }
        self.ack = frame.acknowledged_input;
        self.last_authority = Some(frame.tick);
        let after = Vec3::from_array(self.simulation.actor(self.actor)?.feet);
        Ok(ReconcileReport {
            accepted: true,
            replayed: self.pending.len(),
            correction_distance: (after - before).length(),
        })
    }
    pub fn actor(&self) -> u32 {
        self.actor
    }
    pub fn simulation(&self) -> &Simulation {
        &self.simulation
    }
    pub fn recent_inputs(&self) -> Vec<InputCommand> {
        self.pending
            .iter()
            .rev()
            .take(3)
            .copied()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect()
    }
}
fn transport(error: std::io::Error) -> super::EngineError {
    super::EngineError {
        code: "transport_error".into(),
        message: error.to_string(),
    }
}
struct Peer {
    actor: u32,
    ack: u64,
    latest: Action,
    queued: BTreeMap<u64, Action>,
    last_tick: u64,
}
pub struct UdpServer {
    socket: UdpSocket,
    simulation: Simulation,
    peers: BTreeMap<SocketAddr, Peer>,
    last_error: Option<super::EngineError>,
}
impl UdpServer {
    pub fn bind(address: SocketAddr) -> Result<Self> {
        let socket = UdpSocket::bind(address).map_err(transport)?;
        socket.set_nonblocking(true).map_err(transport)?;
        Ok(Self {
            socket,
            simulation: Simulation::new(network_scene())?,
            peers: BTreeMap::new(),
            last_error: None,
        })
    }
    pub fn last_error(&self) -> Option<&super::EngineError> {
        self.last_error.as_ref()
    }
    pub fn peers(&self) -> usize {
        self.peers.len()
    }
    pub fn local_addr(&self) -> Result<SocketAddr> {
        self.socket.local_addr().map_err(transport)
    }
    pub fn simulation(&self) -> &Simulation {
        &self.simulation
    }
    pub fn tick(&mut self) -> Result<()> {
        let mut bytes = [0u8; MAX_DATAGRAM + 1];
        for _ in 0..64 {
            let (n, from) = match self.socket.recv_from(&mut bytes) {
                Ok(v) => v,
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                // An ICMP port-unreachable from a departed UDP peer is reported as
                // WSAECONNRESET on Windows, even on an unconnected server socket.
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::ConnectionReset | ErrorKind::ConnectionRefused
                    ) =>
                {
                    continue
                }
                Err(e) if e.raw_os_error() == Some(10040) => {
                    self.last_error = Some(invalid("oversized UDP datagram"));
                    continue;
                }
                Err(e) => return Err(transport(e)),
            };
            let packet = match decode(&bytes[..n]) {
                Ok(p) => p,
                Err(e) => {
                    self.last_error = Some(e);
                    continue;
                }
            };
            match packet {
                Packet::Hello { signature } => {
                    if signature != self.simulation.network_signature()? {
                        continue;
                    }
                    if !self.peers.contains_key(&from) {
                        let Some(actor) =
                            (20..24).find(|id| !self.peers.values().any(|p| p.actor == *id))
                        else {
                            continue;
                        };
                        self.peers.insert(
                            from,
                            Peer {
                                actor,
                                ack: 0,
                                latest: Action::default(),
                                queued: BTreeMap::new(),
                                last_tick: self.simulation.tick(),
                            },
                        );
                    }
                    let peer = &self.peers[&from];
                    self.send(
                        from,
                        &Packet::Authority(self.simulation.authority_frame(peer.actor, peer.ack)?),
                    )?;
                }
                Packet::Inputs { actor, frames } => {
                    if let Some(peer) = self.peers.get_mut(&from) {
                        if peer.actor != actor {
                            continue;
                        }
                        for input in frames {
                            if input.sequence > peer.ack
                                && input.sequence <= peer.ack.saturating_add(MAX_PENDING as u64)
                                && peer.queued.len() < 64
                            {
                                peer.queued.entry(input.sequence).or_insert(input.action);
                            }
                        }
                        peer.last_tick = self.simulation.tick();
                    }
                }
                _ => {}
            }
        }
        self.peers
            .retain(|_, peer| self.simulation.tick().saturating_sub(peer.last_tick) <= 600);
        let mut actions = Vec::new();
        for peer in self.peers.values_mut() {
            if let Some((sequence, action)) = peer.queued.pop_first() {
                peer.ack = sequence;
                peer.latest = action;
            }
            if self.simulation.tick().saturating_sub(peer.last_tick) > 120 {
                peer.latest = Action {
                    yaw: peer.latest.yaw,
                    ..Default::default()
                };
            }
            actions.push(ActorAction {
                id: peer.actor,
                action: peer.latest,
            });
        }
        self.simulation.step_actors(&actions)?;
        if self.simulation.tick().is_multiple_of(6) {
            for (&address, peer) in &self.peers {
                self.send(
                    address,
                    &Packet::Authority(self.simulation.authority_frame(peer.actor, peer.ack)?),
                )?;
            }
        }
        Ok(())
    }
    fn send(&self, address: SocketAddr, packet: &Packet) -> Result<()> {
        let bytes = encode(packet)?;
        match self.socket.send_to(&bytes, address) {
            Ok(_) => Ok(()),
            Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(()),
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::ConnectionReset | ErrorKind::ConnectionRefused
                ) =>
            {
                Ok(())
            }
            Err(e) => Err(transport(e)),
        }
    }
}
pub struct UdpClient {
    socket: UdpSocket,
    predictor: Option<PredictionClient>,
    authority_packets: u64,
    last_error: Option<super::EngineError>,
    hello: Vec<u8>,
    polls: u32,
}
impl UdpClient {
    pub fn set_diagnostics(&mut self, enabled: bool) {
        if let Some(predictor) = &mut self.predictor {
            predictor.simulation.set_diagnostics(enabled);
        }
    }
    pub fn connect(server: SocketAddr) -> Result<Self> {
        let socket = UdpSocket::bind(if server.is_ipv4() {
            "0.0.0.0:0"
        } else {
            "[::]:0"
        })
        .map_err(transport)?;
        socket.connect(server).map_err(transport)?;
        socket.set_nonblocking(true).map_err(transport)?;
        let signature = Simulation::new(network_scene())?.network_signature()?;
        let hello = encode(&Packet::Hello { signature })?;
        socket.send(&hello).map_err(transport)?;
        Ok(Self {
            socket,
            predictor: None,
            authority_packets: 0,
            last_error: None,
            hello,
            polls: 0,
        })
    }
    pub fn last_error(&self) -> Option<&super::EngineError> {
        self.last_error.as_ref()
    }
    pub fn connected(&self) -> bool {
        self.predictor.is_some()
    }
    pub fn predictor(&self) -> Result<&PredictionClient> {
        self.predictor
            .as_ref()
            .ok_or_else(|| missing("not connected"))
    }
    pub fn authority_packets(&self) -> u64 {
        self.authority_packets
    }
    pub fn poll(&mut self) -> Result<()> {
        self.polls = self.polls.wrapping_add(1);
        if self.predictor.is_none() && self.polls.is_multiple_of(30) {
            match self.socket.send(&self.hello) {
                Ok(_) => {}
                Err(e) if e.kind() == ErrorKind::WouldBlock => {}
                Err(e) => return Err(transport(e)),
            }
        }
        let mut bytes = [0u8; MAX_DATAGRAM + 1];
        for _ in 0..64 {
            let n = match self.socket.recv(&mut bytes) {
                Ok(n) => n,
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) if e.raw_os_error() == Some(10040) => {
                    self.last_error = Some(invalid("oversized UDP datagram"));
                    continue;
                }
                Err(e) => return Err(transport(e)),
            };
            let packet = match decode(&bytes[..n]) {
                Ok(p) => p,
                Err(e) => {
                    self.last_error = Some(e);
                    continue;
                }
            };
            if let Packet::Authority(frame) = packet {
                if self.predictor.is_none() {
                    self.predictor = Some(PredictionClient::new(network_scene(), frame.actor)?);
                }
                match self
                    .predictor
                    .as_mut()
                    .expect("predictor")
                    .reconcile(&frame)
                {
                    Ok(_) => self.authority_packets += 1,
                    Err(e) => self.last_error = Some(e),
                }
            }
        }
        Ok(())
    }
    pub fn step(&mut self, action: Action) -> Result<()> {
        let predictor = self
            .predictor
            .as_mut()
            .ok_or_else(|| missing("not connected"))?;
        predictor.predict(action)?;
        let bytes = encode(&Packet::Inputs {
            actor: predictor.actor(),
            frames: predictor.recent_inputs(),
        })?;
        match self.socket.send(&bytes) {
            Ok(_) => Ok(()),
            Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(()),
            Err(e) => Err(transport(e)),
        }
    }
}
