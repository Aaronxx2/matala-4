//! Vulkan renderer for the exact shapes and transforms used by Simulation.
use crate::graphics::Gpu;
use crate::{
    engine::{Motion, ShapeSpec, Simulation, VisualSpec},
    Vec3,
};
use rapier3d::prelude as rp;
use std::{collections::BTreeMap, ops::Range};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    deform: [f32; 4],
    model: [[f32; 4]; 4],
    color: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Camera {
    vp: [[f32; 4]; 4],
    eye: [f32; 4],
    hud: [f32; 4],
    hud2: [f32; 4],
    hud3: [f32; 4],
}
pub struct View {
    pub debug: bool,
    pub actor: u32,
    pub vehicle: Option<u32>,
    pub fov_degrees: f32,
    pub eye: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub size: (u32, u32),
}
struct WheelVisualRef {
    vehicle_id: u32,
    wheel_index: usize,
}
struct Batch {
    vertices: Range<u32>,
    instances: Range<u32>,
    dynamic_start: usize,
}
struct VisualEntity {
    id: u32,
    scale: Vec3,
}
struct Group {
    shape: ShapeSpec,
    entities: Vec<VisualEntity>,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LineVertex {
    position: [f32; 3],
    color: [f32; 3],
}
pub struct Renderer {
    line_pipeline: wgpu::RenderPipeline,
    world_line_pipeline: wgpu::RenderPipeline,
    line_buffer: wgpu::Buffer,
    world_line_buffer: wgpu::Buffer,
    key: [u8; 32],
    format: wgpu::TextureFormat,
    pipeline: wgpu::RenderPipeline,
    zone_pipeline: wgpu::RenderPipeline,
    hud_pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    camera: wgpu::Buffer,
    vertices: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    depth: wgpu::TextureView,
    batches: Vec<Batch>,
    zone_batches: Vec<Batch>,
    instances: Vec<Instance>,
    entities: Vec<VisualEntity>,
    wheel_refs: Vec<WheelVisualRef>,
    wheel_instance_start: usize,
    skidmarks: Vec<LineVertex>,
    prev_skid: BTreeMap<(u32, usize), Vec3>,
    last_tick: u64,
}
impl Renderer {
    pub fn new(gpu: &Gpu, sim: &Simulation, format: wgpu::TextureFormat, size: (u32, u32)) -> Self {
        let d = &gpu.device;
        let mut groups: BTreeMap<[u8; 32], Group> = BTreeMap::new();
        let visuals = sim.visuals();
        let motion_by_id: BTreeMap<_, _> = visuals.iter().map(|v| (v.id, v.motion)).collect();
        for e in &visuals {
            let (shape, scale) = canonical(e);
            let key = *blake3::hash(&serde_json::to_vec(&shape).expect("validated finite shape"))
                .as_bytes();
            groups
                .entry(key)
                .or_insert_with(|| Group {
                    shape,
                    entities: Vec::new(),
                })
                .entities
                .push(VisualEntity { id: e.id, scale });
        }
        let mut vertices = Vec::new();
        let mut instances = Vec::new();
        let mut entities = Vec::new();
        let mut batches = Vec::new();
        for group in groups.values_mut() {
            let start = vertices.len() as u32;
            vertices.extend(mesh_vertices(&group.shape));
            let end = vertices.len() as u32;
            group
                .entities
                .sort_by_key(|e| (motion_by_id[&e.id] != Motion::Static, e.id));
            let first = instances.len();
            let dynamic_start = first
                + group
                    .entities
                    .iter()
                    .take_while(|e| motion_by_id[&e.id] == Motion::Static)
                    .count();
            for e in group.entities.drain(..) {
                instances.push(instance_data(sim, e.id, e.scale));
                entities.push(e);
            }
            batches.push(Batch {
                vertices: start..end,
                instances: first as u32..instances.len() as u32,
                dynamic_start,
            });
        }
        // Translucent zone batches (fluid pools, gravity fields, wind, bounce pads, ladders).
        let mut zone_groups: BTreeMap<[u8; 32], Group> = BTreeMap::new();
        for e in &sim.zone_visuals() {
            let (shape, scale) = canonical(e);
            let key = *blake3::hash(&serde_json::to_vec(&shape).expect("validated finite shape"))
                .as_bytes();
            zone_groups
                .entry(key)
                .or_insert_with(|| Group {
                    shape,
                    entities: Vec::new(),
                })
                .entities
                .push(VisualEntity { id: e.id, scale });
        }
        let mut zone_batches = Vec::new();
        for group in zone_groups.values_mut() {
            let start = vertices.len() as u32;
            vertices.extend(mesh_vertices(&group.shape));
            let end = vertices.len() as u32;
            let first = instances.len();
            for e in group.entities.drain(..) {
                instances.push(instance_data(sim, e.id, e.scale));
                entities.push(e);
            }
            zone_batches.push(Batch {
                vertices: start..end,
                instances: first as u32..instances.len() as u32,
                dynamic_start: instances.len(),
            });
        }
        // Dedicated dynamic batches for vehicle 3D wheels (tire, alloy rim, rotating spoke).
        let wheel_instance_start = instances.len();
        let mut wheel_refs = Vec::new();
        for vid in sim.vehicle_ids() {
            if let Ok(spec) = sim.vehicle_spec(vid) {
                for wheel_index in 0..spec.wheels.len() {
                    wheel_refs.push(WheelVisualRef {
                        vehicle_id: vid,
                        wheel_index,
                    });
                }
            }
        }
        if !wheel_refs.is_empty() {
            let n = wheel_refs.len();
            let unit_cyl = ShapeSpec::Cylinder {
                half_height: 0.5,
                radius: 1.0,
            };
            let tire_v_start = vertices.len() as u32;
            vertices.extend(mesh_vertices(&unit_cyl));
            let tire_v_end = vertices.len() as u32;
            let spoke_v_start = vertices.len() as u32;
            vertices.extend(mesh_vertices(&ShapeSpec::Box {
                half: [0.5, 0.5, 0.5],
            }));
            let spoke_v_end = vertices.len() as u32;

            let zero_inst = Instance {
                deform: [0.; 4],
                model: [[0.; 4]; 4],
                color: [0.; 4],
            };
            let tire_i_start = instances.len() as u32;
            instances.resize(instances.len() + n, zero_inst);
            let rim_i_start = instances.len() as u32;
            instances.resize(instances.len() + n, zero_inst);
            let spoke_i_start = instances.len() as u32;
            instances.resize(instances.len() + n, zero_inst);
            let wheel_end = instances.len() as u32;
            // dynamic_start == end so entity update loop skips wheel batches (updated separately).
            batches.push(Batch {
                vertices: tire_v_start..tire_v_end,
                instances: tire_i_start..rim_i_start,
                dynamic_start: rim_i_start as usize,
            });
            batches.push(Batch {
                vertices: tire_v_start..tire_v_end,
                instances: rim_i_start..spoke_i_start,
                dynamic_start: spoke_i_start as usize,
            });
            batches.push(Batch {
                vertices: spoke_v_start..spoke_v_end,
                instances: spoke_i_start..wheel_end,
                dynamic_start: wheel_end as usize,
            });
            fill_wheel_instances(sim, &wheel_refs, &mut instances[wheel_instance_start..]);
        }
        let vertices_buffer = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shared mesh assets"),
            contents: if vertices.is_empty() {
                bytemuck::bytes_of(&Vertex {
                    position: [0.; 3],
                    normal: [0.; 3],
                })
            } else {
                bytemuck::cast_slice(&vertices)
            },
            usage: wgpu::BufferUsages::VERTEX,
        });
        let instance_buffer = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("entity transforms"),
            contents: if instances.is_empty() {
                bytemuck::bytes_of(&Instance {
                    deform: [0.; 4],
                    model: [[0.; 4]; 4],
                    color: [0.; 4],
                })
            } else {
                bytemuck::cast_slice(&instances)
            },
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let camera = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera"),
            size: std::mem::size_of::<Camera>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: instance_buffer.as_entire_binding(),
                },
            ],
        });
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("FPS lab shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../scene.wgsl").into()),
        });
        let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let attributes = wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3];
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &attributes,
        };
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shared meshes, instanced bodies"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs",
                compilation_options: Default::default(),
                buffers: &[vertex_layout],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let zone_pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("translucent physical zones"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs",
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attributes,
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let hud_pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("crosshair and status"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_hud",
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_hud",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let line_shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("physics debug lines"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../debug.wgsl").into()),
        });
        let line_attributes = wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3];
        let line_pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("physics debug overlay"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &line_shader,
                entry_point: "vs",
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: 24,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &line_attributes,
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &line_shader,
                entry_point: "fs",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let world_line_pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("world lines (skidmarks & projectiles)"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &line_shader,
                entry_point: "vs",
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: 24,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &line_attributes,
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &line_shader,
                entry_point: "fs",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let line_buffer = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bounded physics lines"),
            size: 16000 * 24,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let world_line_buffer = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world skidmark and projectile lines"),
            size: 8000 * 24,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            line_pipeline,
            world_line_pipeline,
            line_buffer,
            world_line_buffer,
            key: sim.state.render_key,
            format,
            pipeline,
            zone_pipeline,
            hud_pipeline,
            bind,
            camera,
            vertices: vertices_buffer,
            instance_buffer,
            depth: depth(d, size),
            batches,
            zone_batches,
            instances,
            entities,
            wheel_refs,
            wheel_instance_start,
            skidmarks: Vec::new(),
            prev_skid: BTreeMap::new(),
            last_tick: sim.tick(),
        }
    }
    pub fn resize(&mut self, gpu: &Gpu, size: (u32, u32)) {
        self.depth = depth(&gpu.device, size);
    }
    pub fn render(
        &mut self,
        gpu: &Gpu,
        target: &wgpu::TextureView,
        view: &View,
        sim: &Simulation,
    ) -> wgpu::CommandEncoder {
        if self.key != sim.state.render_key {
            *self = Self::new(gpu, sim, self.format, view.size);
        }
        let tick = sim.tick();
        if tick < self.last_tick {
            self.skidmarks.clear();
            self.prev_skid.clear();
        }
        for batch in &self.batches {
            let end = batch.instances.end as usize;
            if batch.dynamic_start < end {
                for i in batch.dynamic_start..end {
                    let e = &self.entities[i];
                    self.instances[i] = instance_data(sim, e.id, e.scale);
                    if e.id == view.actor {
                        self.instances[i].color[3] = 0.;
                    }
                }
                gpu.queue.write_buffer(
                    &self.instance_buffer,
                    (batch.dynamic_start * std::mem::size_of::<Instance>()) as u64,
                    bytemuck::cast_slice(&self.instances[batch.dynamic_start..end]),
                );
            }
        }
        if !self.wheel_refs.is_empty() {
            fill_wheel_instances(
                sim,
                &self.wheel_refs,
                &mut self.instances[self.wheel_instance_start..],
            );
            gpu.queue.write_buffer(
                &self.instance_buffer,
                (self.wheel_instance_start * std::mem::size_of::<Instance>()) as u64,
                bytemuck::cast_slice(&self.instances[self.wheel_instance_start..]),
            );
        }
        // Record tire skidmarks when physics advances.
        if tick > self.last_tick {
            for v in sim.vehicles() {
                for (wi, w) in v.wheels.iter().enumerate() {
                    let key = (v.id, wi);
                    if w.grounded && w.skid_intensity > 0.28 {
                        let pt = Vec3::from_array(w.contact_point)
                            + Vec3::from_array(w.contact_normal) * 0.025;
                        if let Some(prev) = self.prev_skid.get(&key).copied() {
                            let d2 = prev.distance_squared(pt);
                            if (0.0025..9.0).contains(&d2) {
                                let shade =
                                    (0.04 + 0.06 * (1.0 - w.skid_intensity)).clamp(0.03, 0.14);
                                let col = [shade, shade, shade + 0.01];
                                self.skidmarks.push(LineVertex {
                                    position: prev.to_array(),
                                    color: col,
                                });
                                self.skidmarks.push(LineVertex {
                                    position: pt.to_array(),
                                    color: col,
                                });
                            }
                        }
                        self.prev_skid.insert(key, pt);
                    } else {
                        self.prev_skid.remove(&key);
                    }
                }
            }
            const MAX_SKID_VERTS: usize = 3200;
            if self.skidmarks.len() > MAX_SKID_VERTS {
                let drop = self.skidmarks.len() - MAX_SKID_VERTS;
                self.skidmarks.drain(..drop);
            }
        }
        self.last_tick = tick;

        let mut world_lines = self.skidmarks.clone();
        for proj in sim.projectiles().into_iter().take(256) {
            let p = Vec3::from_array(proj.position);
            let tail = Vec3::from_array(proj.prev_position);
            let tail = if p.distance_squared(tail) < 1e-6 {
                p - Vec3::Y * 0.1
            } else {
                tail
            };
            world_lines.push(LineVertex {
                position: tail.to_array(),
                color: proj.color,
            });
            world_lines.push(LineVertex {
                position: p.to_array(),
                color: proj.color,
            });
            let r = proj.radius.max(0.06);
            for ax in [Vec3::X, Vec3::Y, Vec3::Z] {
                world_lines.push(LineVertex {
                    position: (p - ax * r).to_array(),
                    color: proj.color,
                });
                world_lines.push(LineVertex {
                    position: (p + ax * r).to_array(),
                    color: proj.color,
                });
            }
        }
        world_lines.truncate(8000);
        if !world_lines.is_empty() {
            gpu.queue.write_buffer(
                &self.world_line_buffer,
                0,
                bytemuck::cast_slice(&world_lines),
            );
        }

        let mut lines: Vec<LineVertex> = if view.debug {
            sim.debug_frame(8000)
                .lines
                .into_iter()
                .flat_map(|l| {
                    [
                        LineVertex {
                            position: l.from,
                            color: l.color,
                        },
                        LineVertex {
                            position: l.to,
                            color: l.color,
                        },
                    ]
                })
                .collect()
        } else {
            Vec::new()
        };
        lines.truncate(16000);
        if !lines.is_empty() {
            gpu.queue
                .write_buffer(&self.line_buffer, 0, bytemuck::cast_slice(&lines));
        }
        let forward = Vec3::new(
            view.yaw.sin() * view.pitch.cos(),
            view.pitch.sin(),
            view.yaw.cos() * view.pitch.cos(),
        );
        let fov = if view.fov_degrees.is_finite() && (30.0..=120.0).contains(&view.fov_degrees) {
            view.fov_degrees
        } else {
            75.0
        };
        let projection = glam::Mat4::perspective_lh(
            fov.to_radians(),
            view.size.0 as f32 / view.size.1.max(1) as f32,
            0.04,
            600.,
        );
        let vp = projection * glam::Mat4::look_to_lh(view.eye, forward, Vec3::Y);
        let (hud, hud2, hud3) = if let Some(vid) = view.vehicle {
            if let (Ok(v), Ok(spec)) = (sim.vehicle(vid), sim.vehicle_spec(vid)) {
                let rpm_n = ((v.rpm - spec.idle_rpm) / (spec.redline_rpm - spec.idle_rpm).max(1.0))
                    .clamp(0.0, 1.0);
                let max_skid = v
                    .wheels
                    .iter()
                    .map(|w| w.skid_intensity)
                    .fold(0.0_f32, f32::max);
                (
                    [
                        view.size.0 as f32,
                        view.size.1 as f32,
                        v.speed_mps,
                        if v.grounded_wheels > 0 { 1. } else { 0. },
                    ],
                    [rpm_n, v.gear as f32, v.throttle, v.brake],
                    [
                        if v.handbrake { 1. } else { 0. },
                        if v.abs_active { 1. } else { 0. },
                        max_skid,
                        1.0,
                    ],
                )
            } else {
                let player = sim.actor(view.actor).unwrap_or_else(|_| sim.player());
                (
                    [
                        view.size.0 as f32,
                        view.size.1 as f32,
                        Vec3::from_array(player.velocity).with_y(0.).length(),
                        if player.grounded { 1. } else { 0. },
                    ],
                    [0.0; 4],
                    [0.0; 4],
                )
            }
        } else {
            let player = sim.actor(view.actor).unwrap_or_else(|_| sim.player());
            (
                [
                    view.size.0 as f32,
                    view.size.1 as f32,
                    Vec3::from_array(player.velocity).with_y(0.).length(),
                    if player.grounded { 1. } else { 0. },
                ],
                [0.0; 4],
                [0.0; 4],
            )
        };
        gpu.queue.write_buffer(
            &self.camera,
            0,
            bytemuck::bytes_of(&Camera {
                vp: vp.to_cols_array_2d(),
                eye: view.eye.extend(1.).to_array(),
                hud,
                hud2,
                hud3,
            }),
        );
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("lab frame"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("lab"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.04,
                            g: 0.065,
                            b: 0.105,
                            a: 1.,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.pipeline);
            pass.set_vertex_buffer(0, self.vertices.slice(..));
            for batch in &self.batches {
                pass.draw(batch.vertices.clone(), batch.instances.clone());
            }
            if !self.zone_batches.is_empty() {
                pass.set_pipeline(&self.zone_pipeline);
                pass.set_vertex_buffer(0, self.vertices.slice(..));
                for batch in &self.zone_batches {
                    pass.draw(batch.vertices.clone(), batch.instances.clone());
                }
            }
            if !world_lines.is_empty() {
                pass.set_pipeline(&self.world_line_pipeline);
                pass.set_vertex_buffer(0, self.world_line_buffer.slice(..));
                pass.draw(0..world_lines.len() as u32, 0..1);
            }
            if !lines.is_empty() {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_vertex_buffer(0, self.line_buffer.slice(..));
                pass.draw(0..lines.len() as u32, 0..1);
            }
            pass.set_pipeline(&self.hud_pipeline);
            pass.draw(0..3, 0..1);
        }
        encoder
    }
    pub fn draw_calls(&self) -> usize {
        self.batches.len() + 1
    }
}
fn fill_wheel_instances(sim: &Simulation, refs: &[WheelVisualRef], out: &mut [Instance]) {
    let n = refs.len();
    if out.len() < n * 3 {
        return;
    }
    let align_axle = glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    for (idx, r) in refs.iter().enumerate() {
        let (Ok(v), Ok(spec)) = (sim.vehicle(r.vehicle_id), sim.vehicle_spec(r.vehicle_id)) else {
            continue;
        };
        let (Some(w_state), Some(w_spec)) =
            (v.wheels.get(r.wheel_index), spec.wheels.get(r.wheel_index))
        else {
            continue;
        };
        let chassis_rot = glam::Quat::from_array(v.rotation);
        let hub = Vec3::from_array(w_state.hub_position);
        let wheel_rot = chassis_rot
            * glam::Quat::from_rotation_y(w_state.steer_angle)
            * glam::Quat::from_rotation_x(w_state.spin_angle)
            * align_axle;
        let tire_model = glam::Mat4::from_scale_rotation_translation(
            Vec3::new(w_spec.radius, w_spec.width, w_spec.radius),
            wheel_rot,
            hub,
        );
        let rim_model = glam::Mat4::from_scale_rotation_translation(
            Vec3::new(
                w_spec.radius * 0.62,
                w_spec.width * 1.04,
                w_spec.radius * 0.62,
            ),
            wheel_rot,
            hub,
        );
        let spoke_model = glam::Mat4::from_scale_rotation_translation(
            Vec3::new(
                w_spec.radius * 1.12,
                w_spec.width * 1.08,
                w_spec.radius * 0.16,
            ),
            wheel_rot,
            hub,
        );
        out[idx] = Instance {
            deform: [0., 2.0, 4.0, 0.],
            model: tire_model.to_cols_array_2d(),
            color: [
                spec.wheel_color[0],
                spec.wheel_color[1],
                spec.wheel_color[2],
                1.0,
            ],
        };
        out[n + idx] = Instance {
            deform: [0., 7.0, 2.0, 0.],
            model: rim_model.to_cols_array_2d(),
            color: [0.76, 0.78, 0.82, 1.0],
        };
        out[2 * n + idx] = Instance {
            deform: [0., 1.0, 1.0, 0.],
            model: spoke_model.to_cols_array_2d(),
            color: [0.16, 0.18, 0.22, 1.0],
        };
    }
}
fn instance_data(sim: &Simulation, id: u32, scale: Vec3) -> Instance {
    let body = sim
        .body(id)
        .expect("renderer topology must match simulation; rebuild after edits");
    let color = sim.visual_color(id);
    let (texture, tex_scale, alpha) = sim.visual_material(id);
    let height_deform = sim
        .actor(id)
        .map_or(0.0, |a| (a.height - sim.config().standing_height) * 0.5);
    let deform = [height_deform, texture.shader_id(), tex_scale, 0.];
    let model = glam::Mat4::from_scale_rotation_translation(
        scale,
        glam::Quat::from_array(body.rotation),
        Vec3::from_array(body.position),
    );
    Instance {
        deform,
        model: model.to_cols_array_2d(),
        color: [color[0], color[1], color[2], alpha],
    }
}
fn canonical(e: &VisualSpec) -> (ShapeSpec, Vec3) {
    match e.shape {
        ShapeSpec::Box { half } => (
            ShapeSpec::Box { half: [0.5; 3] },
            Vec3::from_array(half) * 2.,
        ),
        ShapeSpec::Sphere { radius } => (ShapeSpec::Sphere { radius: 1. }, Vec3::splat(radius)),
        _ => (e.shape.clone(), Vec3::ONE),
    }
}
fn mesh_vertices(shape: &ShapeSpec) -> Vec<Vertex> {
    if let ShapeSpec::Compound { parts } = shape {
        return parts
            .iter()
            .flat_map(|vertices| {
                mesh_vertices(&ShapeSpec::Convex {
                    vertices: vertices.clone(),
                })
            })
            .collect();
    }
    let (vertices, triangles) = match shape {
        ShapeSpec::Compound { .. } => unreachable!("compound expanded above"),
        ShapeSpec::Box { half } => rp::Cuboid::new(rp::Vector::from_array(*half)).to_trimesh(),
        ShapeSpec::Sphere { radius } => rp::Ball::new(*radius).to_trimesh(24, 12),
        ShapeSpec::Capsule { radius, height } => {
            rp::Capsule::new_y(height * 0.5 - radius, *radius).to_trimesh(24, 12)
        }
        ShapeSpec::Cylinder {
            half_height,
            radius,
        } => rp::Cylinder::new(*half_height, *radius).to_trimesh(24),
        ShapeSpec::Cone {
            half_height,
            radius,
        } => rp::Cone::new(*half_height, *radius).to_trimesh(24),
        ShapeSpec::Mesh {
            vertices,
            triangles,
        } => (
            vertices
                .iter()
                .map(|&v| rp::Vector::from_array(v))
                .collect(),
            triangles.clone(),
        ),
        ShapeSpec::Convex { vertices } => {
            let shape = rp::SharedShape::convex_hull(
                &vertices
                    .iter()
                    .map(|&v| rp::Vector::from_array(v))
                    .collect::<Vec<_>>(),
            )
            .expect("validated convex hull");
            shape
                .as_convex_polyhedron()
                .expect("convex shape")
                .to_trimesh()
        }
    };
    let mut result = Vec::with_capacity(triangles.len() * 3);
    for t in triangles {
        let points = t.map(|i| vertices[i as usize]);
        let normal = (points[1] - points[0])
            .cross(points[2] - points[0])
            .normalize_or_zero()
            .to_array();
        for p in points {
            result.push(Vertex {
                position: p.to_array(),
                normal,
            });
        }
    }
    result
}
fn depth(d: &wgpu::Device, size: (u32, u32)) -> wgpu::TextureView {
    d.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth"),
        size: wgpu::Extent3d {
            width: size.0.max(1),
            height: size.1.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
    .create_view(&Default::default())
}
