//! Optional Vulkan-only debug renderer. Physics has no GPU or window dependency.

pub fn instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: if cfg!(target_os = "ios") {
            wgpu::Backends::METAL
        } else {
            wgpu::Backends::VULKAN
        },
        ..Default::default()
    })
}
pub struct Gpu {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}
impl Gpu {
    pub async fn new(
        instance: &wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Self, String> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: surface,
                force_fallback_adapter: false,
            })
            .await
            .ok_or("No Vulkan adapter. Install/update your GPU's Vulkan driver.")?;
        let expected = if cfg!(target_os = "ios") {
            wgpu::Backend::Metal
        } else {
            wgpu::Backend::Vulkan
        };
        if adapter.get_info().backend != expected {
            return Err("requested native backend unavailable".into());
        }
        eprintln!("{:?}: {}", expected, adapter.get_info().name);
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("FPS Vulkan device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| e.to_string())?;
        Ok(Self {
            adapter,
            device,
            queue,
        })
    }
}

mod renderer;
pub use renderer::{Renderer, View};
