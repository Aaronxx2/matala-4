use fps_physics::{
    demo_scene,
    graphics::{instance, Gpu, Renderer, View},
    Simulation, Vec3,
};
use std::io::Write;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let instance = instance();
    let gpu = pollster::block_on(Gpu::new(&instance, None))?;
    let (width, height) = (1280, 720);
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Vulkan offscreen verification"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let mut sim = Simulation::new(demo_scene())?;
    let debug = std::env::args().any(|arg| arg == "--debug");
    sim.set_diagnostics(debug);
    sim.advance(Default::default(), 120)?;
    let mut renderer = Renderer::new(
        &gpu,
        &sim,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        (width, height),
    );
    let mut encoder = renderer.render(
        &gpu,
        &texture.create_view(&Default::default()),
        &View {
            debug,
            actor: u32::MAX,
            vehicle: None,
            fov_degrees: 75.0,
            size: (width, height),
            eye: Vec3::new(0., 7., -13.),
            yaw: 0.05,
            pitch: -0.28,
        },
        &sim,
    );
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (width * height * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::ImageCopyTexture {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::ImageCopyBuffer {
            buffer: &buffer,
            layout: wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit(Some(encoder.finish()));
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    gpu.device.poll(wgpu::Maintain::Wait);
    rx.recv()??;
    let data = buffer.slice(..).get_mapped_range();
    let pixels = data.as_chunks::<4>().0;
    let different = pixels.iter().filter(|p| p[..] != data[..4]).count();
    if different < 1000 {
        return Err("frame is blank".into());
    }
    let path = std::env::args().nth(1).unwrap_or("vulkan-smoke.ppm".into());
    let mut out = std::fs::File::create(&path)?;
    write!(out, "P6\n{width} {height}\n255\n")?;
    for pixel in pixels {
        out.write_all(&pixel[..3])?;
    }
    println!("Vulkan render/readback OK: {different} non-background pixels; {path}");
    Ok(())
}
