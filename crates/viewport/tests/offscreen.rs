//! Render offscreen on a real device and check the result is a terrain under
//! a sky, with no wgpu validation errors. Skips without a GPU.

use viewport::{Lighting, REQUIRED_FEATURES, TerrainInfo, Viewport};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster_block(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
    if !adapter.features().contains(REQUIRED_FEATURES) {
        eprintln!("skipping: adapter lacks {REQUIRED_FEATURES:?}");
        return None;
    }
    pollster_block(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: REQUIRED_FEATURES,
        ..Default::default()
    }))
    .ok()
}

fn pollster_block<F: std::future::Future>(f: F) -> F::Output {
    // Tiny executor: wgpu's native futures resolve on first poll.
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    let mut f = std::pin::pin!(f);
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
    }
}

/// A cone-shaped mountain with ridges, `res` × `res`, heights in metres.
fn mountain(res: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity((res * res) as usize);
    for y in 0..res {
        for x in 0..res {
            let (u, v) = (x as f32 / res as f32 - 0.5, y as f32 / res as f32 - 0.5);
            let r = (u * u + v * v).sqrt();
            let ridges = (u.atan2(v) * 9.0).sin() * 0.08 * r;
            out.push(((0.5 - r + ridges).max(0.0) * 3000.0).min(2000.0));
        }
    }
    out
}

fn render(res: u32, size: (u32, u32)) -> Option<Vec<u8>> {
    let (device, queue) = device()?;
    let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut viewport = Viewport::new(&device, &queue, FORMAT);
    viewport.set_heightfield(
        &mountain(res),
        TerrainInfo {
            res,
            size_m: 8192.0,
            height_range_m: [0.0, 2000.0],
        },
    );
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (size.0 * size.1 * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let camera = viewport.default_camera();
    let stats = viewport.render(
        &mut encoder,
        &target.create_view(&Default::default()),
        size,
        &camera,
        &Lighting::default(),
    );
    assert!(stats.shadow_pass, "first frame computes the shadow map");
    assert!(stats.levels >= 1 && stats.triangles > 100_000, "{stats:?}");
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.0 * 4),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })
        .expect("poll");
    if let Some(e) = pollster_block(errors.pop()) {
        panic!("wgpu validation error: {e}");
    }
    let pixels = readback.slice(..).get_mapped_range().expect("mapped").to_vec();
    Some(pixels)
}

#[test]
fn renders_terrain_under_sky() {
    let size = (256, 256);
    let Some(px) = render(1024, size) else { return };
    let at = |x: u32, y: u32| {
        let i = ((y * size.0 + x) * 4) as usize;
        [px[i], px[i + 1], px[i + 2]]
    };
    let top = at(128, 2);
    let middle = at(128, 150);
    // Sky at the top is bluish, the terrain in the middle is not sky-coloured.
    assert!(top[2] > top[0], "sky should be blue-ish, got {top:?}");
    assert_ne!(top, middle, "terrain should differ from the sky");
    // Not a flat image.
    let distinct: std::collections::HashSet<_> = (0..256).map(|y| at(128, y)).collect();
    assert!(distinct.len() > 40, "only {} distinct colours down the middle", distinct.len());
}

#[test]
fn renders_large_heightfield() {
    let Some(px) = render(4096, (128, 128)) else { return };
    assert_eq!(px.len(), 128 * 128 * 4);
}
