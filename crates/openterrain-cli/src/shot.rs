//! `openterrain shot`: evaluate a project and save a 3D view of it as PNG.
//!
//! One wgpu device does both jobs. With `--gpu` the graph's GPU nodes run on
//! it, and a heightfield that ends on the GPU goes to the viewport without a
//! CPU round trip.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use terrain_core::gpu::GpuDevice as _;
use terrain_core::{EvalOptions, Gpu, GridSpec, Project, Value, evaluate_node};
use terrain_wgpu::WgpuDevice;
use viewport::{Lighting, TerrainInfo, Viewport};

pub struct ShotOptions {
    pub res: u32,
    pub size: (u32, u32),
    pub node: Option<String>,
    pub port: Option<String>,
    pub gpu: bool,
    pub lighting: Lighting,
    pub yaw: Option<f32>,
    pub pitch: Option<f32>,
    pub zoom: f32,
}

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

pub fn shot(path: &str, out: &str, o: &ShotOptions, project: &Project) -> Result<(), String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|e| format!("no GPU: {e}"))?;
    let mut desc = WgpuDevice::device_descriptor(&adapter);
    desc.required_features |= viewport::REQUIRED_FEATURES;
    let (device, queue) =
        pollster::block_on(adapter.request_device(&desc)).map_err(|e| format!("opening the GPU: {e}"))?;
    let compute = Arc::new(WgpuDevice::from_device(
        device.clone(),
        queue.clone(),
        adapter.get_info().name,
    ));
    let gpu = Gpu::new(compute.clone());

    let registry = terrain_nodes::registry();
    let first = project.exports.first();
    let node = o
        .node
        .clone()
        .or_else(|| first.map(|e| e.node.clone()))
        .ok_or("project has no exports; pass --node")?;
    let port = o
        .port
        .clone()
        .or_else(|| first.filter(|e| e.node == node).map(|e| e.port.clone()));
    let spec = GridSpec::full_world(&project.world, o.res).map_err(|e| e.to_string())?;
    let started = Instant::now();
    let options = EvalOptions {
        gpu: o.gpu.then_some(&gpu),
        base_dir: Path::new(path).parent(),
        ..Default::default()
    };
    let eval = |node: &str| {
        evaluate_node(&project.graph, &registry, &project.world, spec, node, &options).map_err(|e| e.to_string())
    };
    let mut outputs = eval(&node)?;
    // An explicit --port wins; otherwise the node's `height` output, if any.
    let mut port = o.port.clone().or_else(|| outputs.contains_key("height").then(|| "height".into())).or(port);
    let picked = match &port {
        Some(k) => outputs.get(k).ok_or_else(|| format!("{node} has no output {k:?}"))?,
        None => outputs.values().next().ok_or("node produced no outputs")?,
    };
    // A colour map is draped over the heightfield it is built on.
    let colour = picked.color().cloned();
    if colour.is_some() {
        let (base, base_port) = project
            .graph
            .base_heightfield(&registry, &node)
            .ok_or_else(|| format!("{node} is not built on a heightfield"))?;
        outputs = eval(&base)?;
        port = Some(base_port);
    }
    let value = match &port {
        Some(k) => outputs.get(k).ok_or_else(|| format!("no output {k:?}"))?,
        None => outputs.values().next().ok_or("node produced no outputs")?,
    };
    eprintln!("evaluated {node} at {}² in {:.2?}", o.res, started.elapsed());
    {
        let g = value.grid();
        let (lo, hi) = g.min_max();
        let nan = g.data.iter().filter(|v| !v.is_finite()).count();
        eprintln!("heights {lo:.1}..{hi:.1} m{}", if nan > 0 { format!(", {nan} not finite") } else { String::new() });
    }

    let info = TerrainInfo {
        res: o.res,
        size_m: project.world.size_m[0] as f32,
        height_range_m: project.world.height_range_m,
    };
    let mut view = Viewport::new(&device, &queue, FORMAT);
    match value {
        Value::Gpu(_, grid) => {
            compute.flush().map_err(|e| e.to_string())?;
            let buffer = compute
                .raw_buffer(grid.buffer.id())
                .ok_or("GPU result buffer missing")?;
            view.set_heightfield_from_buffer(&buffer, info);
            eprintln!("heights passed to the viewport on the GPU (no read-back)");
        }
        other => view.set_heightfield(&other.grid().data, info),
    }

    // Colour from the node's erosion masks, when it has them.
    let masks: Vec<Option<&Value>> = ["flow", "deposition", "strata", "rock"]
        .iter()
        .map(|k| outputs.get(*k))
        .collect();
    if masks.iter().any(Option::is_some) {
        let all_gpu = masks.iter().flatten().all(|v| matches!(v, Value::Gpu(..)));
        if all_gpu {
            let buffers: Vec<Option<wgpu::Buffer>> = masks
                .iter()
                .map(|m| match m {
                    Some(Value::Gpu(_, g)) => compute.raw_buffer(g.buffer.id()),
                    _ => None,
                })
                .collect();
            view.set_masks_from_buffers(
                viewport::MaskBuffers {
                    flow: buffers[0].as_ref(),
                    deposition: buffers[1].as_ref(),
                    strata: buffers[2].as_ref(),
                    rock: buffers[3].as_ref(),
                },
                o.res,
            );
        } else {
            let grids: Vec<Option<std::sync::Arc<terrain_core::Grid>>> =
                masks.iter().map(|m| m.map(|v| v.grid().clone())).collect();
            let data = |i: usize| grids[i].as_ref().map(|g| g.data.as_slice());
            view.set_masks(
                viewport::Masks {
                    flow: data(0),
                    deposition: data(1),
                    strata: data(2),
                    rock: data(3),
                },
                o.res,
            );
        }
        eprintln!("coloured from the node's erosion masks");
    }

    if let Some(c) = &colour {
        view.set_albedo(Some((&c.data, c.spec.width)));
        eprintln!("coloured from {node}'s colour map");
    }

    let mut camera = view.default_camera();
    if let Some(y) = o.yaw {
        camera.yaw = y.to_radians();
    }
    if let Some(p) = o.pitch {
        camera.pitch = p.to_radians();
    }
    camera.zoom(o.zoom);

    let (w, h) = o.size;
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shot"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shot readback"),
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let started = Instant::now();
    let mut encoder = device.create_command_encoder(&Default::default());
    let stats = view.render(&mut encoder, &target.create_view(&Default::default()), (w, h), &camera, &o.lighting);
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    queue.submit([encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })
        .map_err(|e| e.to_string())?;
    eprintln!(
        "rendered {w}×{h}: {} levels, {:.2} M triangles, first frame incl. shadow map {:.2?}",
        stats.levels,
        stats.triangles as f64 / 1e6,
        started.elapsed()
    );

    let mapped = readback.slice(..).get_mapped_range().map_err(|e| e.to_string())?;
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        let start = (y * row) as usize;
        pixels.extend_from_slice(&mapped[start..start + (w * 4) as usize]);
    }
    if let Some(dir) = Path::new(out).parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let file = std::fs::File::create(out).map_err(|e| format!("{out}: {e}"))?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .write_header()
        .and_then(|mut wr| wr.write_image_data(&pixels))
        .map_err(|e| e.to_string())?;
    eprintln!("wrote {out}");
    Ok(())
}
