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
    /// The heightfield a colour map is draped over, as `NODE[.PORT]`.
    pub height: Option<String>,
    /// Draw the water of Lakes, Rivers and Sea nodes upstream.
    pub water: bool,
}

/// The heightfield to drape colour map `node` over, and why it was chosen:
/// - `--height`, when given;
/// - otherwise the most downstream exported heightfield the colour map is built
///   from: normally the finished terrain, where the nearest heightfield
///   upstream may be an intermediate (a Combine of two masks, a Lakes node
///   before the Snow node);
/// - otherwise the most downstream exported heightfield of any kind (a colour
///   map built from masks of an earlier stage still belongs on the final terrain);
/// - otherwise, with a warning, the nearest heightfield upstream.
fn drape_height(
    project: &Project,
    registry: &terrain_core::NodeRegistry,
    node: &str,
    explicit: Option<&str>,
) -> Result<(String, String, &'static str), String> {
    use terrain_core::PortType;
    let heightfield_port = |n: &str, port: Option<&str>| -> Option<String> {
        let schema = registry.schema(&project.graph.node(n)?.type_id)?;
        match port {
            Some(k) => schema.output(k).filter(|o| o.ty == PortType::Heightfield).map(|o| o.key.clone()),
            None => schema.outputs.iter().find(|o| o.ty == PortType::Heightfield).map(|o| o.key.clone()),
        }
    };
    if let Some(h) = explicit {
        let (n, p) = crate::split_port(h);
        if project.graph.node(&n).is_none() {
            return Err(format!("--height: no node {n}"));
        }
        let port = heightfield_port(&n, p.as_deref())
            .ok_or_else(|| format!("--height: {h} is not a heightfield output"))?;
        return Ok((n, port, "--height"));
    }
    // Exported heightfields, most downstream first: normally the finished
    // terrain. One the colour map is built from wins; otherwise any.
    let exported: Vec<(String, String)> = project
        .exports
        .iter()
        .filter(|e| heightfield_port(&e.node, Some(&e.port)).is_some())
        .map(|e| (e.node.clone(), e.port.clone()))
        .collect();
    let downstream_most = |set: &[(String, String)]| {
        set.iter()
            .find(|(c, _)| !set.iter().any(|(o, _)| o != c && project.graph.upstream(o).contains(c)))
            .cloned()
    };
    let upstream = project.graph.upstream(node);
    let built_from: Vec<(String, String)> = exported.iter().filter(|(n, _)| upstream.contains(n)).cloned().collect();
    if let Some((n, p)) = downstream_most(&built_from) {
        return Ok((n, p, "the exported terrain it is built from"));
    }
    if let Some((n, p)) = downstream_most(&exported) {
        return Ok((n, p, "the exported terrain"));
    }
    let (n, p) = project
        .graph
        .base_heightfield(registry, node)
        .ok_or_else(|| format!("{node} is not built on a heightfield; pass --height NODE.PORT"))?;
    eprintln!(
        "warning: no heightfield is exported, so the nearest one upstream of {node} is used; \
         export the finished terrain (`openterrain export P NODE`) or pass --height"
    );
    Ok((n, p, "the nearest heightfield upstream"))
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
    // One cache, so the water nodes evaluated below reuse the work upstream.
    let cache = terrain_core::EvalCache::new(1 << 30);
    let options = EvalOptions {
        gpu: o.gpu.then_some(&gpu),
        base_dir: Path::new(path).parent(),
        cache: Some(&cache),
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
    let mut height_node = node.clone();
    if colour.is_some() {
        let (base, base_port, why) = drape_height(project, &registry, &node, o.height.as_deref())?;
        eprintln!("draping {node}'s colours over {base}.{base_port} ({why}; choose another with --height NODE.PORT)");
        outputs = eval(&base)?;
        port = Some(base_port);
        height_node = base;
    } else if o.height.is_some() {
        return Err("--height only applies when the shot shows a colour map".into());
    }
    let value = match &port {
        Some(k) => outputs.get(k).ok_or_else(|| format!("no output {k:?}"))?,
        None => outputs.values().next().ok_or("node produced no outputs")?,
    };
    let on = if o.gpu { "GPU" } else { "CPU" };
    eprintln!("evaluated {node} at {}² on the {on} in {:.2?}", o.res, started.elapsed());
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
    // Water: the highest water level of the Lakes, Rivers and Sea nodes that
    // shaped this terrain, where it stands above the terrain shown.
    let sources = if o.water { project.graph.water_sources(&registry, &height_node) } else { Vec::new() };
    let mut water: Option<(Vec<f32>, Vec<f32>)> = None;
    if !sources.is_empty() {
        let shown = value.grid();
        let mut level = vec![f32::NEG_INFINITY; shown.data.len()];
        for s in &sources {
            let out = eval(s)?;
            let (Some(bed), Some(surface)) = (out.get("height"), out.get("water_surface")) else { continue };
            let (bed, surface) = (bed.grid(), surface.grid());
            for (i, l) in level.iter_mut().enumerate() {
                if surface.data[i] > bed.data[i] + 0.02 {
                    *l = l.max(surface.data[i]);
                }
            }
        }
        let depth: Vec<f32> = level.iter().zip(&shown.data).map(|(l, h)| (l - h).max(0.0)).collect();
        let wet = depth.iter().filter(|&&d| d > 0.02).count();
        if wet > 0 {
            let surface: Vec<f32> = shown.data.iter().zip(&depth).map(|(h, d)| h + d).collect();
            eprintln!(
                "water from {} on {:.1}% of the terrain (--no-water to hide it)",
                sources.join(", "),
                100.0 * wet as f64 / depth.len() as f64
            );
            water = Some((surface, depth));
        }
    }
    match (value, &water) {
        (_, Some((surface, depth))) => {
            view.set_heightfield(surface, info);
            view.set_water(Some((depth, o.res)));
        }
        (Value::Gpu(_, grid), None) => {
            compute.flush().map_err(|e| e.to_string())?;
            let buffer = compute
                .raw_buffer(grid.buffer.id())
                .ok_or("GPU result buffer missing")?;
            view.set_heightfield_from_buffer(&buffer, info);
            eprintln!("heights passed to the viewport on the GPU (no read-back)");
        }
        (other, None) => view.set_heightfield(&other.grid().data, info),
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
    // --zoom is a magnification: 2 = twice as close, 0.5 = twice as far.
    camera.zoom(1.0 / o.zoom.max(0.01));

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
