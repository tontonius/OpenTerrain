//! `openterrain`: build, check and evaluate projects headless.
//!
//! Run `openterrain` with no arguments for the full usage. The commands fall
//! into four groups:
//!
//! - discovery: `nodes` lists the node catalogue, `info` shows a project;
//! - editing: `new`, `add`, `connect`, `disconnect`, `set`, `remove` and
//!   `export` change a project file in place, through the engine's own graph
//!   API, so the result is always a graph the editor can open;
//! - checking: `validate` reports what the loader would otherwise repair or
//!   drop silently, and `stats` measures an output (heights, slopes, change);
//! - images: `render` writes a hillshade or 16-bit heightmap, `shot` a 3D view
//!   from the real-time viewport.

use std::borrow::Cow;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

mod edit;
mod nodes;
mod shot;
mod stats;
mod validate;

use terrain_core::{
    EvalCache, EvalOptions, Grid, GridSpec, NodeRegistry, ParamDef, ParamKind, ParamValue, Project, Value,
    evaluate_node, export,
};

const USAGE: &str = "usage:
  discover
    openterrain nodes    [TYPE] [--search WORDS] [--category NAME] [--json]
    openterrain info     <project>
  edit (in place)
    openterrain new      <project> [--size M] [--height MAX | MIN,MAX] [--seed N] [--force]
    openterrain add      <project> <type> [--from NODE[.PORT]] [--into NODE[.PORT]] [--set PARAM=VALUE ...] [--at X,Y]
    openterrain connect  <project> <FROM[.PORT]> <TO[.PORT]>
    openterrain disconnect <project> <NODE.PORT>
    openterrain set      <project> <NODE.PARAM=VALUE> ...
    openterrain remove   <project> <NODE> ...
    openterrain export   <project> <NODE[.PORT]> [--format png16|exr32] [--off]
  check
    openterrain validate <project> [--json]
    openterrain stats    <project> [--node ID] [--port KEY] [--res N] [--diff NODE[.PORT]] [--cpu] [--set NODE.PARAM=VALUE ...] [--json]
  images
    openterrain render   <project> <out.png> [--res N] [--node ID] [--port KEY] [--png16] [--cpu] [--set NODE.PARAM=VALUE ...]
    openterrain shot     <project> <out.png> [--res N] [--node ID] [--port KEY] [--gpu]
                         [--size WxH] [--sun AZ,EL] [--exaggeration X] [--yaw DEG] [--pitch DEG] [--zoom F]
                         [--snow LINE] [--material clay|natural] [--cavity 0..1] [--no-shadows] [--set NODE.PARAM=VALUE ...]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rest = args.get(1..).unwrap_or(&[]);
    let result = match args.first().map(String::as_str) {
        Some("nodes") => nodes::run(rest),
        Some("info") if args.len() == 2 => info(&args[1]),
        Some("new") if args.len() >= 2 => edit::new(&args[1], &args[2..]),
        Some("add") if args.len() >= 3 => edit::add(&args[1], &args[2], &args[3..]),
        Some("connect") if args.len() == 4 => edit::connect(&args[1], &args[2], &args[3]),
        Some("disconnect") if args.len() == 3 => edit::disconnect(&args[1], &args[2]),
        Some("set") if args.len() >= 3 => edit::set(&args[1], &args[2..]),
        Some("remove") if args.len() >= 3 => edit::remove(&args[1], &args[2..]),
        Some("export") if args.len() >= 3 => edit::export(&args[1], &args[2], &args[3..]),
        Some("validate") if args.len() >= 2 => return validate::run(&args[1], &args[2..]),
        Some("stats") if args.len() >= 2 => stats::run(&args[1], &args[2..]),
        Some("render") if args.len() >= 3 => render(&args[1], &args[2], &args[3..]),
        Some("shot") if args.len() >= 3 => shot_command(&args[1], &args[2], &args[3..]),
        Some("help" | "--help" | "-h") => {
            println!("{USAGE}");
            Ok(())
        }
        _ => Err(USAGE.to_string()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn shot_command(path: &str, out: &str, flags: &[String]) -> Result<(), String> {
    let mut o = shot::ShotOptions {
        res: 2048,
        size: (1600, 1000),
        node: None,
        port: None,
        gpu: false,
        lighting: viewport::Lighting::default(),
        yaw: None,
        pitch: None,
        zoom: 1.0,
    };
    let mut sets: Vec<String> = Vec::new();
    let mut it = flags.iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{flag} needs a value"));
        let num = |v: String| v.parse::<f32>().map_err(|_| format!("{flag}: not a number: {v}"));
        match flag.as_str() {
            "--res" => o.res = value()?.parse().map_err(|_| "--res must be a number".to_string())?,
            "--node" => o.node = Some(value()?),
            "--port" => o.port = Some(value()?),
            "--gpu" => o.gpu = true,
            "--size" => {
                let v = value()?;
                let (w, h) = v.split_once('x').ok_or("--size is WxH")?;
                o.size = (w.parse().map_err(|_| "--size is WxH")?, h.parse().map_err(|_| "--size is WxH")?);
            }
            "--sun" => {
                let v = value()?;
                let (az, el) = v.split_once(',').ok_or("--sun is AZIMUTH,ELEVATION")?;
                o.lighting.sun_azimuth_deg = num(az.to_string())?;
                o.lighting.sun_elevation_deg = num(el.to_string())?;
            }
            "--exaggeration" => o.lighting.vertical_exaggeration = num(value()?)?,
            "--yaw" => o.yaw = Some(num(value()?)?),
            "--pitch" => o.pitch = Some(num(value()?)?),
            "--zoom" => o.zoom = num(value()?)?,
            "--no-shadows" => o.lighting.shadows = false,
            "--snow" => o.lighting.snow_line = num(value()?)?,
            "--cavity" => o.lighting.cavity = num(value()?)?,
            "--material" => {
                o.lighting.material = match value()?.as_str() {
                    "clay" => viewport::Material::Clay,
                    "natural" => viewport::Material::Natural,
                    _ => return Err("--material is clay or natural".into()),
                }
            }
            "--set" => sets.push(value()?),
            _ => return Err(format!("unknown flag {flag}\n{USAGE}")),
        }
    }
    let mut project = load(path)?;
    for set in &sets {
        apply_set(&mut project, set)?;
    }
    shot::shot(path, out, &o, &project)
}

// ---- shared helpers ---------------------------------------------------------

/// The built-in node types plus the project's custom nodes.
pub(crate) fn registry_for<'a>(base: &'a NodeRegistry, project: &Project) -> Cow<'a, NodeRegistry> {
    terrain_core::custom::registry_with(base, &project.custom_nodes)
}

/// Parse `raw` as a value for `def`: numbers, `true`/`false`, option keys and
/// text as written; curves, gradients and polygons as JSON.
pub(crate) fn parse_param_value(def: &ParamDef, raw: &str) -> Result<ParamValue, String> {
    let bad = |what: &str| format!("{}: expected {what}, got {raw:?}", def.key);
    Ok(match &def.kind {
        ParamKind::Float { .. } => ParamValue::Float(raw.trim().parse().map_err(|_| bad("a number"))?),
        ParamKind::Int { .. } => ParamValue::Int(raw.trim().parse().map_err(|_| bad("a whole number"))?),
        ParamKind::Bool => ParamValue::Bool(raw.trim().parse().map_err(|_| bad("true or false"))?),
        ParamKind::Enum { options } => {
            if !options.iter().any(|(k, _)| k == raw) {
                let keys: Vec<&str> = options.iter().map(|(k, _)| k.as_str()).collect();
                return Err(format!("{}: unknown option {raw:?}; options: {}", def.key, keys.join(", ")));
            }
            ParamValue::Text(raw.into())
        }
        ParamKind::File { .. } | ParamKind::Text => ParamValue::Text(raw.into()),
        ParamKind::Curve | ParamKind::Gradient | ParamKind::Polygons => {
            ParamValue::Other(serde_json::from_str(raw).map_err(|e| bad(&format!("JSON ({e})")))?)
        }
    })
}

/// `NODE.PARAM=VALUE`: set one parameter, typed by the node's schema.
/// Returns the node, the parameter, and the value actually stored (clamped).
pub(crate) fn apply_set(project: &mut Project, set: &str) -> Result<(String, String, ParamValue), String> {
    let (target, value) = set
        .split_once('=')
        .ok_or_else(|| format!("{set}: expected NODE.PARAM=VALUE"))?;
    let (node, param) = target
        .split_once('.')
        .ok_or_else(|| format!("{set}: expected NODE.PARAM=VALUE"))?;
    let base = terrain_nodes::registry();
    let registry = registry_for(&base, project);
    let type_id = &project.graph.node(node).ok_or_else(|| format!("no node {node}"))?.type_id;
    let schema = registry
        .schema(type_id)
        .ok_or_else(|| format!("{node} has unknown type {type_id}"))?;
    let def = schema.param(param).ok_or_else(|| {
        let keys: Vec<&str> = schema.params.iter().map(|p| p.key.as_str()).collect();
        format!("{type_id} has no parameter {param}; parameters: {}", keys.join(", "))
    })?;
    let v = parse_param_value(def, value)?;
    let stored = project
        .graph
        .set_param(&registry, node, param, v)
        .map_err(|e| e.to_string())?;
    Ok((node.into(), param.into(), stored))
}

/// A parameter value as compact JSON, e.g. `1500.0` or `"ridged"`.
pub(crate) fn show_value(v: &ParamValue) -> String {
    serde_json::to_string(v).unwrap_or_else(|_| format!("{v:?}"))
}

pub(crate) fn load(path: &str) -> Result<Project, String> {
    let (project, warnings) =
        Project::load(Path::new(path), &terrain_nodes::registry()).map_err(|e| format!("{path}: {e}"))?;
    for w in warnings {
        eprintln!("warning: {w}");
    }
    Ok(project)
}

/// Split `NODE.PORT` into its parts; the port is optional.
pub(crate) fn split_port(s: &str) -> (String, Option<String>) {
    match s.split_once('.') {
        Some((n, p)) => (n.into(), Some(p.into())),
        None => (s.into(), None),
    }
}

/// Evaluates project outputs, on the GPU unless asked not to, sharing one
/// cache so a second output (e.g. `stats --diff`) reuses what the first computed.
pub(crate) struct Evaluator {
    cache: EvalCache,
    gpu: Option<terrain_core::Gpu>,
}

impl Evaluator {
    /// With `use_gpu`, nodes with a GPU kernel run on it (results match the
    /// CPU within tolerance); without, everything runs on the CPU, bit-exact.
    pub fn new(use_gpu: bool) -> Self {
        let gpu = if use_gpu {
            match open_gpu() {
                Ok(g) => Some(g),
                Err(e) => {
                    eprintln!("warning: {e}; evaluating on the CPU");
                    None
                }
            }
        } else {
            None
        };
        Self {
            cache: EvalCache::new(1 << 30),
            gpu,
        }
    }

    /// Evaluate one output of a project at `res`². Without `node`, uses the
    /// first export; without `port`, the export's port or the node's first output.
    pub fn output(
        &self,
        path: &str,
        p: &Project,
        node: Option<String>,
        port: Option<String>,
        res: u32,
    ) -> Result<(String, String, Value), String> {
        let base = terrain_nodes::registry();
        let registry = registry_for(&base, p);
        let first_export = p.exports.first();
        let node = node
            .or_else(|| first_export.map(|e| e.node.clone()))
            .ok_or("project has no exports; pass --node (or mark one with `openterrain export`)")?;
        let port = port.or_else(|| first_export.filter(|e| e.node == node).map(|e| e.port.clone()));

        let spec = GridSpec::full_world(&p.world, res).map_err(|e| e.to_string())?;
        let opts = EvalOptions {
            cache: Some(&self.cache),
            base_dir: Path::new(path).parent(),
            gpu: self.gpu.as_ref(),
            ..Default::default()
        };
        let t = Instant::now();
        let mut outputs =
            evaluate_node(&p.graph, &registry, &p.world, spec, &node, &opts).map_err(|e| e.to_string())?;
        let on = if self.gpu.is_some() { "GPU" } else { "CPU" };
        eprintln!("evaluated {node} at {res}x{res} on the {on} in {:.2?}", t.elapsed());

        // Without a port, the node's first declared output (e.g. erosion's
        // `height`, not the alphabetically first `deposition`).
        let declared = p
            .graph
            .node(&node)
            .and_then(|n| registry.schema(&n.type_id))
            .and_then(|s| s.outputs.iter().map(|o| o.key.clone()).find(|k| outputs.contains_key(k)));
        let port = match port.or(declared) {
            Some(k) => k,
            None => outputs.keys().next().cloned().ok_or("node produced no outputs")?,
        };
        let value = outputs.remove(&port).ok_or_else(|| {
            format!("{node} has no output {port:?}; outputs: {:?}", outputs.keys().collect::<Vec<_>>())
        })?;
        Ok((node, port, value))
    }
}

fn open_gpu() -> Result<terrain_core::Gpu, String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|e| format!("no GPU: {e}"))?;
    let desc = terrain_wgpu::WgpuDevice::device_descriptor(&adapter);
    let (device, queue) =
        pollster::block_on(adapter.request_device(&desc)).map_err(|e| format!("opening the GPU: {e}"))?;
    let compute = terrain_wgpu::WgpuDevice::from_device(device, queue, adapter.get_info().name);
    Ok(terrain_core::Gpu::new(std::sync::Arc::new(compute)))
}

fn info(path: &str) -> Result<(), String> {
    let p = load(path)?;
    let base = terrain_nodes::registry();
    let registry = registry_for(&base, &p);
    println!(
        "world {:.0} x {:.0} m, heights {:?} m, seed {}",
        p.world.size_m[0], p.world.size_m[1], p.world.height_range_m, p.world.seed
    );
    println!("nodes:");
    for n in p.graph.nodes() {
        let label = registry.schema(&n.type_id).map(|s| s.label.as_str()).unwrap_or("?");
        println!("  {:<8} {} ({label})", n.id, n.type_id);
        for (k, v) in &n.params {
            println!("             {k} = {}", show_value(v));
        }
        for l in p.graph.links().iter().filter(|l| l.to.0 == n.id) {
            println!("             <- {}.{} into {}", l.from.0, l.from.1, l.to.1);
        }
    }
    println!("exports:");
    for e in &p.exports {
        println!("  {}.{} ({})", e.node, e.port, e.format);
    }
    Ok(())
}

fn render(path: &str, out: &str, flags: &[String]) -> Result<(), String> {
    let mut res = 1024u32;
    let mut node = None;
    let mut port = None;
    let mut png16 = false;
    let mut cpu = false;
    let mut sets = Vec::new();
    let mut it = flags.iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--res" => res = value()?.parse().map_err(|_| "--res must be a number".to_string())?,
            "--node" => node = Some(value()?),
            "--port" => port = Some(value()?),
            "--png16" => png16 = true,
            "--cpu" => cpu = true,
            "--set" => sets.push(value()?),
            _ => return Err(format!("unknown flag {flag}\n{USAGE}")),
        }
    }

    let mut p = load(path)?;
    for set in &sets {
        apply_set(&mut p, set)?;
    }
    let (node, port, value) = Evaluator::new(!cpu).output(path, &p, node, port, res)?;
    let grid = value.grid();

    if let Some(dir) = Path::new(out).parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    if png16 {
        let [lo, hi] = p.world.height_range_m;
        let span = (hi - lo).max(f32::EPSILON);
        let normalised = grid.map(|v| ((v - lo) / span).clamp(0.0, 1.0));
        export::write_png16(&normalised, Path::new(out)).map_err(|e| e.to_string())?;
    } else {
        export::write_png8(&hillshade(grid), Path::new(out)).map_err(|e| e.to_string())?;
    }
    eprintln!("wrote {node}.{port} to {out}");
    Ok(())
}

/// Lambertian shading from the north-west, 0..1, for eyeballing relief.
fn hillshade(g: &Grid) -> Grid {
    let (w, h) = (g.spec.width as isize, g.spec.height as isize);
    let [dx, dy] = g.spec.cell_size_m();
    let at = |x: isize, y: isize| g.data[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize] as f64;
    let light = [-0.5f64, -0.5, 0.707];
    Grid::from_fn_indexed(g.spec, |i, _, _| {
        let (x, y) = (i as isize % w, i as isize / w);
        let gx = (at(x + 1, y) - at(x - 1, y)) / (2.0 * dx);
        let gy = (at(x, y + 1) - at(x, y - 1)) / (2.0 * dy);
        let len = (gx * gx + gy * gy + 1.0).sqrt();
        let d = ((-gx * light[0] - gy * light[1] + light[2]) / len).max(0.0);
        d.powf(1.2) as f32
    })
}
