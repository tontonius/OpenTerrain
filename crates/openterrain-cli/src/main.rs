//! `openterrain`: build, check and evaluate projects headless.
//!
//! Run `openterrain` with no arguments for the full usage. The commands fall
//! into four groups:
//!
//! - discovery: `nodes` lists the node catalogue, `info` shows a project;
//! - editing: `new`, `add`, `connect`, `disconnect`, `set`, `remove`,
//!   `export` and `preview` change a project file in place, through the engine's own graph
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
    EvalCache, EvalOptions, Grid, GridSpec, NodeRegistry, ParamDef, ParamKind, ParamValue, PortType, Project, Value,
    evaluate_node, export,
};

const USAGE: &str = "usage:
  discover
    openterrain nodes    [TYPE] [--search WORDS] [--category NAME] [--json]
    openterrain info     <project>
  edit (in place)
    openterrain new      <project> [--size M] [--height MAX | MIN,MAX] [--seed N] [--force]
    openterrain world    <project> [--size M | X,Y] [--height MAX | MIN,MAX] [--seed N]
    openterrain add      <project> <type> [--from NODE[.PORT]] [--into NODE[.PORT]] [--set PARAM=VALUE ...] [--at X,Y]
    openterrain connect  <project> <FROM[.PORT]> <TO[.PORT]>
    openterrain disconnect <project> <NODE.PORT>
    openterrain set      <project> <NODE.PARAM=VALUE> ...
    openterrain remove   <project> <NODE> ...
    openterrain export   <project> <NODE[.PORT]> [--format png16|exr32] [--off]
    openterrain preview  <project> [--node ID] [--res N] [--cpu] [--off]
  check
    openterrain validate <project> [--json]
    openterrain stats    <project> [--node ID] [--port KEY] [--res N] [--diff NODE[.PORT]] [--cpu] [--set NODE.PARAM=VALUE ...] [--json]
  images
    openterrain render   <project> <out.png> [--res N] [--node ID] [--port KEY] [--png16] [--hillshade] [--cpu] [--set NODE.PARAM=VALUE ...]
    openterrain shot     <project> <out.png> [--res N] [--node ID] [--port KEY] [--height NODE[.PORT]] [--cpu]
                         [--size WxH] [--sun AZ,EL] [--exaggeration X] [--yaw DEG] [--pitch DEG] [--zoom F] [--lens MM] [--exposure EV] [--manual-exposure] [--ortho]
                         [--bloom X] [--no-sun-disc] [--tonemap filmic|aces]
                         [--snow none|METRESm|0..1] [--material clay|natural] [--cavity 0..1] [--haze X] [--ripples X] [--fog X] [--fog-height 0..1] [--bounce X]
                         [--no-shadows] [--no-water] [--no-reflections] [--no-fog] [--no-shafts] [--no-sky-occlusion]
                         [--set NODE.PARAM=VALUE ...]

preview stores the small picture of the terrain the editor shows while a project opens
(and in its project lists): the heightfield of --node (default: the node the editor shows,
else the last one), evaluated at --res (1024 default). --off removes it.

render picks the image by output type: heightfield = hillshade (--png16: heights over the
world's range), mask = grey 0..1, scalar = grey min..max, colour map = colours.
--hillshade shades any single-channel output as relief.

shot renders a 3D view (GPU by default, --cpu to evaluate on the CPU; 2048² by default):
  --node/--port   what to show. A colour map is draped over a heightfield: the most
                  downstream exported heightfield it is built from, or --height NODE.PORT.
                  Other outputs show as terrain, coloured by --material.
  --material      clay (default: neutral grey, to judge shape) or natural (grass, rock and
                  snow by height and slope). Other masks only appear through a colour map
                  (e.g. colour.colourise + colour.layers).
  snow            Snow and Snowfield nodes upstream draw their snow, with sparkles, in
                  place of the --snow line.
  water           Lakes, Rivers and Sea nodes upstream draw their water, shaded by depth
                  (--no-water hides it).
  --snow          snow line for --material natural: none, metres (2200m) or a share of the
                  world's height range (0.78 default; 1 = none).
  --yaw/--pitch   camera direction in degrees (default yaw 46, pitch 29); --zoom magnifies
                  (2 = twice as close, 0.5 = twice as far); --lens focal length in mm on a
                  full-frame camera (29 default; the camera steps back to keep the framing);
                  --exposure in stops (0 default, +1 twice as bright): a correction to the
                  auto exposure, which meters the sun and sky light (--manual-exposure: off); --sun AZIMUTH,ELEVATION in degrees
                  (default 300,25); --exaggeration scales heights; --size WxH of the image.";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rest = args.get(1..).unwrap_or(&[]);
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let result = match args.first().map(String::as_str) {
        Some("nodes") => nodes::run(rest),
        Some("info") if args.len() == 2 => info(&args[1]),
        Some("new") if args.len() >= 2 => edit::new(&args[1], &args[2..]),
        Some("world") if args.len() >= 2 => edit::world(&args[1], &args[2..]),
        Some("add") if args.len() >= 3 => edit::add(&args[1], &args[2], &args[3..]),
        Some("connect") if args.len() == 4 => edit::connect(&args[1], &args[2], &args[3]),
        Some("disconnect") if args.len() == 3 => edit::disconnect(&args[1], &args[2]),
        Some("set") if args.len() >= 3 => edit::set(&args[1], &args[2..]),
        Some("remove") if args.len() >= 3 => edit::remove(&args[1], &args[2..]),
        Some("export") if args.len() >= 3 => edit::export(&args[1], &args[2], &args[3..]),
        Some("preview") if args.len() >= 2 => edit::preview(&args[1], &args[2..]),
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
        gpu: true,
        lighting: viewport::Lighting::default(),
        yaw: None,
        pitch: None,
        zoom: 1.0,
        lens_mm: None,
        ortho: false,
        height: None,
        water: true,
    };
    let mut sets: Vec<String> = Vec::new();
    let mut snow: Option<String> = None;
    let mut it = flags.iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{flag} needs a value"));
        let num = |v: String| v.parse::<f32>().map_err(|_| format!("{flag}: not a number: {v}"));
        match flag.as_str() {
            "--res" => o.res = value()?.parse().map_err(|_| "--res must be a number".to_string())?,
            "--node" => o.node = Some(value()?),
            "--port" => o.port = Some(value()?),
            // The GPU is the default; --gpu is kept for old scripts.
            "--gpu" => o.gpu = true,
            "--cpu" => o.gpu = false,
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
            "--lens" => o.lens_mm = Some(num(value()?)?),
            "--exposure" => o.lighting.exposure_ev = num(value()?)?,
            "--manual-exposure" => o.lighting.auto_exposure = false,
            "--bloom" => o.lighting.bloom = num(value()?)?,
            "--no-sun-disc" => o.lighting.sun_disc = false,
            "--tonemap" => {
                o.lighting.tonemap = match value()?.as_str() {
                    "filmic" => viewport::Tonemap::Filmic,
                    "aces" => viewport::Tonemap::Aces,
                    _ => return Err("--tonemap is filmic or aces".into()),
                }
            }
            "--no-shadows" => o.lighting.shadows = false,
            "--no-water" => o.water = false,
            "--no-reflections" => o.lighting.water_reflections = false,
            "--ortho" => o.ortho = true,
            "--snow" => snow = Some(value()?),
            "--cavity" => {
                // Cavity and sky occlusion together: how much hollows darken.
                o.lighting.cavity = num(value()?)?;
                o.lighting.sky_occlusion = o.lighting.cavity;
            }
            "--haze" => o.lighting.haze = num(value()?)?,
            "--ripples" => o.lighting.ripples = num(value()?)?,
            "--fog" => o.lighting.fog = num(value()?)?,
            "--fog-height" => o.lighting.fog_height = num(value()?)?,
            "--no-fog" => o.lighting.fog = 0.0,
            "--no-shafts" => o.lighting.light_shafts = false,
            "--bounce" => o.lighting.bounce = num(value()?)?,
            "--no-sky-occlusion" => o.lighting.sky_occlusion = 0.0,
            "--material" => {
                o.lighting.material = match value()?.as_str() {
                    "clay" => viewport::Material::Clay,
                    "natural" => viewport::Material::Natural,
                    _ => return Err("--material is clay or natural".into()),
                }
            }
            "--height" => o.height = Some(value()?),
            "--set" => sets.push(value()?),
            _ => return Err(format!("unknown flag {flag}\n{USAGE}")),
        }
    }
    let mut project = load(path)?;
    for set in &sets {
        apply_set(&mut project, set)?;
    }
    if let Some(v) = snow {
        o.lighting.snow_line = snow_line(&v, &project.world)?;
    }
    shot::shot(path, out, &o, &project)
}

/// `--snow`: `none`, a height in metres (`2200m`), or a share of the world's
/// height range (`0.7`; 1 or more = none).
fn snow_line(v: &str, world: &terrain_core::World) -> Result<f32, String> {
    let bad = || format!("--snow is none, METRESm (e.g. 2200m) or a share of the height range 0..1; got {v:?}");
    if v == "none" {
        return Ok(1.0);
    }
    if let Some(m) = v.strip_suffix('m') {
        let m: f32 = m.trim().parse().map_err(|_| bad())?;
        let [lo, _] = world.height_range_m;
        return Ok((m - lo) / world.height_span());
    }
    v.trim().parse().map_err(|_| bad())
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
        let (node, port, _) = resolve_output(p, node, port)?;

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

        let port = match port {
            Some(k) => k,
            None => outputs.keys().next().cloned().ok_or("node produced no outputs")?,
        };
        let value = outputs.remove(&port).ok_or_else(|| {
            format!("{node} has no output {port:?}; outputs: {:?}", outputs.keys().collect::<Vec<_>>())
        })?;
        Ok((node, port, value))
    }
}

/// Which output a command means, before anything is evaluated, so commands
/// can refuse an unsuitable type at once. Without `node`, the first exported
/// heightfield, else the first export;
/// without `port`, the export's port or the node's first declared output (e.g.
/// erosion's `height`, not the alphabetically first `deposition`). The type is
/// `None` (and the port may be) only for a node of unknown type.
pub(crate) fn resolve_output(
    p: &Project,
    node: Option<String>,
    port: Option<String>,
) -> Result<(String, Option<String>, Option<PortType>), String> {
    let base = terrain_nodes::registry();
    let registry = registry_for(&base, p);
    // The default is the first exported heightfield (the terrain), else the
    // first export of any type.
    let export_type = |e: &&terrain_core::project::ExportSpec| {
        p.graph
            .node(&e.node)
            .and_then(|n| registry.schema(&n.type_id))
            .and_then(|s| s.output(&e.port))
            .map(|o| o.ty)
    };
    let first_export = p
        .exports
        .iter()
        .find(|e| export_type(e) == Some(PortType::Heightfield))
        .or(p.exports.first());
    let node = node
        .or_else(|| first_export.map(|e| e.node.clone()))
        .ok_or("project has no exports; pass --node (or mark one with `openterrain export`)")?;
    let n = p.graph.node(&node).ok_or_else(|| format!("no node {node}"))?;
    let port = port.or_else(|| first_export.filter(|e| e.node == node).map(|e| e.port.clone()));
    let Some(schema) = registry.schema(&n.type_id) else {
        return Ok((node, port, None));
    };
    let port = match port {
        Some(k) => k,
        None => schema.outputs.first().map(|o| o.key.clone()).ok_or_else(|| format!("{node} has no outputs"))?,
    };
    let ty = schema.output(&port).map(|o| o.ty).ok_or_else(|| {
        let outs: Vec<String> = schema.outputs.iter().map(|o| format!("{} ({})", o.key, o.ty.key())).collect();
        format!("{node} has no output {port:?}; outputs: {}", outs.join(", "))
    })?;
    Ok((node, Some(port), Some(ty)))
}

pub(crate) fn open_gpu() -> Result<terrain_core::Gpu, String> {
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
        for l in p.graph.links().iter().filter(|l| l.from.0 == n.id) {
            println!("             {} -> {}.{}", l.from.1, l.to.0, l.to.1);
        }
    }
    println!("exports:");
    for e in &p.exports {
        println!("  {}.{} ({})", e.node, e.port, e.format);
    }
    Ok(())
}

/// Write an output as an image, in the form that suits its type:
/// - heightfield: a hillshade, or with `--png16` the heights normalised to the
///   world's height range;
/// - mask: its 0..1 values as grey (16-bit with `--png16`);
/// - scalar field: grey from its minimum to its maximum;
/// - colour map: the colours (16 bits per channel with `--png16`).
///
/// `--hillshade` shades any single-channel output as relief instead.
fn render(path: &str, out: &str, flags: &[String]) -> Result<(), String> {
    let mut res = 1024u32;
    let mut node = None;
    let mut port = None;
    let mut png16 = false;
    let mut shade = false;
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
            "--hillshade" => shade = true,
            "--cpu" => cpu = true,
            "--set" => sets.push(value()?),
            _ => return Err(format!("unknown flag {flag}\n{USAGE}")),
        }
    }

    let mut p = load(path)?;
    for set in &sets {
        apply_set(&mut p, set)?;
    }
    let (node, port, ty) = resolve_output(&p, node, port)?;
    if ty == Some(PortType::PointSet) {
        return Err(format!("{node}.{} is a point set, which has no image; try `stats`", port.unwrap_or_default()));
    }
    let (node, port, value) = Evaluator::new(!cpu).output(path, &p, Some(node), port, res)?;

    if let Some(dir) = Path::new(out).parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let out_path = Path::new(out);
    let ty = value.port_type();
    let what = match ty {
        PortType::ColorMap => {
            let c = value.color().ok_or("colour map missing")?;
            export::write_png_rgba(c, png16, out_path).map_err(|e| e.to_string())?;
            "colours".to_string()
        }
        PortType::PointSet => unreachable!("refused above"),
        _ if shade => {
            export::write_png8(&hillshade(value.grid()), out_path).map_err(|e| e.to_string())?;
            "hillshade".into()
        }
        PortType::Heightfield if !png16 => {
            export::write_png8(&hillshade(value.grid()), out_path).map_err(|e| e.to_string())?;
            "hillshade".into()
        }
        _ => {
            let grid = value.grid();
            let (lo, hi, label) = match ty {
                PortType::Heightfield => {
                    let [lo, hi] = p.world.height_range_m;
                    (lo, hi, format!("heights {lo}..{hi} m as black..white"))
                }
                PortType::Mask => (0.0, 1.0, "mask 0..1 as black..white".into()),
                _ => {
                    let (lo, hi) = grid.min_max();
                    (lo, hi, format!("values {lo:.3}..{hi:.3} as black..white"))
                }
            };
            let span = (hi - lo).max(f32::EPSILON);
            let normalised = grid.map(|v| ((v - lo) / span).clamp(0.0, 1.0));
            if png16 {
                export::write_png16(&normalised, out_path).map_err(|e| e.to_string())?;
            } else {
                export::write_png8(&normalised, out_path).map_err(|e| e.to_string())?;
            }
            label
        }
    };
    eprintln!("wrote {node}.{port} ({}, {what}) to {out}", ty.key());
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
