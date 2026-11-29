//! `openterrain`: evaluate a project headless and write images.
//!
//! ```text
//! openterrain info   <project>
//! openterrain render <project> <out.png> [--res N] [--node ID] [--port KEY] [--png16]
//! openterrain shot   <project> <out.png> [--res N] [--node ID] [--port KEY] [--gpu]
//!                    [--size WxH] [--sun AZ,EL] [--exaggeration X] [--yaw DEG] [--pitch DEG] [--zoom F]
//!                    [--snow LINE (0..1, 1 = none)] [--material clay|natural] [--cavity 0..1] [--no-shadows] [--set NODE.PARAM=VALUE ...]
//! ```
//!
//! `shot` renders a 3D view with the real-time viewport.
//!
//! `render` writes a hillshade by default, or the normalised heightfield as a
//! 16-bit PNG with `--png16`. Without `--node` it renders the first exported
//! output of the project.

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

mod shot;

use terrain_core::{EvalCache, EvalOptions, Grid, GridSpec, Project, evaluate_node, export};

const USAGE: &str = "usage:
  openterrain info   <project>
  openterrain render <project> <out.png> [--res N] [--node ID] [--port KEY] [--png16]
  openterrain shot   <project> <out.png> [--res N] [--node ID] [--port KEY] [--gpu]
                     [--size WxH] [--sun AZ,EL] [--exaggeration X] [--yaw DEG] [--pitch DEG] [--zoom F]
                     [--snow LINE] [--material clay|natural] [--cavity 0..1] [--no-shadows] [--set NODE.PARAM=VALUE ...]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("info") if args.len() == 2 => info(&args[1]),
        Some("render") if args.len() >= 3 => render(&args[1], &args[2], &args[3..]),
        Some("shot") if args.len() >= 3 => shot_command(&args[1], &args[2], &args[3..]),
        _ => Err(USAGE.to_string()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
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

/// `NODE.PARAM=VALUE`: override one parameter, typed by the node's schema.
fn apply_set(project: &mut Project, set: &str) -> Result<(), String> {
    use terrain_core::{ParamKind, ParamValue};
    let (target, value) = set.split_once('=').ok_or_else(|| format!("--set {set}: expected NODE.PARAM=VALUE"))?;
    let (node, param) = target.split_once('.').ok_or_else(|| format!("--set {set}: expected NODE.PARAM"))?;
    let registry = terrain_nodes::registry();
    let type_id = &project.graph.node(node).ok_or_else(|| format!("--set: no node {node}"))?.type_id;
    let def = registry
        .schema(type_id)
        .and_then(|s| s.param(param))
        .ok_or_else(|| format!("--set: {type_id} has no parameter {param}"))?;
    let bad = || format!("--set {set}: bad value");
    let v = match &def.kind {
        ParamKind::Float { .. } => ParamValue::Float(value.parse().map_err(|_| bad())?),
        ParamKind::Int { .. } => ParamValue::Int(value.parse().map_err(|_| bad())?),
        ParamKind::Bool => ParamValue::Bool(value.parse().map_err(|_| bad())?),
        _ => ParamValue::Text(value.into()),
    };
    project.graph.set_param(&registry, node, param, v).map(|_| ()).map_err(|e| e.to_string())
}

fn load(path: &str) -> Result<Project, String> {
    let (project, warnings) =
        Project::load(Path::new(path), &terrain_nodes::registry()).map_err(|e| format!("{path}: {e}"))?;
    for w in warnings {
        eprintln!("warning: {w}");
    }
    Ok(project)
}

fn info(path: &str) -> Result<(), String> {
    let p = load(path)?;
    println!(
        "world {:.0} x {:.0} m, heights {:?} m, seed {}",
        p.world.size_m[0], p.world.size_m[1], p.world.height_range_m, p.world.seed
    );
    println!("nodes:");
    for n in p.graph.nodes() {
        println!("  {:<8} {}", n.id, n.type_id);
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
    let mut it = flags.iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--res" => res = value()?.parse().map_err(|_| "--res must be a number".to_string())?,
            "--node" => node = Some(value()?),
            "--port" => port = Some(value()?),
            "--png16" => png16 = true,
            _ => return Err(format!("unknown flag {flag}\n{USAGE}")),
        }
    }

    let p = load(path)?;
    let registry = terrain_nodes::registry();
    let first_export = p.exports.first();
    let node = node
        .or_else(|| first_export.map(|e| e.node.clone()))
        .ok_or("project has no exports; pass --node")?;
    let port = port.or_else(|| first_export.filter(|e| e.node == node).map(|e| e.port.clone()));

    let spec = GridSpec::full_world(&p.world, res).map_err(|e| e.to_string())?;
    let cache = EvalCache::new(1 << 30);
    let opts = EvalOptions {
        cache: Some(&cache),
        base_dir: Path::new(path).parent(),
        ..Default::default()
    };
    let t = Instant::now();
    let outputs =
        evaluate_node(&p.graph, &registry, &p.world, spec, &node, &opts).map_err(|e| e.to_string())?;
    eprintln!("evaluated {node} at {res}x{res} in {:.2?}", t.elapsed());

    let (port, value) = match port {
        Some(k) => {
            let v = outputs.get(&k).ok_or_else(|| {
                format!("{node} has no output {k:?}; outputs: {:?}", outputs.keys().collect::<Vec<_>>())
            })?;
            (k, v)
        }
        None => outputs
            .iter()
            .next()
            .map(|(k, v)| (k.clone(), v))
            .ok_or("node produced no outputs")?,
    };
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
