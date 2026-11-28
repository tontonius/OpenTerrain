//! `openterrain`: evaluate a project headless and write images.
//!
//! ```text
//! openterrain info   <project>
//! openterrain render <project> <out.png> [--res N] [--node ID] [--port KEY] [--png16]
//! ```
//!
//! `render` writes a hillshade by default, or the normalised heightfield as a
//! 16-bit PNG with `--png16`. Without `--node` it renders the first exported
//! output of the project.

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use terrain_core::{EvalCache, EvalOptions, Grid, GridSpec, Project, evaluate_node, export};

const USAGE: &str = "usage:
  openterrain info   <project>
  openterrain render <project> <out.png> [--res N] [--node ID] [--port KEY] [--png16]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("info") if args.len() == 2 => info(&args[1]),
        Some("render") if args.len() >= 3 => render(&args[1], &args[2], &args[3..]),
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
