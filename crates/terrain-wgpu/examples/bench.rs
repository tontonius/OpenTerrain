//! CPU vs wgpu timings for single GPU nodes and whole sample projects.
//!
//! ```bash
//! cargo run --release -p terrain-wgpu --example bench
//! ```
//!
//! Every timing is a cold evaluation and includes reading the result back
//! to the CPU, best of three runs. Single nodes are timed without the
//! (CPU-only) mountain that feeds them.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use terrain_core::{EvalCache, EvalOptions, Gpu, GridSpec, NodeRegistry, ParamValue, Project, evaluate_node};
use terrain_wgpu::WgpuDevice;

fn time(project: &Project, reg: &NodeRegistry, res: u32, node: &str, gpu: Option<&Gpu>) -> f64 {
    time_after(project, reg, res, node, None, gpu)
}

/// Best of three cold evaluations of `node`. With `warm`, that node is
/// evaluated first (untimed) into a fresh cache, so its cost is left out.
fn time_after(
    project: &Project,
    reg: &NodeRegistry,
    res: u32,
    node: &str,
    warm: Option<&str>,
    gpu: Option<&Gpu>,
) -> f64 {
    let spec = GridSpec::full_world(&project.world, res).expect("resolution");
    (0..3)
        .map(|_| {
            let cache = EvalCache::new(4 << 30);
            let opts = EvalOptions {
                gpu,
                cache: warm.map(|_| &cache),
                ..Default::default()
            };
            if let Some(w) = warm {
                evaluate_node(&project.graph, reg, &project.world, spec, w, &opts).expect("warm-up");
            }
            let start = Instant::now();
            let out = evaluate_node(&project.graph, reg, &project.world, spec, node, &opts)
                .expect("evaluation");
            for v in out.values() {
                v.grid();
            }
            start.elapsed().as_secs_f64() * 1000.0
        })
        .fold(f64::MAX, f64::min)
}

/// (label, node type, parameters).
type NodeCase = (&'static str, &'static str, Vec<(&'static str, ParamValue)>);

/// A one-node graph fed by a mountain.
fn single(reg: &NodeRegistry, type_id: &str, params: &[(&str, ParamValue)]) -> (Project, String, String) {
    let mut p = Project::default();
    let id = p.graph.add_node(reg, type_id, [0.0, 0.0]).unwrap();
    let schema = reg.schema(type_id).unwrap().clone();
    let source = p.graph.add_node(reg, "terrain.mountain", [0.0, 0.0]).unwrap();
    p.graph.set_param(reg, &source, "style", ParamValue::Text("classic".into())).unwrap();
    for input in schema.inputs.iter().filter(|i| !i.optional) {
        p.graph.connect(reg, &source, "out", &id, &input.key).unwrap();
    }
    for (k, v) in params {
        p.graph.set_param(reg, &id, k, v.clone()).unwrap();
    }
    (p, id, source)
}

fn main() {
    let reg = terrain_nodes::registry();
    let device = Arc::new(WgpuDevice::new().expect("GPU"));
    let gpu = Gpu::new(device.clone());
    for k in terrain_nodes::kernels::all() {
        device.prepare(&k).expect("kernel compiles");
    }
    println!("device: {}\n", gpu.name());

    let nodes: Vec<NodeCase> = vec![
        ("fBm, 8 octaves", "noise.fbm", vec![]),
        ("Ridged, 12 octaves", "noise.ridged", vec![("octaves", ParamValue::Int(12))]),
        ("Voronoi", "noise.voronoi", vec![]),
        ("Blur 500 m", "adjust.blur", vec![("radius_m", ParamValue::Float(500.0))]),
        ("Warp", "adjust.warp", vec![]),
        ("Slope", "data.slope", vec![]),
        ("Curvature", "data.curvature", vec![]),
        ("Thermal erosion 200 s", "simulate.thermal", vec![("duration_s", ParamValue::Float(200.0))]),
    ];
    println!("{:<24} {:>6} {:>10} {:>10} {:>8}", "node", "res", "cpu ms", "gpu ms", "speed-up");
    for (label, type_id, params) in &nodes {
        let (project, id, source) = single(&reg, type_id, params);
        for res in [1024, 2048, 4096] {
            // The mountain feeding the node is cached first: only the node is timed
            // (on the GPU: upload of its input, the kernels, and the read-back).
            let cpu = time_after(&project, &reg, res, &id, Some(&source), None);
            let on_gpu = time_after(&project, &reg, res, &id, Some(&source), Some(&gpu));
            println!("{label:<24} {res:>6} {cpu:>10.1} {on_gpu:>10.1} {:>7.1}×", cpu / on_gpu);
        }
    }

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let samples = [
        ("alpine_range (no erosion)", "tests/format/v1/alpine_range.lterrain", "n_000d"),
        ("asterfall_crown (hydraulic + thermal)", "tests/format/v1/asterfall_crown.lterrain", "n_0016"),
        ("river_coast (rivers, coast)", "tests/format/v1/river_coast.lterrain", "n_0006"),
    ];
    println!("\n{:<38} {:>6} {:>10} {:>10} {:>8}", "whole project", "res", "cpu ms", "gpu ms", "speed-up");
    for (label, file, node) in samples {
        let (project, _) = Project::load(&root.join(file), &reg).expect("project");
        for res in [2048, 4096] {
            let cpu = time(&project, &reg, res, node, None);
            let on_gpu = time(&project, &reg, res, node, Some(&gpu));
            println!("{label:<38} {res:>6} {cpu:>10.1} {on_gpu:>10.1} {:>7.1}×", cpu / on_gpu);
        }
    }
    let stats = gpu.stats();
    println!("\nGPU node runs: {}, fallbacks to CPU: {}", stats.nodes, stats.fallbacks);
    if let Some(e) = stats.last_error {
        println!("last GPU error: {e}");
    }
}
