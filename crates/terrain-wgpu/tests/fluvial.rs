//! Fluvial erosion: GPU vs CPU over short and long runs.

use std::sync::Arc;

use terrain_core::{EvalOptions, Gpu, GridSpec, ParamValue, Project, evaluate_node};
use terrain_wgpu::WgpuDevice;

fn compare(params: &[(&str, ParamValue)], res: u32, source: &str) -> Vec<(String, f64, f64)> {
    let Ok(device) = WgpuDevice::new() else { return Vec::new() };
    let gpu = Gpu::new(Arc::new(device));
    let reg = terrain_nodes::registry();
    let mut p = Project::default();
    let id = p.graph.add_node(&reg, "simulate.fluvial", [0.0, 0.0]).unwrap();
    let src = p.graph.add_node(&reg, source, [0.0, 0.0]).unwrap();
    if source == "terrain.mountain" {
        p.graph.set_param(&reg, &src, "style", ParamValue::Text("classic".into())).unwrap();
    }
    p.graph.connect(&reg, &src, "out", &id, "in").unwrap();
    for (k, v) in params {
        p.graph.set_param(&reg, &id, k, v.clone()).unwrap();
    }
    let spec = GridSpec::full_world(&p.world, res).unwrap();
    let run = |g: Option<&Gpu>| {
        evaluate_node(&p.graph, &reg, &p.world, spec, &id, &EvalOptions { gpu: g, ..Default::default() }).unwrap()
    };
    let (cpu, on_gpu) = (run(None), run(Some(&gpu)));
    assert_eq!(gpu.stats().fallbacks, 0, "GPU failed: {:?}", gpu.stats().last_error);
    cpu.iter()
        .map(|(port, c)| {
            let (c, g) = (c.grid(), on_gpu[port].grid());
            let (lo, hi) = c.min_max();
            let range = ((hi - lo) as f64).max(1e-3);
            let errs: Vec<f64> = c.data.iter().zip(&g.data).map(|(a, b)| (a - b).abs() as f64 / range).collect();
            let max = errs.iter().copied().fold(0.0, f64::max);
            let over = errs.iter().filter(|&&e| e > 1e-3).count() as f64 / errs.len() as f64;
            println!("{source} {params:?} {port:<11} max {max:.2e}  >1e-3: {over:.2e}");
            (port.clone(), max, over)
        })
        .collect()
}

#[test]
fn drainage_matches_without_erosion() {
    // No erosion and a CPU-only source (identical input bits): the drainage
    // network must agree.
    let none = [("duration_kyr", ParamValue::Float(0.0))];
    for (port, max, _) in compare(&none, 256, "terrain.mountain") {
        assert!(max < 1e-4, "{port}: {max}");
    }
}

#[test]
fn short_run_heights_match_closely() {
    // A CPU-only source, so both runs start from identical bits (fBm is
    // itself a GPU node, and lakes are sensitive to its ~1e-5 differences).
    let short = [("time_steps", ParamValue::Int(10)), ("duration_kyr", ParamValue::Float(5.0))];
    for (port, max, over) in compare(&short, 256, "terrain.mountain") {
        if port == "height" {
            assert!(max < 1e-3, "{port}: {max}");
        }
        // Routing on flats and layer boundaries can flip on the last bit; keep
        // such cells rare.
        assert!(over < 2e-3, "{port}: {over} of cells differ by more than 1e-3");
    }
}

#[test]
fn long_run_heights_stay_close() {
    // Over hundreds of steps, dense gully networks are chaotic: rounding can
    // shift a gully by a cell, so individual cells may differ a lot. The
    // terrain as a whole must still agree: at most 5% of cells off by more
    // than 0.1% of the range.
    for source in ["noise.fbm", "terrain.mountain"] {
        for (port, _, over) in compare(&[], 256, source) {
            if port == "height" {
                assert!(over < 0.05, "{source} {port}: {over} of cells differ");
            }
        }
    }
}
