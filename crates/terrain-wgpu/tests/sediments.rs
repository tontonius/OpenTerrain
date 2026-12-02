//! Sediments on a real device matches the CPU reference.

use std::sync::Arc;

use terrain_core::{EvalOptions, Gpu, GridSpec, ParamValue, Project, evaluate_node};
use terrain_wgpu::WgpuDevice;

fn outputs(grain: &str, res: u32, gpu: Option<&Gpu>) -> (Vec<f32>, Vec<f32>) {
    let reg = terrain_nodes::registry();
    let mut p = Project::default();
    let id = p.graph.add_node(&reg, "simulate.sediments", [0.0, 0.0]).unwrap();
    let src = p.graph.add_node(&reg, "terrain.mountain", [0.0, 0.0]).unwrap();
    p.graph.set_param(&reg, &src, "style", ParamValue::Text("classic".into())).unwrap();
    p.graph.connect(&reg, &src, "out", &id, "in").unwrap();
    p.graph.set_param(&reg, &id, "grain", ParamValue::Text(grain.into())).unwrap();
    p.graph.set_param(&reg, &id, "grainy", ParamValue::Bool(true)).unwrap();
    let spec = GridSpec::full_world(&p.world, res).unwrap();
    let out = evaluate_node(&p.graph, &reg, &p.world, spec, &id, &EvalOptions { gpu, ..Default::default() }).unwrap();
    (out["height"].grid().data.clone(), out["sediment"].grid().data.clone())
}

#[test]
fn every_grain_matches_the_cpu() {
    for grain in ["fine", "bulky", "classic"] {
        compare(grain, 96);
    }
}

/// Above COARSE_MAX the material settles on a coarser grid first; the
/// resampling passes match the CPU's too.
#[test]
fn coarse_to_fine_matches_the_cpu() {
    compare("fine", 1100);
}

fn compare(grain: &str, res: u32) {
    let Ok(device) = WgpuDevice::new() else { return };
    let gpu = Gpu::new(Arc::new(device));
    {
        let (cpu_h, cpu_s) = outputs(grain, res, None);
        let (gpu_h, gpu_s) = outputs(grain, res, Some(&gpu));
        assert_eq!(gpu.stats().fallbacks, 0, "{:?}", gpu.stats().last_error);
        let range = cpu_h.iter().copied().fold(f32::MIN, f32::max) - cpu_h.iter().copied().fold(f32::MAX, f32::min);
        let worst_h = cpu_h.iter().zip(&gpu_h).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / range;
        let worst_s = cpu_s.iter().zip(&gpu_s).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        println!("{grain} at {res}²: height off by {worst_h:.2e} of the range, mask by {worst_s:.2e}");
        assert!(worst_h < 1e-4 && worst_s < 1e-3, "{grain}: {worst_h} {worst_s}");
    }
}
